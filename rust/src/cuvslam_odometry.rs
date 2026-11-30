// Copyright 2026 Dimensional Inc.
// SPDX-License-Identifier: Apache-2.0
//
// cuVSLAM keeps one world frame for the tracker's life; nothing is emitted while lost.

mod depth_cloud;
mod depth_reproject;
mod msg_convert;

use std::collections::{HashMap, VecDeque};
use std::str::FromStr;

use nalgebra::{Isometry3, Matrix3, Matrix6};
use serde::{Deserialize, Serialize};
use tracing::{error, info, warn};

use self::depth_cloud::depth_cloud;
use self::depth_reproject::reproject_depth;
use self::msg_convert::{cuv_pose_to_isometry, to_cuv_pose, to_distortion};
use crate::types::{
    CameraModel, ImageFrame, ImuNoiseModel, ImuSample, OdometryEstimate, PointCloud, TfLookup,
};
use crate::{error_throttled, warn_throttled};
use cu_vslam_rs::{ffi, CameraParams, ImageRef, Tracker};

/// cuVSLAM's Track() contract asks for stereo stamps within 1 ms.

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Stereo,
    Mono,
    Rgbd,
    Multisensor,
}

impl FromStr for Mode {
    type Err = String;

    fn from_str(name: &str) -> Result<Self, Self::Err> {
        match name {
            "stereo" => Ok(Mode::Stereo),
            "mono" => Ok(Mode::Mono),
            "rgbd" => Ok(Mode::Rgbd),
            "multisensor" => Ok(Mode::Multisensor),
            other => Err(format!(
                "config: camera_mode must be 'stereo', 'mono', 'rgbd' or 'multisensor', \
                 got '{other}'"
            )),
        }
    }
}

/// Exact for rotation vectors; ROS's fixed-axis rpy block matches only to first order.
fn se3_adjoint(parent_from_child: &Isometry3<f64>) -> Matrix6<f64> {
    let rotation = parent_from_child.rotation.to_rotation_matrix().into_inner();
    let translation = parent_from_child.translation.vector;
    let translation_skew = Matrix3::new(
        0.0,
        -translation.z,
        translation.y,
        translation.z,
        0.0,
        -translation.x,
        -translation.y,
        translation.x,
        0.0,
    );
    let mut adjoint = Matrix6::zeros();
    adjoint.fixed_view_mut::<3, 3>(0, 0).copy_from(&rotation);
    adjoint
        .fixed_view_mut::<3, 3>(0, 3)
        .copy_from(&(translation_skew * rotation));
    adjoint.fixed_view_mut::<3, 3>(3, 3).copy_from(&rotation);
    adjoint
}

/// cuVSLAM wants camera 0 to be the left one: its partner sits at +x (optical x is right).
fn needs_left_swap(
    first_rig_from_camera: &Isometry3<f64>,
    second_rig_from_camera: &Isometry3<f64>,
) -> bool {
    (first_rig_from_camera.inverse() * second_rig_from_camera)
        .translation
        .x
        < 0.0
}

/// Multisensor's rig is the whole camera list: any rig size is legal there.
fn rig_size(mode: Mode, config: &CuvslamOdometryConfig) -> usize {
    match mode {
        Mode::Stereo => 2,
        Mode::Multisensor => config.cameras.len(),
        Mode::Mono | Mode::Rgbd => 1,
    }
}

/// Repack a depth image as packed float32 metres. The SDK has a single depth scale
/// factor, so a rig whose depth units disagree converts each image up front instead.
fn depth_to_meters(depth: &ImageFrame, units: f64, out: &mut Vec<u8>) {
    let width = depth.width as usize;
    let height = depth.height as usize;
    let step = depth.step as usize;
    let source_is_float = depth.encoding == "32FC1";
    out.clear();
    out.reserve(width * height * 4);
    for y in 0..height {
        let row = &depth.data[y * step..];
        for x in 0..width {
            let raw = if source_is_float {
                row.get(x * 4..x * 4 + 4)
                    .and_then(|bytes| <[u8; 4]>::try_from(bytes).ok())
                    .map_or(0.0, |bytes| f32::from_le_bytes(bytes) as f64)
            } else {
                row.get(x * 2..x * 2 + 2)
                    .and_then(|bytes| <[u8; 2]>::try_from(bytes).ok())
                    .map_or(0.0, |bytes| f64::from(u16::from_le_bytes(bytes)))
            };
            out.extend_from_slice(&((raw / units) as f32).to_le_bytes());
        }
    }
}

fn odometry_mode(mode: Mode, enable_imu: bool) -> u8 {
    match mode {
        Mode::Rgbd => ffi::CUV_ODOMETRY_RGBD,
        Mode::Mono => ffi::CUV_ODOMETRY_MONO,
        // Multisensor reads the IMU calibration itself; it has no separate inertial variant.
        Mode::Multisensor => ffi::CUV_ODOMETRY_MULTISENSOR,
        // There is no inertial mono or rgbd.
        Mode::Stereo => {
            if enable_imu {
                ffi::CUV_ODOMETRY_INERTIAL
            } else {
                ffi::CUV_ODOMETRY_MULTICAMERA
            }
        }
    }
}

/// Fed as MONO, a three-channel image makes cuVSLAM read a third of each row and track nothing.
fn image_encoding(encoding: &str) -> u8 {
    if encoding == "mono8" {
        ffi::CUV_ENCODING_MONO
    } else {
        ffi::CUV_ENCODING_RGB
    }
}

/// Per-camera settings. A depth stream is a camera of its own here: it is looked up under the
/// depth image's frame_id, which need not be a rig camera.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct CameraConfig {
    /// The frame_id this camera's images carry.
    pub frame_id: String,
    /// cuVSLAM takes one rectified flag for the whole rig, so the rig cameras must agree.
    pub rectified: bool,
    /// Raw depth units per metre. 1000 for sixteen-bit millimetres. Depth streams only.
    pub depth_units_per_meter: f64,
    /// Range gate on the returned depth cloud, metres; 0 leaves it open.
    pub depth_cloud_min_range: f64,
    pub depth_cloud_max_range: f64,
    /// One median point per k x k depth block; <= 1 is off.
    pub depth_cloud_decimation: i64,
    /// Multisensor only: this rig camera also receives depth images, already aligned to it.
    /// Any depth-providing camera anchors the rig's metric scale.
    pub provides_depth: bool,
}

/// A zeroed default would divide depth by nothing.
impl Default for CameraConfig {
    fn default() -> Self {
        Self {
            frame_id: String::new(),
            rectified: true,
            depth_units_per_meter: 1000.0,
            depth_cloud_min_range: 0.0,
            depth_cloud_max_range: 0.0,
            depth_cloud_decimation: 0,
            provides_depth: false,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct CuvslamOdometryConfig {
    /// "stereo", "mono", "rgbd" or "multisensor". Mono is accurate only up to scale.
    /// Multisensor (experimental in cuVSLAM) takes any mix of RGB and RGB-D cameras plus an
    /// optional IMU; `provides_depth` marks the cameras whose depth anchors metric scale.
    pub camera_mode: String,
    /// In cuVSLAM's index order: the first entries are the rig (two for stereo, the whole list
    /// for multisensor, one otherwise) and any later ones carry settings for non-rig streams
    /// such as an rgbd depth camera.
    /// Empty discovers the rig off camera_info; an unlisted camera takes `CameraConfig::default`.
    pub cameras: Vec<CameraConfig>,
    /// Needs a libcuvslam built with ENFORCE_GPU=OFF; stock SDK binaries are GPU-only.
    pub use_gpu: bool,
    /// Frame stamped on the emitted odometry; the tracker's world, drifting freely.
    pub odom_frame_id: String,
    pub output_frame_id: String,
    /// Empty means output_frame_id; NVIDIA's examples use the left camera's optical frame.
    pub rig_frame_id: String,
    /// Parent of the loop-closure correction. Nothing here emits map->odom yet, so it is
    /// carried only so a caller's frame naming survives the trip.
    pub map_frame_id: String,
    /// Meters; over this the frame's motion is dropped and later frames rebase onto the held pose. 0 disables.
    pub covariance_gate_translation_std: f64,
    /// A teleport the covariance gate believes: m/s and rad/s against the previous raw pose.
    pub speed_gate_max_linear: f64,
    pub speed_gate_max_angular: f64,
    /// cuVSLAM's Inertial mode: stereo plus one IMU, whose noise model `handle_imu_info` supplies.
    pub enable_imu: bool,
    /// Stamp spread one frame set may span, milliseconds; the default is cuVSLAM's 1 ms contract.
    /// A software-triggered rig needs this widened: Spot's images land within ~15 ms of each
    /// other and its depth trails its camera by up to ~90 ms, so every set is dropped at 1 ms.
    pub max_skew_ms: f64,
    /// Seconds; images and IMU samples this far behind the newest stop waiting to be tracked, so a
    /// dead camera cannot grow the queues. The default is cuVSLAM's own max_frame_delta_s.
    pub max_frame_delta_s: f64,
}

/// A zeroed default would silently pick mono.
impl Default for CuvslamOdometryConfig {
    fn default() -> Self {
        Self {
            camera_mode: "stereo".to_string(),
            cameras: Vec::new(),
            use_gpu: true,
            odom_frame_id: "odom".to_string(),
            output_frame_id: "base_link".to_string(),
            rig_frame_id: String::new(),
            map_frame_id: "map".to_string(),
            covariance_gate_translation_std: 0.0,
            speed_gate_max_linear: 0.0,
            speed_gate_max_angular: 0.0,
            enable_imu: false,
            max_skew_ms: 1.0,
            max_frame_delta_s: 1.0,
        }
    }
}

/// The newest set of queued images, one per camera, whose stamps agree within `limit` ns,
/// taken out with everything older; images that can no longer find partners are dropped.
/// Each queue is one camera's stream, oldest first, and each stream arrives in order.
fn take_frame_set(
    queues: &mut [VecDeque<ImageFrame>],
    limit: i64,
    max_frame_delta: i64,
) -> Option<Vec<ImageFrame>> {
    // A partner is either still queued or yet to come, so an image older than another
    // camera's oldest queued one (by more than the limit) has missed its partner for good.
    let oldest: Vec<Option<i64>> = queues
        .iter()
        .map(|queue| queue.front().map(|image| image.timestamp_ns))
        .collect();
    for (index, queue) in queues.iter_mut().enumerate() {
        let horizon = (0..oldest.len())
            .filter(|other| *other != index)
            .filter_map(|other| oldest[other])
            .max();
        if let Some(horizon) = horizon {
            while queue
                .front()
                .is_some_and(|image| image.timestamp_ns < horizon - limit)
            {
                queue.pop_front();
            }
        }
    }
    // A dead camera looks like a lagging one, so nothing waits for a partner past the frame gap.
    let newest = queues.iter().filter_map(|queue| queue.back()).map(|image| image.timestamp_ns).max();
    if let Some(newest) = newest {
        for queue in queues.iter_mut() {
            while queue
                .front()
                .is_some_and(|image| image.timestamp_ns < newest.saturating_sub(max_frame_delta))
            {
                queue.pop_front();
            }
        }
    }
    let (anchor, others) = queues.split_first()?;
    let (at, partners) = anchor.iter().enumerate().rev().find_map(|(at, image)| {
        let partners = others
            .iter()
            .map(|queue| {
                queue
                    .iter()
                    .position(|other| (other.timestamp_ns - image.timestamp_ns).abs() <= limit)
            })
            .collect::<Option<Vec<usize>>>()?;
        Some((at, partners))
    })?;
    let positions: Vec<usize> = std::iter::once(at).chain(partners).collect();
    queues
        .iter_mut()
        .zip(positions)
        .map(|(queue, position)| queue.drain(..=position).next_back())
        .collect()
}

struct RigCamera {
    frame: String,
    rig_from_camera: Isometry3<f64>,
    info: CameraModel,
    /// This camera's image in the frame set being tracked.
    image: Option<ImageFrame>,
    /// Images not yet in a frame set, oldest first: the cameras' streams interleave out of
    /// step, so a set is matched by stamp rather than by arrival.
    queued: VecDeque<ImageFrame>,
    /// Multisensor only: this camera's depth image, already aligned to it.
    depth: Option<ImageFrame>,
    /// Scratch for mixed-unit conversion to float32 metres.
    depth_meters: Vec<u8>,
}

enum DepthChoice {
    Passthrough,
    Aligned,
}

pub struct CuvslamCore {
    config: CuvslamOdometryConfig,
    mode: Mode,
    /// The rig, in cuVSLAM's camera order.
    cameras: Vec<RigCamera>,
    camera_info_by_frame: HashMap<String, CameraModel>,
    imu_model: Option<ImuNoiseModel>,
    /// cuVSLAM needs non-decreasing stamps, but a caller's images can overtake its IMU.
    pending_imu: VecDeque<ffi::CuvImuMeasurement>,
    vslam: Option<Tracker>,
    tracker_unbuildable: bool,

    depth: Option<ImageFrame>,
    depth_info: Option<CameraModel>,
    aligned_depth: ImageFrame,
    camera_from_depth: Option<Isometry3<f64>>,
    /// Multisensor: the rig's depth units disagree, so each depth is converted to metres.
    mixed_depth_units: bool,
    last_ts_ns: Option<i64>,

    world_from_base: Option<Isometry3<f64>>,
    base_from_rig: Option<Isometry3<f64>>,
    rig_from_base: Option<Isometry3<f64>>,
    /// Adjoint of base_from_rig, fixed with it at tracker creation.
    covariance_adjoint: Matrix6<f64>,
    rebase: Option<Isometry3<f64>>,
    covariance: Matrix6<f64>,
    previous_raw: Option<Isometry3<f64>>,
    previous_raw_ns: i64,
    was_tracking: bool,

    frames: u64,
    tracked: u64,
    segment_id: u64,
    imu_samples: u64,
    imu_dropped: u64,
    skew_rejects: u64,
    depth_reprojected: u64,
    covariance_gated: u64,
    speed_gated: u64,
    unplaced_images: u64,
}

impl CuvslamCore {
    /// Rejects an unusable config here rather than at the first image, where a bad
    /// `camera_mode` used to become mono and quietly halve the accuracy.
    pub fn new(config: CuvslamOdometryConfig) -> Result<Self, String> {
        let mode = Mode::from_str(&config.camera_mode)?;
        if mode == Mode::Multisensor && config.cameras.is_empty() {
            // Any rig size is legal, so discovery cannot know when it is done.
            return Err(
                "config: camera_mode 'multisensor' requires `cameras` to list the rig".to_string(),
            );
        }
        let rig_size = rig_size(mode, &config);
        if !config.cameras.is_empty() && config.cameras.len() < rig_size {
            return Err(format!(
                "config: camera_mode '{}' needs {} rig cameras but `cameras` lists {}; \
                 the rig comes first in the list",
                config.camera_mode,
                rig_size,
                config.cameras.len()
            ));
        }
        if config.enable_imu && !matches!(mode, Mode::Stereo | Mode::Multisensor) {
            return Err(format!(
                "config: enable_imu requires camera_mode 'stereo' or 'multisensor'; cuVSLAM \
                 has no inertial {} mode",
                config.camera_mode
            ));
        }
        Ok(Self {
            config,
            mode,
            cameras: Vec::new(),
            camera_info_by_frame: HashMap::new(),
            imu_model: None,
            pending_imu: VecDeque::new(),
            vslam: None,
            tracker_unbuildable: false,
            depth: None,
            depth_info: None,
            aligned_depth: ImageFrame::default(),
            camera_from_depth: None,
            mixed_depth_units: false,
            last_ts_ns: None,
            world_from_base: None,
            base_from_rig: None,
            rig_from_base: None,
            covariance_adjoint: Matrix6::zeros(),
            rebase: None,
            covariance: Matrix6::zeros(),
            previous_raw: None,
            previous_raw_ns: 0,
            was_tracking: false,
            frames: 0,
            tracked: 0,
            segment_id: 0,
            imu_samples: 0,
            imu_dropped: 0,
            skew_rejects: 0,
            depth_reprojected: 0,
            covariance_gated: 0,
            speed_gated: 0,
            unplaced_images: 0,
        })
    }

    fn rig_frame(&self) -> &str {
        if self.config.rig_frame_id.is_empty() {
            &self.config.output_frame_id
        } else {
            &self.config.rig_frame_id
        }
    }

    pub fn handle_camera_info(&mut self, info: CameraModel, tf: &dyn TfLookup) {
        if self.vslam.is_some() {
            return; // rig is fixed once the tracker exists
        }
        self.camera_info_by_frame
            .insert(info.frame_id.clone(), info);
        self.resolve_rig(tf);
    }

    /// All-or-nothing: no camera is placed until every camera resolves.
    fn resolve_rig(&mut self, tf: &dyn TfLookup) {
        if !self.cameras.is_empty() {
            return;
        }
        let discovered = self.config.cameras.is_empty();
        let rig_size = rig_size(self.mode, &self.config);
        let mut frames: Vec<String> = self
            .config
            .cameras
            .iter()
            .take(rig_size)
            .map(|camera| camera.frame_id.clone())
            .collect();
        if discovered {
            frames.extend(self.camera_info_by_frame.keys().cloned());
            // camera_info has no order of its own, and the rig is indexed.
            frames.sort();
            if frames.len() != rig_size {
                if frames.len() > rig_size {
                    error_throttled!(
                        key = (&self.config.camera_mode,);
                        found = frames.join(", "),
                        mode = %self.config.camera_mode,
                        "cuvslam found more cameras on camera_info than camera_mode uses, \
                         and they have no discoverable order. List them in `cameras`.",
                    );
                }
                return;
            }
        }

        // Mono cuVSLAM ignores rig_from_camera and reports the camera's own motion, so its rig
        // must be the camera; the published pose is still carried to output_frame_id.
        if self.mode == Mode::Mono && self.config.rig_frame_id.is_empty() {
            self.config.rig_frame_id = frames[0].clone();
        }
        let mut cameras = Vec::new();
        for frame in &frames {
            let Some(rig_from_camera) = tf.latest(self.rig_frame(), frame) else {
                return;
            };
            let Some(info) = self.camera_info_by_frame.get(frame) else {
                return;
            };
            cameras.push(RigCamera {
                frame: frame.clone(),
                rig_from_camera,
                info: info.clone(),
                image: None,
                queued: VecDeque::new(),
                depth: None,
                depth_meters: Vec::new(),
            });
        }
        if discovered
            && cameras.len() == 2
            && needs_left_swap(&cameras[0].rig_from_camera, &cameras[1].rig_from_camera)
        {
            cameras.swap(0, 1);
        }
        self.cameras = cameras;
    }

    fn camera_index(&self, frame_id: &str) -> Option<usize> {
        self.cameras
            .iter()
            .position(|camera| camera.frame == frame_id)
    }

    fn camera_config(&self, frame_id: &str) -> CameraConfig {
        self.config
            .cameras
            .iter()
            .find(|camera| camera.frame_id == frame_id)
            .cloned()
            .unwrap_or_default()
    }

    /// Worth a warning where the plain lookup is not: the default scale is right for the common
    /// sixteen-bit-millimetre sensor and silently ruins every reading from anything else.
    fn depth_config(&self, frame_id: &str) -> CameraConfig {
        if !self
            .config
            .cameras
            .iter()
            .any(|camera| camera.frame_id == frame_id)
        {
            warn_throttled!(
                key = (&frame_id,);
                frame_id = %frame_id,
                depth_units_per_meter = CameraConfig::default().depth_units_per_meter,
                "cuvslam has no config for this depth frame_id, using defaults. Add a \
                 `cameras` entry for it with that sensor's depth_units_per_meter; the \
                 wrong scale rescales the whole map.",
            );
        }
        self.camera_config(frame_id)
    }

    /// cuVSLAM takes one rectified flag for the whole rig; disagreement is a config mistake.
    fn rig_rectified(&self) -> bool {
        let rectified = self
            .cameras
            .first()
            .map(|camera| self.camera_config(&camera.frame).rectified)
            .unwrap_or(true);
        if self
            .cameras
            .iter()
            .any(|camera| self.camera_config(&camera.frame).rectified != rectified)
        {
            // Only reachable while building the tracker, which happens once.
            error!(
                using = rectified,
                "cuvslam rig cameras disagree on `rectified`; it applies to the whole rig. \
                 Make every cameras[*].rectified match.",
            );
        }
        rectified
    }

    pub fn handle_imu_info(&mut self, info: ImuNoiseModel, tf: &dyn TfLookup) {
        if self.vslam.is_some() {
            return; // rig is fixed once the tracker exists
        }
        self.imu_model = Some(info);
        self.resolve_rig(tf);
    }

    pub fn handle_imu(&mut self, msg: &ImuSample) {
        if self.vslam.is_none() {
            self.imu_dropped += 1;
            return;
        }
        // Kept until the next tracked frame drains it: every sample since the last frame is
        // the motion cuVSLAM integrates to it, back no further than max_frame_delta_s.
        self.pending_imu.push_back(ffi::CuvImuMeasurement {
            timestamp_ns: msg.timestamp_ns,
            linear_accelerations: [
                msg.linear_acceleration.x as f32,
                msg.linear_acceleration.y as f32,
                msg.linear_acceleration.z as f32,
            ],
            angular_velocities: [
                msg.angular_velocity.x as f32,
                msg.angular_velocity.y as f32,
                msg.angular_velocity.z as f32,
            ],
        });
        self.imu_samples += 1;
        while self
            .pending_imu
            .front()
            .is_some_and(|m| m.timestamp_ns < msg.timestamp_ns.saturating_sub(self.max_frame_delta_ns()))
        {
            self.pending_imu.pop_front();
        }
    }

    pub fn handle_image(&mut self, img: ImageFrame, tf: &dyn TfLookup) -> Option<OdometryEstimate> {
        if self.cameras.is_empty() {
            self.resolve_rig(tf);
        }
        let Some(index) = self.camera_index(&img.frame_id) else {
            self.unplaced_images += 1;
            warn_throttled!(
                key = (&img.frame_id,);
                frame_id = %img.frame_id,
                dropped = self.unplaced_images,
                rig_cameras = self.cameras.len(),
                "cuvslam dropping image with a frame_id not on the rig. List the frame in \
                 `cameras`, or stop publishing that image.",
            );
            return None;
        };
        self.cameras[index].queued.push_back(img);
        if !self.match_frame_set() {
            return None;
        }
        self.try_track(tf)
    }

    /// Stereo stamps within this of each other are one frame set (cuVSLAM's Track() contract,
    /// unless the config widens it).
    fn skew_limit_ns(&self) -> i64 {
        (self.config.max_skew_ms.max(0.0) * 1.0e6).round() as i64
    }

    fn max_frame_delta_ns(&self) -> i64 {
        (self.config.max_frame_delta_s.max(0.0) * 1.0e9).round() as i64
    }

    /// Fills each camera's `image` with the newest set of queued images whose stamps agree.
    /// False when no camera has a partner yet.
    fn match_frame_set(&mut self) -> bool {
        let (limit, max_frame_delta) = (self.skew_limit_ns(), self.max_frame_delta_ns());
        let mut queues: Vec<VecDeque<ImageFrame>> = self
            .cameras
            .iter_mut()
            .map(|camera| std::mem::take(&mut camera.queued))
            .collect();
        let matched = take_frame_set(&mut queues, limit, max_frame_delta);
        for (camera, queue) in self.cameras.iter_mut().zip(queues) {
            camera.queued = queue;
        }
        let Some(set) = matched else { return false };
        for (camera, image) in self.cameras.iter_mut().zip(set) {
            camera.image = Some(image);
        }
        true
    }

    pub fn handle_depth_image(
        &mut self,
        img: ImageFrame,
        tf: &dyn TfLookup,
    ) -> (Option<PointCloud>, Option<OdometryEstimate>) {
        // Downstream indexes by step and height, so an undersized buffer would panic.
        let pixel_bytes = if img.encoding == "32FC1" { 4 } else { 2 };
        let expected_bytes = img.step as usize * img.height as usize;
        if img.step < img.width * pixel_bytes || img.data.len() < expected_bytes {
            warn_throttled!(
                width = img.width,
                height = img.height,
                step = img.step,
                bytes = img.data.len(),
                "cuvslam dropping a depth image smaller than its header claims",
            );
            return (None, None);
        }
        let cloud = self.depth_cloud_msg(&img);
        if self.mode == Mode::Multisensor {
            let Some(index) = self.camera_index(&img.frame_id) else {
                if !self.cameras.is_empty() {
                    warn_throttled!(
                        key = (&img.frame_id,);
                        frame_id = %img.frame_id,
                        "cuvslam dropping depth with a frame_id not on the rig. Multisensor \
                         depth must arrive aligned to its rig camera.",
                    );
                }
                return (cloud, None);
            };
            if !self.camera_config(&img.frame_id).provides_depth {
                warn_throttled!(
                    key = (&img.frame_id,);
                    frame_id = %img.frame_id,
                    "cuvslam ignoring depth for a rig camera whose config does not set \
                     provides_depth. Mark it, or stop publishing that depth.",
                );
                return (cloud, None);
            }
            self.cameras[index].depth = Some(img);
        } else {
            self.depth = Some(img);
        }
        (cloud, self.try_track(tf))
    }

    /// Rig indices of the cameras the config marks as depth-providing. Multisensor only.
    fn depth_camera_ids(&self) -> Vec<i32> {
        self.cameras
            .iter()
            .enumerate()
            .filter(|(_, camera)| self.camera_config(&camera.frame).provides_depth)
            .map(|(index, _)| index as i32)
            .collect()
    }

    /// The shared units value when every depth camera agrees; None marks a mixed rig.
    fn uniform_depth_units(&self) -> Option<f64> {
        let mut units = None;
        for id in self.depth_camera_ids() {
            let camera_units = self
                .camera_config(&self.cameras[id as usize].frame)
                .depth_units_per_meter;
            match units {
                Some(previous) if previous != camera_units => return None,
                _ => units = Some(camera_units),
            }
        }
        units
    }

    /// A driver's own cloud carries every far, noisy pixel; this one is range-gated.
    fn depth_cloud_msg(&self, depth: &ImageFrame) -> Option<PointCloud> {
        let info = self.depth_info.as_ref().or_else(|| {
            self.cameras
                .iter()
                .find(|camera| camera.frame == depth.frame_id)
                .map(|camera| &camera.info)
        })?;
        let camera_config = self.depth_config(&depth.frame_id);
        let mut cloud = PointCloud::default();
        depth_cloud(
            depth,
            info,
            camera_config.depth_units_per_meter,
            camera_config.depth_cloud_min_range,
            camera_config.depth_cloud_max_range,
            camera_config.depth_cloud_decimation.max(0) as u32,
            &mut cloud,
        );
        Some(cloud)
    }

    pub fn handle_depth_camera_info(&mut self, info: CameraModel) {
        if self.depth_info.is_none() {
            self.depth_info = Some(info);
        }
    }

    /// cuVSLAM's RGBD contract needs depth pixel-aligned with the rig camera.
    fn align_depth(&mut self, tf: &dyn TfLookup) -> Option<DepthChoice> {
        let depth = self.depth.as_ref()?;
        let camera = self.cameras.first()?;
        if depth.frame_id == camera.frame {
            return Some(DepthChoice::Passthrough);
        }
        let Some(depth_info) = self.depth_info.as_ref() else {
            warn_throttled!(
                key = (&depth.frame_id, &camera.frame);
                depth_frame = %depth.frame_id,
                camera_frame = %camera.frame,
                "cuvslam: depth is in another frame than the camera. Publish \
                 depth_camera_info so it can be reprojected.",
            );
            return None;
        };
        if self.camera_from_depth.is_none() {
            let Some(camera_from_depth) = tf.latest(&camera.frame, &depth.frame_id) else {
                warn_throttled!(
                    key = (&depth.frame_id, &camera.frame);
                    depth_frame = %depth.frame_id,
                    camera_frame = %camera.frame,
                    "cuvslam: tf does not connect the depth frame to the camera. Publish \
                     that transform, or fix the URDF that should be producing it.",
                );
                return None;
            };
            self.camera_from_depth = Some(camera_from_depth);
            info!(
                depth_frame = %depth.frame_id,
                camera_frame = %camera.frame,
                "cuvslam reprojecting depth onto the rig camera"
            );
        }
        let depth_units_per_meter = self.depth_config(&depth.frame_id).depth_units_per_meter;
        let mut aligned = std::mem::take(&mut self.aligned_depth);
        reproject_depth(
            depth,
            depth_info,
            &camera.info,
            self.camera_from_depth.as_ref()?,
            depth_units_per_meter,
            &mut aligned,
        );
        self.aligned_depth = aligned;
        self.depth_reprojected += 1;
        Some(DepthChoice::Aligned)
    }

    /// Bumped at every loss of tracking: poses of different segments share no motion.
    pub fn segment(&self) -> u64 {
        self.segment_id
    }

    fn ensure_tracker(&mut self, tf: &dyn TfLookup) {
        if self.vslam.is_some() || self.tracker_unbuildable {
            return;
        }
        let Some(base_from_rig) = tf.latest(&self.config.output_frame_id, self.rig_frame()) else {
            warn_throttled!(
                key = (&self.config.output_frame_id,);
                rig_frame = self.rig_frame(),
                output_frame_id = %self.config.output_frame_id,
                "cuvslam: tf does not place the rig frame against output_frame_id. Publish \
                 that transform; no odometry comes out until it exists.",
            );
            return;
        };
        self.base_from_rig = Some(base_from_rig);
        self.rig_from_base = Some(base_from_rig.inverse());
        self.covariance_adjoint = se3_adjoint(&base_from_rig);

        let cameras: Result<Vec<CameraParams>, String> = self
            .cameras
            .iter()
            .map(|rig_camera| {
                let info = &rig_camera.info;
                let (distortion_model, distortion_parameters) = to_distortion(info)?;
                Ok(CameraParams {
                    width: info.width,
                    height: info.height,
                    principal: [info.intrinsics[2] as f32, info.intrinsics[5] as f32],
                    focal: [info.intrinsics[0] as f32, info.intrinsics[4] as f32],
                    rig_from_camera: to_cuv_pose(&rig_camera.rig_from_camera),
                    distortion_model,
                    distortion_parameters,
                })
            })
            .collect();
        let cameras = match cameras {
            Ok(cameras) => cameras,
            Err(message) => {
                // camera_info is fixed once the rig is, so a retry would only repeat this.
                self.tracker_unbuildable = true;
                error!(error = %message, "cuvslam tracker not built; this module will not publish odometry");
                return;
            }
        };

        let mut imu_calibration = None;
        if self.config.enable_imu {
            let Some(imu_model) = &self.imu_model else {
                warn_throttled!(
                    "cuvslam: enable_imu is on but no imu_info has arrived. Publish \
                     imu_info, or turn enable_imu off.",
                );
                return;
            };
            let imu_frame = &imu_model.frame_id;
            let Some(rig_from_imu) = tf.latest(self.rig_frame(), imu_frame) else {
                warn_throttled!(
                    key = (&imu_frame,);
                    imu_frame = %imu_frame,
                    "cuvslam: enable_imu is on but tf does not place the IMU. Publish the \
                     transform from the rig frame to it, or turn enable_imu off.",
                );
                return;
            };
            imu_calibration = Some(ffi::CuvImuCalibration {
                rig_from_imu: to_cuv_pose(&rig_from_imu),
                gyroscope_noise_density: imu_model.gyro_noise_density as f32,
                gyroscope_random_walk: imu_model.gyro_random_walk as f32,
                accelerometer_noise_density: imu_model.accel_noise_density as f32,
                accelerometer_random_walk: imu_model.accel_random_walk as f32,
                frequency: imu_model.frequency as f32,
            });
        }

        let mode = self.mode;
        let mut tracker_config = ffi::CuvConfig {
            odometry_mode: odometry_mode(mode, self.config.enable_imu),
            use_gpu: self.config.use_gpu,
            // cuVSLAM: "Rectified stereo camera mode only works with 1+ stereo cameras".
            rectified_stereo_camera: self.rig_rectified() && mode == Mode::Stereo,
            rgbd_depth_scale_factor: 1.0,
            rgbd_depth_camera_id: -1,
            // Multisensor mode only; this module never selects it.
            multisensor_depth_scale_factor: 1.0,
            multisensor_depth_stereo_tracking: false,
        };
        if mode == Mode::Rgbd {
            // try_track only reaches here with a depth image in hand, so its own frame_id picks the
            // scale. cuVSLAM's RGBD mode takes one scale because it takes one depth camera.
            let depth_frame = self
                .depth
                .as_ref()
                .map(|depth| depth.frame_id.clone())
                .unwrap_or_default();
            tracker_config.rgbd_depth_scale_factor =
                self.depth_config(&depth_frame).depth_units_per_meter as f32;
            // align_depth delivers in cameras[0]'s frame; the -1 default silently ignores depth.
            tracker_config.rgbd_depth_camera_id = 0;
        }
        let mut depth_ids = Vec::new();
        if mode == Mode::Multisensor {
            depth_ids = self.depth_camera_ids();
            // The SDK has one scale for every depth camera. A rig whose cameras agree uses
            // it directly; a mixed rig gets each depth converted to float32 metres instead.
            let units = self.uniform_depth_units();
            self.mixed_depth_units = units.is_none() && !depth_ids.is_empty();
            tracker_config.multisensor_depth_scale_factor = units.unwrap_or(1.0) as f32;
        }

        let vslam = match Tracker::new(
            &cameras,
            imu_calibration.as_ref(),
            &depth_ids,
            &tracker_config,
        ) {
            Ok(vslam) => vslam,
            Err(message) => {
                let fallback_config = ffi::CuvConfig {
                    use_gpu: !tracker_config.use_gpu,
                    ..tracker_config
                };
                match Tracker::new(
                    &cameras,
                    imu_calibration.as_ref(),
                    &depth_ids,
                    &fallback_config,
                ) {
                    Ok(vslam) => {
                        warn!(
                            configured_use_gpu = tracker_config.use_gpu,
                            error = %message,
                            "cuvslam tracker construction failed with the configured \
                             backend; this build only carries the other one, using it"
                        );
                        vslam
                    }
                    Err(fallback_message) => {
                        // Nothing about the rig changes later, so a retry would only repeat this.
                        self.tracker_unbuildable = true;
                        error!(
                            configured_use_gpu = tracker_config.use_gpu,
                            configured_error = %message,
                            fallback_error = %fallback_message,
                            "cuvslam tracker construction failed on both backends; \
                             this module will not publish odometry"
                        );
                        return;
                    }
                }
            }
        };
        self.vslam = Some(vslam);
        info!(
            cameras = cameras.len(),
            width = cameras[0].width,
            height = cameras[0].height,
            rig_frames = self
                .cameras
                .iter()
                .map(|camera| camera.frame.as_str())
                .collect::<Vec<_>>()
                .join(", "),
            "cuvslam tracker created"
        );
    }

    fn clear_frame_set(&mut self) {
        for camera in &mut self.cameras {
            camera.image = None;
            camera.depth = None;
        }
        self.depth = None;
    }

    fn try_track(&mut self, tf: &dyn TfLookup) -> Option<OdometryEstimate> {
        let mode = self.mode;
        if self.cameras.is_empty() || (mode == Mode::Rgbd && self.depth.is_none()) {
            return None;
        }
        if self.cameras.iter().any(|camera| camera.image.is_none()) {
            return None;
        }
        if mode == Mode::Multisensor
            && (0..self.cameras.len()).any(|index| {
                self.camera_config(&self.cameras[index].frame)
                    .provides_depth
                    && self.cameras[index].depth.is_none()
            })
        {
            return None;
        }
        self.ensure_tracker(tf);
        self.vslam.as_ref()?;

        let stamps: Vec<i64> = self
            .cameras
            .iter()
            .filter_map(|camera| camera.image.as_ref().map(|image| image.timestamp_ns))
            .collect();
        let (Some(&oldest), Some(&newest)) = (stamps.iter().min(), stamps.iter().max()) else {
            return None;
        };
        let skew_limit_ns = self.skew_limit_ns();
        if newest - oldest > skew_limit_ns {
            self.skew_rejects += 1;
            warn_throttled!(
                rejected = self.skew_rejects,
                skew_ms = (newest - oldest) as f64 / 1.0e6,
                limit_ms = skew_limit_ns as f64 / 1.0e6,
                "cuvslam frame sets exceed the skew limit. Sync the cameras, or raise \
                 max_skew_ms past the skew above.",
            );
            return None;
        }
        // cuVSLAM rejects a frame that is not strictly newer than the last one.
        if self.last_ts_ns.is_some_and(|last| newest <= last) {
            self.clear_frame_set();
            return None;
        }

        let depth_choice = if mode == Mode::Rgbd {
            // Reprojection inputs still missing means retry on the next message.
            Some(self.align_depth(tf)?)
        } else {
            None
        };

        if mode == Mode::Multisensor && self.mixed_depth_units {
            let conversions: Vec<(usize, f64)> = (0..self.cameras.len())
                .filter(|&index| self.cameras[index].depth.is_some())
                .map(|index| {
                    let units = self
                        .camera_config(&self.cameras[index].frame)
                        .depth_units_per_meter;
                    (index, units)
                })
                .collect();
            for (index, units) in conversions {
                let RigCamera {
                    depth,
                    depth_meters,
                    ..
                } = &mut self.cameras[index];
                if let Some(depth) = depth.as_ref() {
                    depth_to_meters(depth, units, depth_meters);
                }
            }
        }

        let vslam = self.vslam.as_mut()?;
        // A late sample can leave the deque unsorted, so drain from the front.
        while self
            .pending_imu
            .front()
            .is_some_and(|m| m.timestamp_ns <= newest)
        {
            let Some(measurement) = self.pending_imu.pop_front() else {
                break;
            };
            if let Err(message) = vslam.register_imu(&measurement) {
                warn_throttled!(key = (&message,); error = %message, "cuvslam rejected an IMU sample");
            }
        }

        let result = {
            let images: Vec<ImageRef> = self
                .cameras
                .iter()
                .enumerate()
                .filter_map(|(index, camera)| {
                    let image = camera.image.as_ref()?;
                    Some(ImageRef {
                        pixels: &image.data,
                        width: image.width,
                        height: image.height,
                        encoding: image_encoding(&image.encoding),
                        data_type: ffi::CUV_DATA_UINT8,
                        timestamp_ns: newest,
                        camera_index: index as u32,
                    })
                })
                .collect();
            let mut depths: Vec<ImageRef> = depth_choice
                .iter()
                .map(|choice| {
                    let depth = match choice {
                        DepthChoice::Passthrough => self.depth.as_ref().unwrap_or(&self.aligned_depth),
                        DepthChoice::Aligned => &self.aligned_depth,
                    };
                    ImageRef {
                        pixels: &depth.data,
                        width: depth.width,
                        height: depth.height,
                        encoding: ffi::CUV_ENCODING_MONO,
                        data_type: ffi::CUV_DATA_UINT16,
                        timestamp_ns: newest,
                        camera_index: images.first().map_or(0, |image| image.camera_index),
                    }
                })
                .collect();
            if mode == Mode::Multisensor {
                for (index, camera) in self.cameras.iter().enumerate() {
                    let Some(depth) = camera.depth.as_ref() else {
                        continue;
                    };
                    depths.push(if self.mixed_depth_units {
                        ImageRef {
                            pixels: &camera.depth_meters,
                            width: depth.width,
                            height: depth.height,
                            encoding: ffi::CUV_ENCODING_MONO,
                            data_type: ffi::CUV_DATA_FLOAT32,
                            timestamp_ns: newest,
                            camera_index: index as u32,
                        }
                    } else {
                        ImageRef {
                            pixels: &depth.data,
                            width: depth.width,
                            height: depth.height,
                            encoding: ffi::CUV_ENCODING_MONO,
                            data_type: if depth.encoding == "32FC1" {
                                ffi::CUV_DATA_FLOAT32
                            } else {
                                ffi::CUV_DATA_UINT16
                            },
                            timestamp_ns: newest,
                            camera_index: index as u32,
                        }
                    });
                }
            }
            vslam.track(&images, &depths)
        };
        self.frames += 1;
        self.last_ts_ns = Some(newest);
        self.clear_frame_set();

        let estimate = match result {
            Ok(estimate) => estimate,
            Err(message) => {
                // The shim catches Track()'s C++ exception.
                error!(error = %message, "cuvslam Track failed");
                return None;
            }
        };

        let Some((pose, rig_covariance)) = estimate.world_from_rig else {
            if self.was_tracking {
                self.segment_id += 1;
                self.was_tracking = false;
                // Speed against the pre-loss pose would be meaningless across the untracked gap.
                self.previous_raw = None;
                warn!(segment = self.segment_id, "cuvslam tracking lost");
            }
            return None;
        };
        // cuVSLAM tracks rig_frame(); the published pose is output_frame_id.
        let (Some(base_from_rig), Some(rig_from_base)) = (self.base_from_rig, self.rig_from_base)
        else {
            return None;
        };
        let raw_pose = base_from_rig * cuv_pose_to_isometry(&pose) * rig_from_base;
        // NaN, the tracker's unconstrained marker, survives the product and still trips the gate.
        self.covariance = self.covariance_adjoint
            * Matrix6::from_row_slice(&rig_covariance)
            * self.covariance_adjoint.transpose();
        let translation_variances = [
            self.covariance[(0, 0)],
            self.covariance[(1, 1)],
            self.covariance[(2, 2)],
        ];
        let translation_std = translation_variances
            .iter()
            .fold(f64::NEG_INFINITY, |a, b| a.max(*b))
            .sqrt();
        // f64::max skips NaN, so unconstrained frames need the explicit finiteness check.
        let translation_finite = translation_variances
            .iter()
            .all(|variance| variance.is_finite());
        let mut gate_frame = false;
        if self.config.covariance_gate_translation_std > 0.0
            && self.was_tracking
            && (!translation_finite
                || translation_std > self.config.covariance_gate_translation_std)
        {
            gate_frame = true;
            self.covariance_gated += 1;
            warn_throttled!(
                translation_std,
                gated = self.covariance_gated,
                limit = self.config.covariance_gate_translation_std,
                "cuvslam covariance gate holding pose. Raise \
                 covariance_gate_translation_std to accept poses this uncertain.",
            );
        }
        // previous_raw advances even on gated frames: after a teleport only the jump frame trips.
        if self.config.speed_gate_max_linear > 0.0 || self.config.speed_gate_max_angular > 0.0 {
            if let Some(previous_raw) = &self.previous_raw {
                // Track() rejects non-increasing stamps, so dt is strictly positive here.
                let dt = (estimate.timestamp_ns - self.previous_raw_ns) as f64 / 1.0e9;
                let linear_speed =
                    (raw_pose.translation.vector - previous_raw.translation.vector).norm() / dt;
                let angular_speed = previous_raw.rotation.angle_to(&raw_pose.rotation) / dt;
                if (self.config.speed_gate_max_linear > 0.0
                    && linear_speed > self.config.speed_gate_max_linear)
                    || (self.config.speed_gate_max_angular > 0.0
                        && angular_speed > self.config.speed_gate_max_angular)
                {
                    gate_frame = true;
                    self.speed_gated += 1;
                    warn_throttled!(
                        linear_mps = linear_speed,
                        angular_rps = angular_speed,
                        gated = self.speed_gated,
                        max_linear = self.config.speed_gate_max_linear,
                        max_angular = self.config.speed_gate_max_angular,
                        "cuvslam speed gate holding pose. Raise speed_gate_max_linear / \
                         speed_gate_max_angular to accept motion this fast.",
                    );
                }
            }
        }
        self.previous_raw = Some(raw_pose);
        self.previous_raw_ns = estimate.timestamp_ns;
        let rebase = self.rebase.unwrap_or_else(Isometry3::identity);
        let world_from_base = self.world_from_base.unwrap_or_else(Isometry3::identity);
        if gate_frame {
            // Hold the pose and rebase so only post-recovery deltas reach the output.
            self.rebase = Some(world_from_base * raw_pose.inverse());
        } else {
            self.world_from_base = Some(rebase * raw_pose);
        }
        self.was_tracking = true;
        self.tracked += 1;
        Some(self.output(estimate.timestamp_ns))
    }

    fn output(&self, timestamp_ns: i64) -> OdometryEstimate {
        OdometryEstimate {
            timestamp_ns,
            frame_id: self.config.odom_frame_id.clone(),
            child_frame_id: self.config.output_frame_id.clone(),
            pose: self.world_from_base.unwrap_or_else(Isometry3::identity),
            pose_covariance: self.covariance,
            ..Default::default()
        }
    }

    pub fn report(&self) {
        info!(
            frames = self.frames,
            tracked = self.tracked,
            resets = self.segment_id,
            imu_samples = self.imu_samples,
            imu_dropped_before_start = self.imu_dropped,
            skew_rejects = self.skew_rejects,
            depth_reprojected = self.depth_reprojected,
            covariance_gated = self.covariance_gated,
            speed_gated = self.speed_gated,
            unmatched_images = self.unplaced_images,
            "cuvslam odometry counters"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::{Translation3, UnitQuaternion};

    fn stamped(timestamp_ns: i64) -> ImageFrame {
        ImageFrame { timestamp_ns, ..Default::default() }
    }

    fn stamps(queue: &VecDeque<ImageFrame>) -> Vec<i64> {
        queue.iter().map(|image| image.timestamp_ns).collect()
    }

    #[test]
    fn a_frame_set_is_matched_by_stamp_when_one_stream_lags() {
        // The left camera's stream is three frames ahead of the right's.
        let mut queues = vec![
            [0, 100, 200, 300].map(stamped).into_iter().collect::<VecDeque<_>>(),
            VecDeque::new(),
        ];
        assert!(take_frame_set(&mut queues, 1, i64::MAX).is_none());
        queues[1].push_back(stamped(0));
        let set = take_frame_set(&mut queues, 1, i64::MAX).expect("both have frame 0");
        assert_eq!(set.iter().map(|image| image.timestamp_ns).collect::<Vec<_>>(), [0, 0]);
        assert_eq!(stamps(&queues[0]), [100, 200, 300]);
        queues[1].push_back(stamped(100));
        queues[1].push_back(stamped(200));
        let set = take_frame_set(&mut queues, 1, i64::MAX).expect("frame 200 is the newest common");
        assert_eq!(set.iter().map(|image| image.timestamp_ns).collect::<Vec<_>>(), [200, 200]);
        assert_eq!(stamps(&queues[0]), [300]);
        assert!(queues[1].is_empty());
    }

    #[test]
    fn an_image_whose_partner_was_dropped_is_dropped_too() {
        // The right camera lost frame 100; the left's frame 100 can never pair.
        let mut queues = vec![
            [100, 200].map(stamped).into_iter().collect::<VecDeque<_>>(),
            [200].map(stamped).into_iter().collect::<VecDeque<_>>(),
        ];
        let set = take_frame_set(&mut queues, 1, i64::MAX).expect("frame 200 pairs");
        assert_eq!(set[0].timestamp_ns, 200);
        assert!(queues.iter().all(VecDeque::is_empty));
    }

    #[test]
    fn a_dead_cameras_partner_keeps_only_the_frame_gap() {
        // The right camera stopped at frame 0; the left kept going for 3 s.
        let second = 1_000_000_000;
        let mut queues = vec![
            (1..=30).map(|i| stamped(i * second / 10)).collect::<VecDeque<_>>(),
            VecDeque::new(),
        ];
        assert!(take_frame_set(&mut queues, 1, second).is_none());
        assert_eq!(stamps(&queues[0]), (20..=30).map(|i| i * second / 10).collect::<Vec<_>>());
    }

    #[test]
    fn adjoint_of_identity_is_identity() {
        assert_eq!(se3_adjoint(&Isometry3::identity()), Matrix6::identity());
    }

    #[test]
    fn adjoint_pure_rotation_has_no_coupling() {
        let rotation = UnitQuaternion::from_euler_angles(0.0, 0.0, std::f64::consts::FRAC_PI_2);
        let adjoint = se3_adjoint(&Isometry3::from_parts(Translation3::identity(), rotation));
        let rotation_matrix = rotation.to_rotation_matrix().into_inner();
        assert!((adjoint.fixed_view::<3, 3>(0, 0) - rotation_matrix).norm() < 1.0e-12);
        assert!(adjoint.fixed_view::<3, 3>(0, 3).norm() < 1.0e-12);
        assert!((adjoint.fixed_view::<3, 3>(3, 3) - rotation_matrix).norm() < 1.0e-12);
        assert!(adjoint.fixed_view::<3, 3>(3, 0).norm() < 1.0e-12);
    }

    #[test]
    fn adjoint_translation_couples_rotation_into_translation() {
        let lever_arm =
            Isometry3::from_parts(Translation3::new(2.0, 0.0, 0.0), UnitQuaternion::identity());
        let adjoint = se3_adjoint(&lever_arm);
        assert!((adjoint[(1, 5)] + 2.0).abs() < 1.0e-12); // y <- yaw
        assert!((adjoint[(2, 4)] - 2.0).abs() < 1.0e-12); // z <- pitch
        assert_eq!(adjoint.fixed_view::<3, 3>(0, 0), Matrix3::identity());
    }

    #[test]
    fn adjoint_moves_covariance_between_frames() {
        // A 2 m lever arm turns rig yaw variance into base y variance: var_y = arm^2 * var_yaw.
        let lever_arm =
            Isometry3::from_parts(Translation3::new(2.0, 0.0, 0.0), UnitQuaternion::identity());
        let adjoint = se3_adjoint(&lever_arm);
        let mut rig_covariance = Matrix6::zeros();
        rig_covariance[(5, 5)] = 0.01; // yaw
        let base_covariance = adjoint * rig_covariance * adjoint.transpose();
        assert!((base_covariance[(1, 1)] - 0.04).abs() < 1.0e-12);
        assert!((base_covariance[(5, 5)] - 0.01).abs() < 1.0e-12);
    }

    #[test]
    fn left_swap_when_partner_sits_at_negative_x() {
        let left =
            Isometry3::from_parts(Translation3::new(0.0, 0.0, 0.0), UnitQuaternion::identity());
        let right = Isometry3::from_parts(
            Translation3::new(0.12, 0.0, 0.0),
            UnitQuaternion::identity(),
        );
        assert!(!needs_left_swap(&left, &right));
        assert!(needs_left_swap(&right, &left));
    }

    #[test]
    fn odometry_mode_selection() {
        assert_eq!(odometry_mode(Mode::Rgbd, false), ffi::CUV_ODOMETRY_RGBD);
        assert_eq!(odometry_mode(Mode::Mono, false), ffi::CUV_ODOMETRY_MONO);
        assert_eq!(
            odometry_mode(Mode::Stereo, false),
            ffi::CUV_ODOMETRY_MULTICAMERA
        );
        assert_eq!(
            odometry_mode(Mode::Stereo, true),
            ffi::CUV_ODOMETRY_INERTIAL
        );
        // Multisensor reads the IMU calibration itself; there is no separate inertial variant.
        assert_eq!(
            odometry_mode(Mode::Multisensor, false),
            ffi::CUV_ODOMETRY_MULTISENSOR
        );
        assert_eq!(
            odometry_mode(Mode::Multisensor, true),
            ffi::CUV_ODOMETRY_MULTISENSOR
        );
    }

    #[test]
    fn multisensor_without_cameras_is_refused_rather_than_discovering_forever() {
        let config = CuvslamOdometryConfig {
            camera_mode: "multisensor".to_string(),
            ..Default::default()
        };
        let error = CuvslamCore::new(config).err().expect("must not build");
        assert!(error.contains("cameras"), "{error}");
    }

    #[test]
    fn depth_to_meters_converts_uint16_with_padded_rows() {
        let depth = ImageFrame {
            width: 2,
            height: 2,
            encoding: "16UC1".to_string(),
            step: 6, // two padding bytes per row
            data: vec![
                0x88, 0x13, 0xd0, 0x07, 0, 0, // 5000, 2000, pad
                0xe8, 0x03, 0x00, 0x00, 0, 0, // 1000, 0, pad
            ],
            ..Default::default()
        };
        let mut out = Vec::new();
        depth_to_meters(&depth, 1000.0, &mut out);
        let values: Vec<f32> = out
            .as_chunks::<4>()
            .0
            .iter()
            .map(|bytes| f32::from_le_bytes(*bytes))
            .collect();
        assert_eq!(values, vec![5.0, 2.0, 1.0, 0.0]);
    }

    #[test]
    fn depth_to_meters_rescales_float_sources() {
        let mut data = Vec::new();
        for value in [1500.0f32, 250.0] {
            data.extend_from_slice(&value.to_le_bytes());
        }
        let depth = ImageFrame {
            width: 2,
            height: 1,
            encoding: "32FC1".to_string(),
            step: 8,
            data,
            ..Default::default()
        };
        let mut out = Vec::new();
        depth_to_meters(&depth, 500.0, &mut out);
        let values: Vec<f32> = out
            .as_chunks::<4>()
            .0
            .iter()
            .map(|bytes| f32::from_le_bytes(*bytes))
            .collect();
        assert_eq!(values, vec![3.0, 0.5]);
    }

    #[test]
    fn an_unknown_camera_mode_is_refused_rather_than_becoming_mono() {
        let config = CuvslamOdometryConfig {
            camera_mode: "steREO".to_string(),
            ..Default::default()
        };
        let error = CuvslamCore::new(config).err().expect("must not build");
        assert!(error.contains("camera_mode"), "{error}");
    }

    #[test]
    fn enable_imu_outside_stereo_is_refused_rather_than_dropped() {
        for camera_mode in ["mono", "rgbd"] {
            let config = CuvslamOdometryConfig {
                camera_mode: camera_mode.to_string(),
                enable_imu: true,
                ..Default::default()
            };
            let error = CuvslamCore::new(config).err().expect("must not build");
            assert!(error.contains("enable_imu"), "{camera_mode}: {error}");
        }
    }

    #[test]
    fn encoding_declares_color_as_rgb() {
        assert_eq!(image_encoding("mono8"), ffi::CUV_ENCODING_MONO);
        assert_eq!(image_encoding("rgb8"), ffi::CUV_ENCODING_RGB);
        assert_eq!(image_encoding("bgr8"), ffi::CUV_ENCODING_RGB);
    }
}
