// Copyright 2026 Dimensional Inc.
// SPDX-License-Identifier: Apache-2.0
//
// One filter fed by every sensor: any number of IMUs, lidars, cameras (through the cuVSLAM
// tracker) and odometry sources, each placed relative to the output frame by tf. The output
// frame is the body the filter estimates.

use serde::{Deserialize, Serialize};

use nalgebra::{Isometry3, Matrix3, Quaternion, Translation3, UnitQuaternion, Vector3};

use std::collections::VecDeque;

use crate::cuvslam_odometry::{CameraConfig, CuvslamCore, CuvslamOdometryConfig};
use crate::odometry_fusion::lio_odometry::{
    point_lio_imu, DeskewedScan, ImuSetup, LioConfig, LioOdometry, LioPose,
};
use crate::odometry_fusion::{
    header_seconds, DeskewConfig, DeskewFrame, ImuConfig, InitialStds, LevelConfig,
    LidarConfig, MapConfig, ProcessNoise, SourceConfig, SourceKind,
};
use crate::types::{
    CameraModel, ImageFrame, ImuSample, LidarScan, OdometryEstimate, PointCloud, TfLookup, Twist,
};
use crate::log::WaitBound;
use crate::warn_throttled;

/// The tracker's own drifting world frame: it never leaves this struct.
const VISUAL_ODOM_FRAME_ID: &str = "visual_odom";

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DimSlamCoreConfig {
    /// "stereo", "mono", "rgbd" or "multisensor". Mono is accurate only up to scale.
    pub camera_mode: String,
    /// In cuVSLAM's index order: the rig cameras first (two for stereo, the whole list for
    /// multisensor, one otherwise), then any settings-only streams such as an rgbd depth
    /// camera. Empty discovers the rig off camera_info; multisensor requires the list.
    pub cameras: Vec<CameraConfig>,
    /// Needs a libcuvslam built with ENFORCE_GPU=OFF; stock SDK binaries are GPU-only.
    pub use_gpu: bool,
    /// Empty means output_frame_id; NVIDIA's examples use the left camera's optical frame.
    pub rig_frame_id: String,
    /// Parent of the loop-closure correction, carried so a caller's frame naming survives.
    pub map_frame_id: String,
    /// Meters; over this the frame's motion is dropped and later frames rebase onto the held
    /// pose. 0 disables.
    pub covariance_gate_translation_std: f64,
    /// A teleport the covariance gate believes: m/s and rad/s against the previous raw pose.
    pub speed_gate_max_linear: f64,
    pub speed_gate_max_angular: f64,
    /// Stamp spread one frame set may span, milliseconds; the default is cuVSLAM's 1 ms contract.
    pub max_skew_ms: f64,
    /// s: anything waiting (images for partners, scans and IMU samples for each other, measurements for the filter)
    /// is dropped this far behind the newest of its kind, counted and warned of. The default is cuVSLAM's own max_frame_delta_s.
    #[serde(alias = "max_frame_delta_s")]
    pub max_wait_s: f64,
    /// Noise of the tracker's frame-to-frame motion, [x y z roll pitch yaw], fused as a
    /// `pose_delta` source: <0 the tracker's own covariance (the default: a lost or
    /// uninitialized tracker reports it enormous), >0 fixed, 0 drops a translation axis and
    /// gives a rotation axis the camera's own (a feature located to one pixel turns the ray by
    /// 1/fx). A mono camera's translation has no scale and is never fused.
    pub visual_odom_pose_variances: [f64; 6],

    /// Frame the output is stamped in.
    pub odom_frame_id: String,
    /// The body the filter estimates: every sensor is placed relative to it by tf.
    pub output_frame_id: String,
    /// The first drives the filter between scans and levels it; samples from frames not
    /// listed are dropped.
    pub imus: Vec<ImuConfig>,
    /// Scans from frames not listed are dropped.
    pub lidars: Vec<LidarConfig>,
    /// External sources, each identified by the transform its estimates carry.
    pub odom_sources: Vec<SourceConfig>,
    pub process_noise: ProcessNoise,
    /// m/s^2 per g: IMU samples arrive in m/s^2 and are divided by this.
    pub standard_gravity: f64,
    /// m/s^2: the gravity of the filter's world, set when the first IMU levels it, and what one
    /// g of an accelerometer is taken to read (Point-LIO's G_m_s2).
    pub initial_gravity_estimate: f64,
    pub initial_stds: InitialStds,
    pub map: MapConfig,
    /// Gate on source measurements: <0 the 99% chi-squared bound of their rows (Point-LIO's
    /// own, the default), 0 no gate, >0 this many times their row count in squared
    /// Mahalanobis distance.
    pub outlier_rejection_allowed_variance: f64,
    /// m: a pose farther than this from the origin is not published (the filter has run
    /// away); 0 disables.
    pub max_position_m: f64,
    /// Virtual zero-twist [vx vy vz wx wy wz] fused after each source update (needs an IMU):
    /// >0 pins that axis to zero with this variance (e.g. non-holonomic vy, vz), 0 frees it.
    pub per_dimension_error_variance: [f64; 6],
    /// Publishes every this-many-th pose the filter produces (one per scan with a lidar).
    pub publish_every: u32,
    /// s between repeats of one throttled warning.
    pub warn_throttle_s: f64,
    /// Each scan deskewed by the filter's own trajectory, read with `take_deskewed`. Off by default.
    pub deskew: DeskewConfig,
}

/// Defers to the tracker so a field's default cannot drift from the core that reads it.
impl Default for DimSlamCoreConfig {
    fn default() -> Self {
        let cuvslam = CuvslamOdometryConfig::default();
        Self {
            camera_mode: cuvslam.camera_mode,
            cameras: cuvslam.cameras,
            use_gpu: cuvslam.use_gpu,
            rig_frame_id: cuvslam.rig_frame_id,
            map_frame_id: cuvslam.map_frame_id,
            covariance_gate_translation_std: cuvslam.covariance_gate_translation_std,
            speed_gate_max_linear: cuvslam.speed_gate_max_linear,
            speed_gate_max_angular: cuvslam.speed_gate_max_angular,
            max_skew_ms: cuvslam.max_skew_ms,
            max_wait_s: cuvslam.max_wait_s,
            visual_odom_pose_variances: [-1.0; 6],
            odom_frame_id: "odom".to_string(),
            output_frame_id: "base_link".to_string(),
            imus: Vec::new(),
            lidars: Vec::new(),
            odom_sources: Vec::new(),
            process_noise: ProcessNoise::default(),
            standard_gravity: 9.80665,
            initial_gravity_estimate: LevelConfig::default().gravity,
            initial_stds: InitialStds::default(),
            map: MapConfig::default(),
            outlier_rejection_allowed_variance: -1.0,
            max_position_m: 0.0,
            per_dimension_error_variance: [0.0; 6],
            publish_every: 1,
            warn_throttle_s: 10.0,
            deskew: DeskewConfig::default(),
        }
    }
}

/// One input scan deskewed: stamped at its end, in the output frame at that instant or the
/// odom frame (`deskew.frame`), with the lidar it came from.
#[derive(Clone, Debug, Default)]
pub struct DeskewedCloud {
    pub cloud: PointCloud,
    /// 0..255 per point, as the scan's intensities.
    pub intensities: Vec<f32>,
    /// Index of its lidar in `lidars`, and that lidar's frame.
    pub lidar: usize,
    pub lidar_frame_id: String,
    /// With a labeling body mask: each point's body label (0 = off the body; k = the mask's k-th label name), else empty.
    pub labels: Vec<u32>,
}

/// A source's running state: its previous message (for its steps) and, for a `pose` source,
/// where its world sits in the filter's.
#[derive(Clone, Debug, Default)]
struct SourceState {
    config: SourceConfig,
    previous: Option<(u64, i64, Isometry3<f64>)>,
    world_from_source: Option<Isometry3<f64>>,
}

/// Odometry from any set of sensors: cuVSLAM tracking, IMUs, lidars and other odometry
/// sources, fused in one filter.
///
/// Feed it frames, IMU samples, scans and other sources' estimates, then ask for output.
pub struct DimSlamCore {
    visual_odometry: CuvslamCore,
    odometry: Box<LioOdometry>,
    output_frame_id: String,
    odom_frame_id: String,
    imus: Vec<String>,
    /// s, per IMU: added to its stamps.
    imu_time_offsets: Vec<f64>,
    lidars: Vec<String>,
    standard_gravity: f64,
    max_position_m: f64,
    publish_every: u32,
    /// Poses the filter has produced, for `publish_every`.
    produced: u64,
    /// None: each scan's own lidar frame.
    deskew_frame_id: Option<String>,
    /// The configured sources, then the tracker.
    sources: Vec<SourceState>,
    /// rad^2: one frame's rotation variance from the camera's focal length, once known.
    focal_variance: Option<f64>,
    /// A mono tracker's translation has no scale.
    mono: bool,
    /// Every pose published since the last take, oldest first, back no further than the wait bound (a caller may
    /// only ever read `location_at`).
    published: VecDeque<OdometryEstimate>,
    published_wait: WaitBound,
}

impl DimSlamCore {
    pub fn new(config: DimSlamCoreConfig) -> Result<Self, String> {
        let mono = config.camera_mode == "mono";
        let visual_odometry = CuvslamCore::new(CuvslamOdometryConfig {
            camera_mode: config.camera_mode,
            cameras: config.cameras,
            use_gpu: config.use_gpu,
            odom_frame_id: VISUAL_ODOM_FRAME_ID.to_string(),
            output_frame_id: config.output_frame_id.clone(),
            rig_frame_id: config.rig_frame_id,
            map_frame_id: config.map_frame_id,
            covariance_gate_translation_std: config.covariance_gate_translation_std,
            speed_gate_max_linear: config.speed_gate_max_linear,
            speed_gate_max_angular: config.speed_gate_max_angular,
            // The filter owns the IMUs; cuVSLAM's own inertial mode would double-count them.
            enable_imu: false,
            max_skew_ms: config.max_skew_ms,
            max_wait_s: config.max_wait_s,
        })?;
        crate::log::set_throttle_interval(config.warn_throttle_s);
        let mut lio = LioConfig::default();
        let noise = config.process_noise;
        lio.process[0] = noise.velocity;
        lio.process[1] = noise.angular_velocity;
        lio.process[2] = noise.specific_force;
        lio.initial = config.initial_stds;
        lio.map = config.map;
        lio.outlier_gate = config.outlier_rejection_allowed_variance;
        lio.zero_twist = config.per_dimension_error_variance;
        lio.deskew = config.deskew.clone();
        lio.wait.max_s = config.max_wait_s;
        lio.level = LevelConfig {
            gravity: config.initial_gravity_estimate,
            samples: config.imus.first().map_or(LevelConfig::default().samples, |imu| imu.init_samples),
            gyro_limit: config.imus.first().map_or(0.0, |imu| imu.init_gyro_limit),
        };
        let imus = config
            .imus
            .iter()
            .map(|imu| {
                let mut measurement = point_lio_imu();
                measurement.gyro_variance = imu.gyro_variance;
                measurement.accel_variance = imu.accel_variance;
                measurement.clip_fraction = imu.clip_fraction;
                measurement.accel_scale = config.initial_gravity_estimate / 1.0;
                let level = |clip: f64| if clip > 0.0 { clip } else { f64::INFINITY };
                measurement.clip = (imu.gyro_clip > 0.0 || imu.accel_clip_g > 0.0).then_some((level(imu.gyro_clip), level(imu.accel_clip_g)));
                let mut setup = ImuSetup::new(
                    measurement,
                    [imu.gyro_bias_random_walk, imu.accel_bias_random_walk],
                );
                setup.densities = [
                    imu.gyro_noise_density,
                    imu.accel_noise_density,
                    imu.gyro_random_walk,
                    imu.accel_random_walk,
                ];
                setup.rate_samples = imu.init_samples;
                setup
            })
            .collect();
        let mut sources: Vec<SourceState> = config
            .odom_sources
            .into_iter()
            .map(|config| SourceState {
                config,
                ..Default::default()
            })
            .collect();
        sources.push(SourceState {
            config: SourceConfig {
                parent_frame_id: VISUAL_ODOM_FRAME_ID.to_string(),
                child_frame_id: config.output_frame_id.clone(),
                kind: SourceKind::PoseDelta,
                pose_variances: config.visual_odom_pose_variances,
                ..Default::default()
            },
            ..Default::default()
        });
        Ok(Self {
            visual_odometry,
            odometry: Box::new(LioOdometry::new(lio, imus, config.lidars.clone())),
            standard_gravity: config.standard_gravity,
            max_position_m: config.max_position_m,
            publish_every: config.publish_every.max(1),
            produced: 0,
            deskew_frame_id: match config.deskew.frame {
                DeskewFrame::Output => Some(config.output_frame_id.clone()),
                DeskewFrame::Odom => Some(config.odom_frame_id.clone()),
                DeskewFrame::Lidar => None,
            },
            output_frame_id: config.output_frame_id,
            odom_frame_id: config.odom_frame_id,
            imu_time_offsets: config.imus.iter().map(|imu| imu.time_offset_s).collect(),
            imus: config.imus.into_iter().map(|imu| imu.frame_id).collect(),
            lidars: config
                .lidars
                .into_iter()
                .map(|lidar| lidar.frame_id)
                .collect(),
            sources,
            focal_variance: None,
            mono,
            published: VecDeque::new(),
            published_wait: WaitBound { max_s: config.max_wait_s, dropped: 0 },
        })
    }

    pub fn handle_camera_info(&mut self, info: CameraModel, tf: &dyn TfLookup) {
        let focal = info.intrinsics[0];
        if self.focal_variance.is_none() && focal > 0.0 {
            self.focal_variance = Some(1.0 / (focal * focal));
        }
        self.visual_odometry.handle_camera_info(info, tf);
    }

    pub fn handle_depth_camera_info(&mut self, info: CameraModel) {
        self.visual_odometry.handle_depth_camera_info(info);
    }

    pub fn handle_image(&mut self, img: ImageFrame, tf: &dyn TfLookup) {
        let tracked = self.visual_odometry.handle_image(img, tf);
        let segment = self.visual_odometry.segment();
        self.handle_tracked(tracked, segment);
    }

    /// The tracker's estimate for an image without fusing it, and the tracking segment it
    /// belongs to: with `handle_tracked`, lets a caller record the tracker and replay it later.
    pub fn track_image(
        &mut self,
        img: ImageFrame,
        tf: &dyn TfLookup,
    ) -> (Option<OdometryEstimate>, u64) {
        let tracked = self.visual_odometry.handle_image(img, tf);
        (tracked, self.visual_odometry.segment())
    }

    /// Fuses an estimate `track_image` returned, in this run or a recorded one.
    pub fn handle_tracked(&mut self, tracked: Option<OdometryEstimate>, segment: u64) {
        // A tracker's first estimate can come back unstamped.
        let Some(estimate) = tracked.filter(|e| e.timestamp_ns != 0) else {
            return;
        };
        let Some(visual) = self.sources.len().checked_sub(1) else {
            return;
        };
        let Some(mut variances) = self.sources.get(visual).map(|s| s.config.pose_variances) else {
            return;
        };
        if self.mono {
            variances[..3].fill(0.0);
        }
        for variance in &mut variances[3..] {
            if *variance == 0.0 {
                *variance = self.focal_variance.unwrap_or(0.0);
            }
        }
        self.step(visual, segment, &estimate, &variances);
        self.drain();
    }

    /// Returns the range-gated depth cloud, in the depth sensor's own frame, when there is one.
    pub fn handle_depth_image(&mut self, img: ImageFrame, tf: &dyn TfLookup) -> Option<PointCloud> {
        let (cloud, tracked) = self.visual_odometry.handle_depth_image(img, tf);
        let segment = self.visual_odometry.segment();
        self.handle_tracked(tracked, segment);
        cloud
    }

    /// A sample from a listed IMU frame, placed relative to the output frame by tf.
    pub fn handle_imu(&mut self, sample: &ImuSample, tf: &dyn TfLookup) {
        let Some(imu) = self.imus.iter().position(|frame| *frame == sample.frame_id) else {
            warn_throttled!(
                key = (&sample.frame_id,);
                imu_frame = %sample.frame_id,
                "imu dropped: its frame is not in `imus`",
            );
            return;
        };
        if !self.odometry.imu_mounted(imu) {
            let Some(mount) = self.mount(&sample.frame_id, tf) else {
                return;
            };
            self.odometry.set_imu_mount(imu, mount.0, mount.1);
        }
        let offset = self.imu_time_offsets.get(imu).copied().unwrap_or_default();
        self.odometry.push_imu(
            imu,
            header_seconds(sample.timestamp_ns) + offset,
            sample.angular_velocity,
            sample.linear_acceleration / self.standard_gravity,
        );
        self.drain();
    }

    /// A scan from a listed lidar frame, placed relative to the output frame by tf: `push_cloud` then `fuse`.
    pub fn handle_cloud(&mut self, scan: &LidarScan, tf: &dyn TfLookup) {
        self.push_cloud(scan, tf);
        self.fuse();
    }

    /// Takes a scan in without running the filter: with deskew on, it is deskewed now (by the poses the filter
    /// already has), so `take_deskewed` can hand it out before `fuse` spends its time matching it.
    pub fn push_cloud(&mut self, scan: &LidarScan, tf: &dyn TfLookup) {
        let Some(lidar) = self.lidars.iter().position(|frame| *frame == scan.frame_id) else {
            warn_throttled!(
                key = (&scan.frame_id,);
                lidar_frame = %scan.frame_id,
                "scan dropped: its frame is not in `lidars`",
            );
            return;
        };
        if !self.odometry.lidar_mounted(lidar) {
            let Some(mount) = self.mount(&scan.frame_id, tf) else {
                return;
            };
            self.odometry.set_lidar_mount(lidar, mount.0, mount.1);
        }
        self.odometry.push_scan(lidar, scan);
    }

    /// Runs the filter as far as its inputs reach (what every handle_* does after taking its input in).
    pub fn fuse(&mut self) {
        self.drain();
    }

    /// An external odometry source's estimate, told apart by the transform it carries.
    pub fn handle_source(&mut self, msg: &OdometryEstimate, tf: &dyn TfLookup) {
        let Some(index) = self.sources.iter().position(|source| {
            source.config.parent_frame_id == msg.frame_id
                && source.config.child_frame_id == msg.child_frame_id
        }) else {
            warn_throttled!(
                key = (&msg.frame_id, &msg.child_frame_id);
                parent = %msg.frame_id,
                child = %msg.child_frame_id,
                "odometry dropped: no `odom_sources` entry carries this transform",
            );
            return;
        };
        let Some(child_from_output) = self.placed(&msg.child_frame_id, tf) else {
            warn_throttled!(
                key = (&msg.child_frame_id, &self.output_frame_id);
                child_frame = %msg.child_frame_id,
                output_frame = %self.output_frame_id,
                "odometry dropped: tf does not place its frame relative to the output frame",
            );
            return;
        };
        let carried = OdometryEstimate {
            child_frame_id: self.output_frame_id.clone(),
            pose: msg.pose * child_from_output,
            ..msg.clone()
        };
        let config = self.sources[index].config.clone();
        let stamp = header_seconds(msg.timestamp_ns);
        if config.twist_variances.iter().any(|v| *v != 0.0) {
            self.twist(index, stamp, msg, &child_from_output);
        }
        match config.kind {
            SourceKind::Twist => {}
            SourceKind::PoseDelta => self.step(index, 0, &carried, &config.pose_variances),
            SourceKind::Pose => self.pose(index, stamp, &carried),
        }
        self.drain();
    }

    /// The newest pose the filter has published, once (the older ones since the last take are dropped).
    pub fn maybe_publish(&mut self) -> Option<OdometryEstimate> {
        self.published.drain(..).next_back()
    }

    /// Every pose the filter has published since the last take, oldest first (one step can publish several).
    pub fn take_published(&mut self) -> Vec<OdometryEstimate> {
        self.published.drain(..).collect()
    }

    pub fn report(&self) {
        self.visual_odometry.report();
        tracing::info!(
            scans = self.odometry.scans_pushed(),
            late_points = self.odometry.late_points(),
            map_points = self.odometry.map_points(),
            pending_scans = self.odometry.pending().0,
            pending_measurements = self.odometry.pending().1,
            "odometry counters"
        );
        for (index, source) in self.sources.iter().enumerate() {
            for (kind, at) in [("velocity or pose", 2 * index), ("rate", 2 * index + 1)] {
                let Some([taken, refused]) = self.odometry.taken().get(at).copied() else {
                    continue;
                };
                if taken + refused > 0 {
                    tracing::info!(
                        source = %source.config.parent_frame_id,
                        kind,
                        taken,
                        refused,
                        scale = self.odometry.noise_scale(at),
                        "source counters"
                    );
                }
            }
        }
    }

    /// output_from_frame: a sensor's mount.
    fn mount(&self, frame: &str, tf: &dyn TfLookup) -> Option<(Matrix3<f64>, Vector3<f64>)> {
        let Some(output_from_frame) = self.placed(frame, tf).map(|t| t.inverse()) else {
            warn_throttled!(
                key = (&frame, &self.output_frame_id);
                frame = %frame,
                output_frame = %self.output_frame_id,
                "sensor dropped until tf places its frame relative to the output frame",
            );
            return None;
        };
        if frame == self.output_frame_id {
            return Some((Matrix3::identity(), Vector3::zeros()));
        }
        let (rotation, translation) = (
            output_from_frame.rotation,
            output_from_frame.translation.vector,
        );
        tracing::info!(
            frame = %frame,
            translation = ?translation.as_slice(),
            rotation_deg = ?rotation.scaled_axis().map(f64::to_degrees).as_slice(),
            "sensor mounted"
        );
        Some((rotation.to_rotation_matrix().into_inner(), translation))
    }

    /// frame_from_output, identity for the output frame itself.
    fn placed(&self, frame: &str, tf: &dyn TfLookup) -> Option<Isometry3<f64>> {
        if frame == self.output_frame_id {
            return Some(Isometry3::identity());
        }
        tf.latest(frame, &self.output_frame_id)
    }

    /// A source's twist, read in its child frame and carried to the output frame's origin.
    fn twist(
        &mut self,
        index: usize,
        stamp: f64,
        msg: &OdometryEstimate,
        child_from_output: &Isometry3<f64>,
    ) {
        let config = &self.sources[index].config;
        let (linear, angular) = (msg.twist.linear, msg.twist.angular);
        let to_output = child_from_output.rotation.inverse();
        if config.still_variance > 0.0
            && linear.norm() <= config.still_speed
            && angular.norm() <= config.still_angular_speed
        {
            let still = Vector3::repeat(config.still_variance);
            self.odometry
                .push_body_velocity(2 * index, stamp, Vector3::zeros(), still);
            self.odometry
                .push_rate(2 * index + 1, stamp, Vector3::zeros(), still);
            return;
        }
        let variances: [f64; 6] = std::array::from_fn(|i| {
            resolve_variance(config.twist_variances[i], msg.twist_covariance[(i, i)])
        });
        let velocity = to_output * (linear + angular.cross(&child_from_output.translation.vector));
        self.odometry.push_body_velocity(
            2 * index,
            stamp,
            velocity,
            Vector3::new(variances[0], variances[1], variances[2]),
        );
        self.odometry.push_rate(
            2 * index + 1,
            stamp,
            to_output * angular,
            Vector3::new(variances[3], variances[4], variances[5]),
        );
    }

    /// A drifting pose's step since the source's previous message (within one tracking
    /// segment), as the body's velocity and angular velocity at the step's middle.
    fn step(
        &mut self,
        index: usize,
        segment: u64,
        carried: &OdometryEstimate,
        pose_variances: &[f64; 6],
    ) {
        let (t, pose) = (carried.timestamp_ns, carried.pose);
        let previous = self.sources[index].previous.replace((segment, t, pose));
        let Some((_, t0, pose0)) = previous.filter(|(last_segment, ..)| *last_segment == segment)
        else {
            return;
        };
        let dt = (t - t0) as f64 / 1e9;
        if dt <= 0.0 {
            return;
        }
        let variances: [f64; 6] = std::array::from_fn(|i| {
            resolve_variance(pose_variances[i], carried.pose_covariance[(i, i)]) / (dt * dt)
        });
        let turn = (pose0.rotation.inverse() * pose.rotation).scaled_axis();
        let middle = pose0.rotation * UnitQuaternion::from_scaled_axis(turn / 2.0);
        let velocity = middle
            .inverse_transform_vector(&(pose.translation.vector - pose0.translation.vector))
            / dt;
        let stamp = (t0 + t) as f64 / 2e9;
        if variances[..3].iter().any(|v| *v > 0.0) {
            self.odometry.push_body_velocity(
                2 * index,
                stamp,
                velocity,
                Vector3::new(variances[0], variances[1], variances[2]),
            );
        }
        if variances[3..].iter().any(|v| *v > 0.0) {
            self.odometry.push_rate(
                2 * index + 1,
                stamp,
                turn / dt,
                Vector3::new(variances[3], variances[4], variances[5]),
            );
        }
    }

    /// A non-drifting pose: its first message aligns the source's world to the filter's (at
    /// the filter's pose then, its origin if it has not started); every message, that one
    /// too, is a measurement of the body's pose.
    fn pose(&mut self, index: usize, stamp: f64, carried: &OdometryEstimate) {
        let source = &mut self.sources[index];
        let world_from_source = *source.world_from_source.get_or_insert_with(|| {
            let x = self.odometry.state();
            let body = Isometry3::from_parts(
                Translation3::from(x.position),
                UnitQuaternion::from_matrix(&x.rotation),
            );
            body * carried.pose.inverse()
        });
        let measured = world_from_source * carried.pose;
        let variances: [f64; 6] = std::array::from_fn(|i| {
            resolve_variance(
                source.config.pose_variances[i],
                carried.pose_covariance[(i, i)],
            )
        });
        self.odometry.push_pose(
            2 * index,
            stamp,
            measured.translation.vector,
            measured.rotation.to_rotation_matrix().into_inner(),
            variances,
        );
    }

    /// Runs the filter as far as its inputs reach, keeping every pose it publishes.
    fn drain(&mut self) {
        let before = self.odometry.history().newest();
        let mut fused = 0u32;
        while let Some(published) = self.odometry.step() {
            let Some(pose) = published else { continue };
            fused += 1;
            self.produced += 1;
            if !self.produced.is_multiple_of(u64::from(self.publish_every)) {
                continue;
            }
            self.keep(pose);
        }
        self.warn_burst(before, fused);
    }

    /// One input normally moves the filter on by one sweep period; several sweeps over two periods or more at once
    /// mean they were held back (a lidar waited for, or the caller behind) while the pose stood still, and it now jumps.
    fn warn_burst(&self, before: Option<f64>, fused: u32) {
        if fused < 2 || self.lidars.is_empty() {
            return;
        }
        let (Some(before), Some(after), Some(sweep_s)) =
            (before, self.odometry.history().newest(), self.odometry.sync.sweep_period())
        else {
            return;
        };
        // two lidars' sweeps merged into one step move it on by one period: a burst skipped at least one
        if ((after - before) / sweep_s).round() < 2.0 {
            return;
        }
        warn_throttled!(
            sweeps = fused,
            gap_s = after - before,
            sweep_s,
            "the filter fused several sweeps at once: its pose stood still for gap_s, then jumped \
             (a lidar was waited for, or the caller fell behind)",
        );
    }

    /// The body's estimate at `timestamp_ns` (see `StateHistory::location_at`), at any rate a caller wants; None
    /// before the filter has a state, before the kept history, or past max_position_m.
    pub fn location_at(&self, timestamp_ns: i64) -> Option<OdometryEstimate> {
        self.locator().location_at(timestamp_ns)
    }

    /// What `location_at` reads, apart from the filter: hand a clone to a thread that must never wait on it.
    pub fn locator(&self) -> Locator {
        Locator {
            history: self.odometry.history().clone(),
            odom_frame_id: self.odom_frame_id.clone(),
            output_frame_id: self.output_frame_id.clone(),
            max_position_m: self.max_position_m,
        }
    }

    /// The newest kept state's instant (s): a locator taken at another one is out of date.
    pub fn newest_state(&self) -> Option<f64> {
        self.odometry.history().newest()
    }

    /// Whether `pose` may go out: not when the filter has run past max_position_m (likely diverged) or is NaN.
    fn publishable(&self, pose: &LioPose) -> bool {
        let distance = pose.position.norm();
        if self.max_position_m > 0.0 && (distance.is_nan() || distance > self.max_position_m) {
            warn_throttled!(
                distance_m = distance,
                max_position_m = self.max_position_m,
                "pose not published: the filter has run past max_position_m and likely \
                 diverged. Check max_position_m and the sensors' variances.",
            );
            return false;
        }
        true
    }

    /// Keeps `pose` for publishing unless the filter has run past max_position_m.
    fn keep(&mut self, pose: LioPose) {
        if !self.publishable(&pose) {
            return;
        }
        self.published.push_back(estimate(&pose, &self.odom_frame_id, &self.output_frame_id));
        let seconds = |estimate: &OdometryEstimate| estimate.timestamp_ns as f64 * 1e-9;
        let newest = self.published.back().map_or(0.0, seconds);
        self.published_wait.trim(&mut self.published, seconds, newest, "published poses", || "take_published".into());
    }

    /// Each scan deskewed since the last call (with `deskew.enabled`), oldest first.
    pub fn take_deskewed(&mut self) -> Vec<DeskewedCloud> {
        let scans: Vec<DeskewedScan> = self.odometry.take_deskewed().collect();
        scans
            .into_iter()
            .map(|scan| {
                let lidar_frame_id = self.lidars.get(scan.lidar).cloned().unwrap_or_default();
                DeskewedCloud {
                    cloud: PointCloud {
                        timestamp_ns: (scan.stamp * 1e9).round() as i64,
                        frame_id: self.deskew_frame_id.clone().unwrap_or_else(|| lidar_frame_id.clone()),
                        points: scan.points.iter().map(|p| p.position).collect(),
                    },
                    intensities: scan.points.iter().map(|p| p.reflectivity).collect(),
                    lidar: scan.lidar,
                    lidar_frame_id,
                    labels: scan.labels,
                }
            })
            .collect()
    }

    /// Cuts (Filter) or labels (Label) the robot's body in every deskewed scan, posed at the scan's end by the joint states.
    pub fn set_body_mask(&mut self, mask: usd_point_mask::BodyMask, mode: usd_point_mask::Mode) {
        self.odometry.set_body_mask(mask, mode);
    }

    /// One joint state (stamp in ns) for the body mask; false when it holds nothing usable.
    pub fn push_joint_state(&mut self, timestamp_ns: i64, positions: Vec<(String, f64)>) -> bool {
        self.odometry.push_joint_state(timestamp_ns as f64 * 1e-9, positions)
    }

    pub fn body_mask_stats(&self) -> crate::odometry_fusion::lio_odometry::BodyMaskStats {
        self.odometry.body_mask_stats
    }
}

/// The filter's recent states and its frames: `location_at` without the filter.
#[derive(Clone, Debug, Default)]
pub struct Locator {
    history: crate::odometry_fusion::lio_odometry::StateHistory,
    odom_frame_id: String,
    output_frame_id: String,
    max_position_m: f64,
}

impl Locator {
    /// The body's estimate at `timestamp_ns`; None before any state, before the kept history, or past max_position_m.
    pub fn location_at(&self, timestamp_ns: i64) -> Option<OdometryEstimate> {
        let pose = self.history.location_at(timestamp_ns as f64 * 1e-9)?;
        let distance = pose.position.norm();
        if self.max_position_m > 0.0 && (distance.is_nan() || distance > self.max_position_m) {
            return None;
        }
        Some(estimate(&pose, &self.odom_frame_id, &self.output_frame_id))
    }
}

fn estimate(pose: &LioPose, odom_frame_id: &str, output_frame_id: &str) -> OdometryEstimate {
    let [x, y, z, w] = pose.quaternion;
    let rotation = UnitQuaternion::from_quaternion(Quaternion::new(w, x, y, z));
    OdometryEstimate {
        timestamp_ns: (pose.stamp * 1e9).round() as i64,
        frame_id: odom_frame_id.to_string(),
        child_frame_id: output_frame_id.to_string(),
        pose: Isometry3::from_parts(Translation3::from(pose.position), rotation),
        twist: Twist {
            linear: rotation.inverse_transform_vector(&pose.velocity),
            angular: pose.angular_velocity,
        },
        ..Default::default()
    }
}

/// <0 takes the message's, 0 drops; a non-finite or non-positive result drops too.
fn resolve_variance(configured: f64, from_message: f64) -> f64 {
    let variance = if configured < 0.0 {
        from_message
    } else {
        configured
    };
    if variance.is_finite() && variance > 0.0 {
        variance
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn no_tf(_: &str, _: &str) -> Option<Isometry3<f64>> {
        None
    }

    #[test]
    fn a_cameras_translation_moves_the_filter() {
        let mut slam = DimSlamCore::new(DimSlamCoreConfig {
            visual_odom_pose_variances: [1e-4, 1e-4, 1e-4, 0.0, 0.0, 0.0],
            ..Default::default()
        })
        .expect("a usable config");
        // The tracker walks 0.5 m/s along x for two seconds at 30 Hz.
        for frame in 0..=60i64 {
            let t = frame as f64 / 30.0;
            slam.handle_tracked(
                Some(OdometryEstimate {
                    timestamp_ns: 1_000_000_000 + (t * 1e9) as i64,
                    pose: Isometry3::translation(0.5 * t, 0.0, 0.0),
                    ..Default::default()
                }),
                0,
            );
        }
        let estimate = slam.maybe_publish().expect("the camera moved the filter");
        assert!(
            (estimate.pose.translation.x - 1.0).abs() < 0.05,
            "{}",
            estimate.pose.translation.x
        );
        assert!(
            (estimate.twist.linear.x - 0.5).abs() < 0.05,
            "{}",
            estimate.twist.linear.x
        );
    }

    #[test]
    fn wheels_mounted_behind_the_body_move_it_with_no_imu() {
        // The wheel odometry reports base_link; the body is an IMU 0.2 m ahead of it.
        let tf = |parent: &str, child: &str| {
            (parent == "base_link" && child == "imu").then(|| Isometry3::translation(0.2, 0.0, 0.0))
        };
        let mut slam = DimSlamCore::new(DimSlamCoreConfig {
            output_frame_id: "imu".into(),
            odom_sources: vec![SourceConfig {
                parent_frame_id: "wheel_odom".into(),
                child_frame_id: "base_link".into(),
                kind: SourceKind::Twist,
                twist_variances: [1e-4; 6],
                ..Default::default()
            }],
            ..Default::default()
        })
        .expect("a usable config");
        // Turning in place at 1 rad/s: the body, ahead of the wheels' center, moves sideways.
        for step in 0..=50i64 {
            slam.handle_source(
                &OdometryEstimate {
                    timestamp_ns: 1_000_000_000 + step * 20_000_000,
                    frame_id: "wheel_odom".into(),
                    child_frame_id: "base_link".into(),
                    twist: Twist {
                        linear: Vector3::zeros(),
                        angular: Vector3::new(0.0, 0.0, 1.0),
                    },
                    ..Default::default()
                },
                &tf,
            );
        }
        // every pose since the last take comes out, oldest first, not just the newest
        let poses = slam.take_published();
        assert!(poses.len() > 1, "{} poses", poses.len());
        assert!(poses.windows(2).all(|pair| pair[0].timestamp_ns < pair[1].timestamp_ns));
        assert!(slam.maybe_publish().is_none());
        let estimate = poses.last().cloned().expect("the wheels moved the filter");
        assert!(
            (estimate.twist.angular.z - 1.0).abs() < 0.05,
            "{}",
            estimate.twist.angular.z
        );
        assert!(
            (estimate.twist.linear - Vector3::new(0.0, 0.2, 0.0)).norm() < 0.03,
            "{}",
            estimate.twist.linear
        );
        assert!(slam.mount("nowhere", &no_tf).is_none());
    }
}
