// Copyright 2026 Dimensional Inc.
// SPDX-License-Identifier: Apache-2.0
//
// The odometry filter: Point-LIO's estimator, run the way Point-LIO runs it so the two can be
// compared frame by frame, bit for bit, and grown around it to take any set of sensors.
//
// With a lidar, scans drive it as they drive Point-LIO: each scan (merged with any other
// lidar's scan that overlaps it) is thinned and cut into groups of points taken at the same
// instant; before each group the filter takes every measurement in between in time order (each
// IMU's samples, cameras, wheels, poses: every IMU alike, as Point-LIO takes its one), then
// predicts to the group and updates with its points; the scan's points then grow the map and the
// pose at the scan's end is published. Without a lidar the IMUs move it, and without either, the
// other measurements do. A sensor silent for the wait bound is gone: nothing waits for it, and the
// filter goes on with what is left; with nothing left it stops.

use std::collections::VecDeque;

use nalgebra::{Matrix3, UnitQuaternion, Vector3};
use usd_point_mask::{BodyMask, Mode as BodyMaskMode};

use super::lio_filter::{
    initial_covariance, process_noise, BiasAt, ImuMeasurement, ImuMount, Innovation,
    LidarMeasurement, LioFilter, LioState, PointGroup, StateMatrix, CHI_SQUARED_MEDIAN,
};
use super::{DeskewConfig, DeskewFrame, InitialStds, LidarConfig, MapConfig};
use super::point_map::{to_world, PointMap};
use super::scan_points::{decimated, surface_points, voxel_centroids, SurfacePoint};
use super::scan_sync::{latest_ms, ros_seconds, Level, LevelConfig, Leveller, ScanSync, SyncedScan};
use crate::log::WaitBound;
use crate::types::LidarScan;

/// The filter's own settings; each lidar's and IMU's come with them. Point-LIO's defaults.
#[derive(Clone, Debug)]
pub struct LioConfig {
    pub map: MapConfig,
    /// The covariance the filter starts from.
    pub initial: InitialStds,
    /// How the IMUs level the filter.
    pub level: LevelConfig,
    /// Random-walk variances of velocity, angular velocity, specific force and the biases.
    pub process: [f64; 5],
    /// See `LioFilter::outlier_gate`.
    pub outlier_gate: f64,
    /// Zero-twist [vx vy vz wx wy wz] fused after each source's measurement: >0 pins that
    /// axis to zero with this variance (dimSLAM main's `per_dimension_error_variance`).
    pub zero_twist: [f64; 6],
    pub deskew: DeskewConfig,
    /// s of the filter's past states kept for `location_at` to interpolate between.
    pub history_s: f64,
    /// Scans, IMU samples and measurements waiting, see `WaitBound`.
    pub wait: WaitBound,
}

impl Default for LioConfig {
    fn default() -> Self {
        Self {
            map: MapConfig::default(),
            initial: InitialStds::default(),
            level: LevelConfig::default(),
            process: [20.0, 1000.0, 500.0, 0.0001, 0.0001],
            outlier_gate: -1.0,
            zero_twist: [0.0; 6],
            deskew: DeskewConfig::default(),
            // a second: a sweep's worth of lag many times over
            history_s: 1.0,
            wait: WaitBound::default(),
        }
    }
}

/// Point-LIO's IMU: its measurement noise and clip levels.
pub fn point_lio_imu() -> ImuMeasurement {
    ImuMeasurement {
        gyro_variance: 0.01,
        accel_variance: 0.01,
        clip: Some((35.0, 3.0)),
        clip_fraction: 0.99,
        accel_scale: LevelConfig::default().gravity / 1.0,
    }
}

/// One IMU as the filter takes it: how its readings are weighed, its bias random walks (gyro,
/// accel) and, when given as densities, the samples its rate is measured over first.
#[derive(Clone, Copy, Debug)]
pub struct ImuSetup {
    pub measurement: ImuMeasurement,
    pub walks: [f64; 2],
    /// [gyro, accel] noise densities and [gyro, accel] bias random walks; 0 keeps the value
    /// above. Converted at the IMU's measured rate.
    pub densities: [f64; 4],
    pub rate_samples: u32,
}

impl ImuSetup {
    pub fn new(measurement: ImuMeasurement, walks: [f64; 2]) -> Self {
        Self {
            measurement,
            walks,
            densities: [0.0; 4],
            rate_samples: 100,
        }
    }

    fn has_densities(&self) -> bool {
        self.densities.iter().any(|d| *d > 0.0)
    }
}

/// A scan waiting for the filter to pass its end: its points in its lidar's frame.
struct PendingDeskew {
    lidar: usize,
    begin: f64,
    end: f64,
    points: Vec<SurfacePoint>,
}

/// One input scan's points, each moved by the filter's pose at its own instant to where it
/// lies at the scan's end, in the configured frame.
#[derive(Clone, Debug)]
pub struct DeskewedScan {
    /// Index of the lidar it came from, in the configured order.
    pub lidar: usize,
    /// s: the scan's end.
    pub stamp: f64,
    pub points: Vec<SurfacePoint>,
    /// With a labeling body mask: each point's body label (0 = off the body), else empty.
    pub labels: Vec<u32>,
}

/// The filter's recent states, oldest first, for reading its pose at any instant cheaply.
#[derive(Clone, Debug, Default)]
pub struct StateHistory {
    states: VecDeque<LioPose>,
    /// s: how far past the newest state a pose is carried; further, the filter has stopped and there is none.
    pub carry_s: f64,
}

impl StateHistory {
    /// The body's pose at `t` (s), a linear reading of the filter's recent states (cheap enough for any rate):
    /// between two kept states, interpolated; past the newest, carried on by its velocity and angular velocity.
    /// None before the filter has a state, before the kept history, or over `carry_s` past the newest.
    pub fn location_at(&self, t: f64) -> Option<LioPose> {
        if !t.is_finite() {
            return None;
        }
        let newest = self.states.back()?;
        if t <= newest.stamp {
            return self.interpolated(t);
        }
        let dt = t - newest.stamp;
        if dt > self.carry_s {
            return None;
        }
        let rotation = UnitQuaternion::from_quaternion(nalgebra::Quaternion::new(
            newest.quaternion[3],
            newest.quaternion[0],
            newest.quaternion[1],
            newest.quaternion[2],
        ));
        // angular velocity is in the body frame, velocity in the world's
        let turned = rotation * UnitQuaternion::from_scaled_axis(newest.angular_velocity * dt);
        Some(LioPose {
            stamp: t,
            position: newest.position + newest.velocity * dt,
            quaternion: [turned.i, turned.j, turned.k, turned.w],
            ..*newest
        })
    }

    /// The pose at `t` between the two kept states around it (position and velocities linear, rotation slerped).
    fn interpolated(&self, t: f64) -> Option<LioPose> {
        let after = self.states.partition_point(|pose| pose.stamp < t);
        let next = self.states.get(after)?;
        let Some(previous) = after.checked_sub(1).and_then(|i| self.states.get(i)) else {
            return (next.stamp == t).then_some(*next);
        };
        let span = next.stamp - previous.stamp;
        let along = if span > 0.0 { (t - previous.stamp) / span } else { 1.0 };
        let rotation = |q: &[f64; 4]| UnitQuaternion::from_quaternion(nalgebra::Quaternion::new(q[3], q[0], q[1], q[2]));
        let between = rotation(&previous.quaternion).slerp(&rotation(&next.quaternion), along);
        Some(LioPose {
            stamp: t,
            position: previous.position.lerp(&next.position, along),
            quaternion: [between.i, between.j, between.k, between.w],
            velocity: previous.velocity.lerp(&next.velocity, along),
            angular_velocity: previous.angular_velocity.lerp(&next.angular_velocity, along),
        })
    }

    /// Adds `pose`, dropping what is older than `keep_s` before it.
    pub fn record(&mut self, pose: LioPose, keep_s: f64) {
        let now = pose.stamp;
        self.states.push_back(pose);
        while self.states.pop_front_if(|kept| kept.stamp < now - keep_s).is_some() {}
    }

    /// The newest state's instant (s), None before any.
    pub fn newest(&self) -> Option<f64> {
        self.states.back().map(|pose| pose.stamp)
    }
}

/// The pose published for one scan.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LioPose {
    /// s, the scan's end.
    pub stamp: f64,
    pub position: Vector3<f64>,
    /// [x, y, z, w].
    pub quaternion: [f64; 4],
    pub velocity: Vector3<f64>,
    pub angular_velocity: Vector3<f64>,
}

/// One IMU: how it is read, where it sits (once tf has said) and where its bias lives.
struct Imu {
    measurement: ImuMeasurement,
    setup: ImuSetup,
    /// Samples seen and the first one's stamp, while its densities wait for its rate.
    rate_seen: u32,
    rate_first: f64,
    /// Its noise is final: given as variances, or converted from densities at its rate.
    calibrated: bool,
    mount: Option<(Matrix3<f64>, Vector3<f64>)>,
    bias: BiasAt,
    /// Its previous sample's stamp and gyro reading: their difference is the angular
    /// acceleration its lever arm turns into linear acceleration.
    previous: Option<(f64, Vector3<f64>)>,
}

/// When each sensor was last heard from: what tells a sensor that is gone from one merely behind.
#[derive(Clone, Debug)]
struct Heard {
    /// Per sensor (the IMUs, then the lidars), its newest stamp (s), NaN before its first.
    newest: Vec<f64>,
    /// s: the first and newest stamp any sensor or measurement delivered.
    first: f64,
    latest: f64,
}

impl Heard {
    fn new(sensors: usize) -> Self {
        Self { newest: vec![f64::NAN; sensors], first: f64::NAN, latest: f64::NAN }
    }

    fn from(&mut self, sensor: Option<usize>, stamp: f64) {
        if let Some(newest) = sensor.and_then(|s| self.newest.get_mut(s)) {
            *newest = newest.max(stamp);
        }
        self.first = self.first.min(stamp);
        self.latest = self.latest.max(stamp);
    }

    /// How far `sensor` has reached (s) while it is alive: heard within `max_s` of the latest
    /// stamp. One never heard from is waited for (has reached nothing) until `max_s` past the first.
    fn reach(&self, sensor: usize, max_s: f64) -> Option<f64> {
        let newest = *self.newest.get(sensor)?;
        let alive = if newest.is_nan() { self.first } else { newest } >= self.latest - max_s;
        alive.then_some(if newest.is_nan() { f64::NEG_INFINITY } else { newest })
    }
}

pub struct LioOdometry {
    config: LioConfig,
    pub sync: ScanSync,
    pub map: PointMap,
    pub filter: LioFilter,
    noise: StateMatrix,
    imus: Vec<Imu>,
    /// Per lidar, its mount (lidar to body) once tf has said.
    lidars: Vec<Option<(Matrix3<f64>, Vector3<f64>)>>,
    /// Per lidar, how its points are thinned and matched.
    lidar_configs: Vec<LidarConfig>,
    map_seed: Vec<SurfacePoint>,
    map_ready: bool,
    leveller: Leveller,
    heard: Heard,
    started: bool,
    /// When the state, and the covariance, were last moved forward.
    state_at: f64,
    covariance_at: f64,
    /// The filter's state at each instant it was moved to by a scan, oldest first, `history_s` long.
    history: StateHistory,
    /// Per point slot, across scans.
    pub world: Vec<SurfacePoint>,
    pub neighbors: Vec<Vec<SurfacePoint>>,
    pub used: Vec<bool>,
    /// The last scan's thinned points, each lidar's in its own frame at their own times.
    pub thinned: Vec<SurfacePoint>,
    thinned_lidar: Vec<usize>,
    scans_pushed: u64,
    late_points: u64,
    /// Motion measured by other sensors, oldest first.
    measured: VecDeque<Measured>,
    /// The state's angular velocity and body-frame velocity at the instants measurements were
    /// last checked for (s, rad/s, m/s), reaching back to the newest one taken: what a late
    /// measurement is measured against.
    motion_history: VecDeque<(f64, Vector3<f64>, Vector3<f64>)>,
    measured_pushed: bool,
    /// Per measuring source, every innovation over the chi-squared median its given variances
    /// predict, sorted: their median is how much noisier the source is than it was said to be.
    residuals: Vec<RunningMedian>,
    /// Per measuring source, measurements taken and refused by the gate.
    taken: Vec<[u64; 2]>,
    /// With deskew on: the filter's pose after each group of points it fused (s, world from
    /// body), reaching back to the oldest scan still waiting to be deskewed.
    trajectory: VecDeque<(f64, UnitQuaternion<f64>, Vector3<f64>)>,
    deskew_pending: VecDeque<PendingDeskew>,
    deskewed: VecDeque<DeskewedScan>,
    /// s: the longest span of a scan queued for deskewing.
    longest_scan: f64,
    /// With one set: each deskewed scan loses the robot's body, posed at the scan's end in the body frame.
    body_mask: Option<BodyMask>,
    /// Filter drops the body's points from deskewed scans; Label keeps them, labeled.
    body_mask_mode: BodyMaskMode,
    pub body_mask_stats: BodyMaskStats,
}

/// What the body mask did to deskewed scans so far.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BodyMaskStats {
    pub scans: u64,
    /// Scans dropped because the body could not be posed (no joint state yet).
    pub unposed: u64,
    pub points_in: u64,
    /// Points on the body: cut (filter) or labeled (label).
    pub points_on_body: u64,
    /// Body points cut from the scans the filter matches (in either mode), and scans it skipped for an unposable body.
    pub filter_points_cut: u64,
    pub filter_scans_unposed: u64,
}

/// What a sensor other than the first IMU measured.
#[derive(Clone, Copy, Debug)]
enum Motion {
    /// The body's angular velocity (rad/s, body frame) and its per-axis variances.
    Rate(Vector3<f64>, Vector3<f64>),
    /// The body's velocity (m/s, body frame) and its per-axis variances.
    Velocity(Vector3<f64>, Vector3<f64>),
    /// The body's pose in the filter's world and [x y z roll pitch yaw] variances.
    Pose(Vector3<f64>, Matrix3<f64>, [f64; 6]),
    /// A further IMU's sample: rad/s and the accelerometer's unit.
    Imu(usize, Vector3<f64>, Vector3<f64>),
}

#[derive(Clone, Copy, Debug)]
struct Measured {
    stamp: f64,
    source: usize,
    motion: Motion,
}

impl LioOdometry {
    /// `imus` in order, the first driving the filter between scans (its random walks replace
    /// `config.process`'s); `lidars` in order.
    pub fn new(mut config: LioConfig, imus: Vec<ImuSetup>, lidars: Vec<LidarConfig>) -> Self {
        if let Some(first) = imus.first() {
            config.process[3] = first.walks[0];
            config.process[4] = first.walks[1];
        }
        let [v, w, a, bg, ba] = config.process;
        let map = PointMap::new(config.map.cube, config.map.capacity, config.map.point_lio_neighbor_order);
        let initial = initial_covariance(&config.initial);
        let mut filter = LioFilter {
            x: LioState::default(),
            p: initial,
            outlier_gate: config.outlier_gate,
            ..LioFilter::default()
        };
        let imus: Vec<Imu> = imus
            .into_iter()
            .enumerate()
            .map(|(i, setup)| {
                let [bg, ba] = setup.walks;
                let bias = if i == 0 {
                    BiasAt::Core
                } else {
                    let at = filter.extra.len();
                    let variances: Vec<f64> = (24..30).map(|c| initial[(c, c)]).collect();
                    filter.add_extra(&[0.0; 6], &variances, &[bg, bg, bg, ba, ba, ba]);
                    BiasAt::Extra(at)
                };
                Imu {
                    measurement: setup.measurement,
                    setup,
                    rate_seen: 0,
                    rate_first: 0.0,
                    calibrated: !setup.has_densities(),
                    mount: None,
                    bias,
                    previous: None,
                }
            })
            .collect();
        Self {
            sync: ScanSync::new(lidars.iter().map(|l| l.max_wait_periods), config.wait),
            leveller: Leveller::new(config.level),
            heard: Heard::new(imus.len() + lidars.len()),
            history: StateHistory { carry_s: config.wait.max_s, ..StateHistory::default() },
            config,
            map,
            filter,
            noise: process_noise(v, w, a, bg, ba),
            imus,
            lidars: vec![None; lidars.len()],
            lidar_configs: lidars,
            map_seed: Vec::new(),
            map_ready: false,
            started: false,
            state_at: 0.0,
            covariance_at: 0.0,
            world: Vec::new(),
            neighbors: Vec::new(),
            used: Vec::new(),
            thinned: Vec::new(),
            thinned_lidar: Vec::new(),
            scans_pushed: 0,
            late_points: 0,
            measured: VecDeque::new(),
            motion_history: VecDeque::new(),
            measured_pushed: false,
            residuals: Vec::new(),
            taken: Vec::new(),
            trajectory: VecDeque::new(),
            deskew_pending: VecDeque::new(),
            deskewed: VecDeque::new(),
            longest_scan: 0.0,
            body_mask: None,
            body_mask_mode: BodyMaskMode::Filter,
            body_mask_stats: BodyMaskStats::default(),
        }
    }

    pub fn imu_mounted(&self, imu: usize) -> bool {
        self.imus.get(imu).is_some_and(|i| i.mount.is_some())
    }

    /// Where IMU `imu` sits: body_from_imu rotation and its origin in the body frame.
    pub fn set_imu_mount(&mut self, imu: usize, rotation: Matrix3<f64>, lever: Vector3<f64>) {
        if let Some(imu) = self.imus.get_mut(imu) {
            imu.mount = Some((rotation, lever));
        }
    }

    pub fn lidar_mounted(&self, lidar: usize) -> bool {
        self.lidars.get(lidar).is_some_and(Option::is_some)
    }

    /// Where lidar `lidar` sits: body_from_lidar rotation and its origin in the body frame.
    pub fn set_lidar_mount(
        &mut self,
        lidar: usize,
        rotation: Matrix3<f64>,
        translation: Vector3<f64>,
    ) {
        if let Some(mount) = self.lidars.get_mut(lidar) {
            *mount = Some((rotation, translation));
        }
    }

    /// `stamp` in seconds, `gyro` rad/s, `accel` in the accelerometer's unit; dropped until
    /// the IMU's mount is set, and when older than its newest or not finite.
    pub fn push_imu(&mut self, imu: usize, stamp: f64, gyro: Vector3<f64>, accel: Vector3<f64>) {
        let stamp = ros_seconds(stamp);
        let Some(&Imu { mount: Some((rotation, _)), .. }) = self.imus.get(imu) else {
            return;
        };
        let finite = stamp.is_finite() && gyro.iter().chain(accel.iter()).all(|v| v.is_finite());
        if !finite || self.heard.newest.get(imu).is_some_and(|newest| stamp < *newest) {
            return;
        }
        self.heard.from(Some(imu), stamp);
        if !self.started {
            self.leveller.push(stamp, rotation * gyro, rotation * accel);
        }
        // an IMU waits for its rate before its densities can weigh it
        if self.calibrate(imu, stamp) {
            self.push_measured(stamp, usize::MAX, Motion::Imu(imu, gyro, accel));
        }
    }

    /// Counts an IMU's samples until its rate is measured, then turns its densities into the
    /// per-reading variances and per-s^2 random walks the filter weighs it by. True once its
    /// noise is final.
    fn calibrate(&mut self, index: usize, stamp: f64) -> bool {
        let Some(imu) = self.imus.get_mut(index) else {
            return false;
        };
        if imu.calibrated {
            return true;
        }
        imu.rate_seen += 1;
        if imu.rate_seen == 1 {
            imu.rate_first = stamp;
        }
        let span = stamp - imu.rate_first;
        if imu.rate_seen < imu.setup.rate_samples.max(2) || span.is_nan() || span <= 0.0 {
            return false;
        }
        let rate = f64::from(imu.rate_seen - 1) / span;
        let [gyro_density, accel_density, gyro_walk, accel_walk] = imu.setup.densities;
        let converted = |density: f64, given: f64| {
            if density > 0.0 {
                density * density * rate
            } else {
                given
            }
        };
        imu.measurement.gyro_variance = converted(gyro_density, imu.measurement.gyro_variance);
        imu.measurement.accel_variance = converted(accel_density, imu.measurement.accel_variance);
        let walks = [
            converted(gyro_walk, imu.setup.walks[0]),
            converted(accel_walk, imu.setup.walks[1]),
        ];
        imu.calibrated = true;
        let bias = imu.bias;
        match bias {
            BiasAt::Core => {
                let [v, w, a, _, _] = self.config.process;
                self.config.process[3] = walks[0];
                self.config.process[4] = walks[1];
                self.noise = process_noise(v, w, a, walks[0], walks[1]);
            }
            BiasAt::Extra(at) => {
                for i in 0..6 {
                    if let Some(q) = self.filter.q_extra.get_mut(at + i) {
                        *q = walks[usize::from(i >= 3)];
                    }
                }
            }
        }
        tracing::info!(
            imu = index,
            rate_hz = rate,
            gyro_variance = self.imus.get(index).map_or(0.0, |i| i.measurement.gyro_variance),
            accel_variance = self.imus.get(index).map_or(0.0, |i| i.measurement.accel_variance),
            gyro_bias_random_walk = walks[0],
            accel_bias_random_walk = walks[1],
            "imu noise converted from its densities at its measured rate"
        );
        true
    }

    /// An angular velocity source `source` measured at `stamp` (s), body frame, with its
    /// per-axis variances (the floor of its learned spread; zero leaves an axis unmeasured).
    pub fn push_rate(
        &mut self,
        source: usize,
        stamp: f64,
        rate: Vector3<f64>,
        variances: Vector3<f64>,
    ) {
        self.push_measured(stamp, source, Motion::Rate(rate, variances));
    }

    /// The body's velocity source `source` measured at `stamp` (s), m/s in the body frame
    /// (legged or wheeled odometry, a camera's step), with per-axis variances as for a rate.
    pub fn push_body_velocity(
        &mut self,
        source: usize,
        stamp: f64,
        velocity: Vector3<f64>,
        variances: Vector3<f64>,
    ) {
        self.push_measured(stamp, source, Motion::Velocity(velocity, variances));
    }

    /// The body's pose in the filter's world source `source` measured at `stamp` (s), with
    /// [x y z roll pitch yaw] variances as for a rate.
    pub fn push_pose(
        &mut self,
        source: usize,
        stamp: f64,
        position: Vector3<f64>,
        rotation: Matrix3<f64>,
        variances: [f64; 6],
    ) {
        self.push_measured(stamp, source, Motion::Pose(position, rotation, variances));
    }

    /// The filter's pose and velocity now, in its world.
    pub fn state(&self) -> &LioState {
        &self.filter.x
    }

    /// Sensors interleave out of order; each one's own order is kept. Not finite: dropped.
    fn push_measured(&mut self, stamp: f64, source: usize, motion: Motion) {
        let values = match &motion {
            Motion::Rate(a, b) | Motion::Velocity(a, b) | Motion::Imu(_, a, b) => [a.as_slice(), b.as_slice()].concat(),
            Motion::Pose(position, rotation, variances) => [position.as_slice(), rotation.as_slice(), variances].concat(),
        };
        if !stamp.is_finite() || !values.iter().all(|v| v.is_finite()) {
            return;
        }
        if source != usize::MAX {
            self.heard.from(None, stamp);
        }
        let at = self.measured.partition_point(|m| m.stamp <= stamp);
        self.measured.insert(
            at,
            Measured {
                stamp,
                source,
                motion,
            },
        );
        self.measured_pushed = true;
        let (newest, state_at) = (self.measured.back().map_or(stamp, |m| m.stamp), self.state_at);
        let waiting_for = || format!("the filter to pass them: it waits on the live IMUs and lidars, and is at {state_at:.1} s");
        self.sync.wait.trim(&mut self.measured, |m| m.stamp, newest, "measurements", waiting_for);
    }

    /// The state's angular velocity and body velocity at `stamp`, from the history (its oldest
    /// entry when `stamp` is older still).
    fn motion_at(&self, stamp: f64) -> Option<(Vector3<f64>, Vector3<f64>)> {
        let after = self.motion_history.iter().position(|(t, _, _)| *t >= stamp);
        match after {
            Some(0) => self.motion_history.front().map(|(_, w, v)| (*w, *v)),
            Some(i) => {
                let (t0, w0, v0) = self.motion_history[i - 1];
                let (t1, w1, v1) = self.motion_history[i];
                let along = if t1 > t0 {
                    (stamp - t0) / (t1 - t0)
                } else {
                    1.0
                };
                Some((w0 + (w1 - w0) * along, v0 + (v1 - v0) * along))
            }
            None => self.motion_history.back().map(|(_, w, v)| (*w, *v)),
        }
    }

    fn body_velocity(&self) -> Vector3<f64> {
        self.filter.x.rotation.transpose() * self.filter.x.velocity
    }

    /// How much noisier than its given variances `source` has proven: the median of its
    /// innovations against the spread those variances predict, over what that median is when
    /// they are right (a median, so outliers don't set it), and never below one.
    pub fn noise_scale(&self, source: usize) -> f64 {
        self.residuals
            .get(source)
            .and_then(RunningMedian::median)
            .map_or(1.0, |median| median.max(1.0))
    }

    /// Per measuring source: measurements taken, and refused by the gate.
    pub fn taken(&self) -> &[[u64; 2]] {
        &self.taken
    }

    fn learn(&mut self, source: usize, innovation: Option<Innovation>) {
        let Some(innovation) = innovation else { return };
        if self.taken.len() <= source {
            self.taken.resize(source + 1, [0, 0]);
        }
        self.taken[source][usize::from(!innovation.accepted)] += 1;
        if self.residuals.len() <= source {
            self.residuals
                .resize_with(source + 1, RunningMedian::default);
        }
        self.residuals[source]
            .insert(innovation.squared / CHI_SQUARED_MEDIAN[innovation.dof.min(6) - 1]);
    }

    /// Runs an update that observes the 30 states only, carrying it to any extra states.
    fn carrying<T>(&mut self, update: impl FnOnce(&mut LioFilter) -> T) -> T {
        if self.filter.extra.is_empty() {
            return update(&mut self.filter);
        }
        let (before, before_p) = (self.filter.x.clone(), self.filter.p);
        let out = update(&mut self.filter);
        self.filter.carry_extra(&before, &before_p);
        out
    }

    /// The body's pose at `t` (s): see `StateHistory::location_at`.
    pub fn location_at(&self, t: f64) -> Option<LioPose> {
        self.history.location_at(t)
    }

    /// The filter's recent states, which `location_at` reads; a clone answers the same without the filter.
    pub fn history(&self) -> &StateHistory {
        &self.history
    }

    /// Keeps the state at `now` for `location_at`, dropping what is older than `history_s` before it.
    fn record_history(&mut self, now: f64) {
        let pose = self.pose(now);
        self.history.record(pose, self.config.history_s);
    }

    /// Moves the state, and the covariance, forward to `stamp`; true when the covariance moved.
    fn predict_to(&mut self, stamp: f64) -> bool {
        self.filter
            .predict(stamp - self.state_at, &self.noise, true, false);
        self.state_at = stamp;
        let since = stamp - self.covariance_at;
        if since > 0.0 {
            self.covariance_at = stamp;
            self.filter.predict(since, &self.noise, false, true);
        }
        since > 0.0
    }

    /// Takes the measurements stamped before `until`, each at its own instant. One that arrives
    /// after the state has passed its stamp (a camera's frames trail the IMU) is taken at the
    /// state's instant, carried there by the state's own change since the stamp, so only the
    /// sensor's noise is left between the two.
    fn take_rates(&mut self, until: f64) {
        // Only a filter given measurements keeps the history; it is trimmed as they are taken.
        if self.measured_pushed {
            let body = self.body_velocity();
            self.motion_history
                .push_back((self.state_at, self.filter.x.angular_velocity, body));
            let oldest = self.state_at - self.sync.wait.max_s;
            while self.motion_history.len() > 1 && self.motion_history.pop_front_if(|(t, _, _)| *t < oldest).is_some() {}
        }
        while let Some(Measured { stamp: measured_at, source, motion }) = self.measured.pop_front_if(|m| m.stamp < until) {
            let late = measured_at < self.state_at;
            let late_from = late.then(|| self.motion_at(measured_at)).flatten();
            while self
                .motion_history
                .get(1)
                .is_some_and(|(t, _, _)| *t <= measured_at)
            {
                self.motion_history.pop_front();
            }
            let stamp = measured_at.max(self.state_at);
            self.predict_to(stamp);
            self.measure(stamp, measured_at, source, motion, late_from);
        }
    }

    fn measure(
        &mut self,
        stamp: f64,
        measured_at: f64,
        source: usize,
        motion: Motion,
        late_from: Option<(Vector3<f64>, Vector3<f64>)>,
    ) {
        let from_source = !matches!(motion, Motion::Imu(..));
        self.measure_motion(stamp, measured_at, source, motion, late_from);
        if from_source && !self.imus.is_empty() {
            self.hold_zero_twist();
        }
    }

    /// The configured zero-twist axes, fused as body velocity and angular velocity of zero.
    fn hold_zero_twist(&mut self) {
        let [vx, vy, vz, wx, wy, wz] = self.config.zero_twist;
        let (linear, angular) = (Vector3::new(vx, vy, vz), Vector3::new(wx, wy, wz));
        if linear.iter().any(|v| *v > 0.0) {
            self.filter
                .update_body_velocity(&Vector3::zeros(), &linear, 1.0);
        }
        if angular.iter().any(|v| *v > 0.0) {
            self.filter
                .update_angular_velocity(&Vector3::zeros(), &angular, 1.0);
        }
    }

    fn measure_motion(
        &mut self,
        stamp: f64,
        measured_at: f64,
        source: usize,
        motion: Motion,
        late_from: Option<(Vector3<f64>, Vector3<f64>)>,
    ) {
        match motion {
            Motion::Rate(mut rate, variances) => {
                if let Some((then, _)) = late_from {
                    rate += self.filter.x.angular_velocity - then;
                }
                let scale = self.noise_scale(source);
                let innovation = self
                    .filter
                    .update_angular_velocity(&rate, &variances, scale);
                self.learn(source, innovation);
            }
            Motion::Velocity(mut velocity, variances) => {
                if let Some((_, then)) = late_from {
                    velocity += self.body_velocity() - then;
                }
                let scale = self.noise_scale(source);
                let innovation = self
                    .filter
                    .update_body_velocity(&velocity, &variances, scale);
                self.learn(source, innovation);
            }
            Motion::Pose(mut position, rotation, variances) => {
                // Carried over the time the state has moved on since it was measured.
                position += self.filter.x.velocity * (stamp - measured_at);
                let scale = self.noise_scale(source);
                let innovation = self
                    .filter
                    .update_pose(&position, &rotation, &variances, scale);
                self.learn(source, innovation);
            }
            Motion::Imu(index, gyro, accel) => {
                let Some(imu) = self.imus.get_mut(index) else {
                    return;
                };
                let Some((rotation, lever)) = imu.mount else {
                    return;
                };
                let measurement = imu.measurement;
                let mount = angular_motion(
                    rotation,
                    lever,
                    imu.previous,
                    (measured_at, gyro),
                    measurement.gyro_variance,
                );
                imu.previous = Some((measured_at, gyro));
                let bias = imu.bias;
                let update = |filter: &mut LioFilter| filter.update_mounted_imu(&gyro, &accel, &measurement, &mount, bias);
                // biases in the 30 states are observed alone, then carried; extra ones jointly
                match bias {
                    BiasAt::Core => self.carrying(update),
                    BiasAt::Extra(_) => update(&mut self.filter),
                }
            }
        }
    }

    /// Scans handed in so far, and points that arrived after the filter had passed them.
    pub fn scans_pushed(&self) -> u64 {
        self.scans_pushed
    }

    pub fn late_points(&self) -> u64 {
        self.late_points
    }

    /// Scans, and measurements (IMU samples among them), waiting for the filter to take them.
    pub fn pending(&self) -> (usize, usize) {
        (self.sync.pending_scans(), self.measured.len())
    }

    /// Points the map holds; at rest it stops growing.
    pub fn map_points(&self) -> usize {
        self.map.point_count()
    }

    /// Dropped until the lidar's mount is set.
    pub fn push_scan(&mut self, lidar: usize, scan: &LidarScan) {
        if !self.lidar_mounted(lidar) {
            return;
        }
        self.scans_pushed += 1;
        let begin = ros_seconds(scan.timestamp_ns as u64 as f64 / 1e9);
        let Some(config) = self.lidar_configs.get(lidar) else {
            return;
        };
        let kept = decimated(scan, config.input_decimate);
        let scan = &*kept;
        let mut points = surface_points(scan, config.min_range, config.keep_every, config.duplicate_tolerance);
        self.heard.from(Some(self.imus.len() + lidar), begin + latest_ms(&points) as f64 / 1000.0);
        // the filter never matches the robot's own body (legs move with it, not the world)
        if let Some(mask) = &self.body_mask {
            let Some(Some((mount_rotation, mount_translation))) = self.lidars.get(lidar).copied() else {
                return;
            };
            let in_body: Vec<[f64; 3]> = points
                .iter()
                .map(|p| {
                    let lidar_point = Vector3::new(p.position[0] as f64, p.position[1] as f64, p.position[2] as f64);
                    let body = mount_rotation * lidar_point + mount_translation;
                    [body.x, body.y, body.z]
                })
                .collect();
            let Ok(on_body) = mask.on_body(begin, &in_body) else {
                self.body_mask_stats.filter_scans_unposed += 1;
                return;
            };
            let before = points.len();
            let mut flags = on_body.into_iter();
            points.retain(|_| !flags.next().unwrap_or(false));
            self.body_mask_stats.filter_points_cut += (before - points.len()) as u64;
        }
        if self.config.deskew.enabled && self.map_ready {
            let all = surface_points(scan, config.min_range, 1, config.duplicate_tolerance);
            let end = begin + all.iter().map(|p| p.time_ms).fold(0.0f32, f32::max) as f64 / 1000.0;
            self.longest_scan = self.longest_scan.max(end - begin);
            self.deskew_pending.push_back(PendingDeskew {
                lidar,
                begin,
                end,
                points: all,
            });
            self.sync.wait.trim(&mut self.deskew_pending, |scan| scan.begin, begin, "scans to deskew", || "the filter's first pose".into());
            self.deskew_ready();
        }
        self.sync.push_scan(lidar, scan.timestamp_ns as u64, points);
    }

    /// Runs the filter on as far as its inputs reach: `None` when they reach no further, else
    /// whether it published a pose.
    pub fn step(&mut self) -> Option<Option<LioPose>> {
        let max_s = self.config.wait.max_s;
        // as far as every live IMU has reached; with none, scans are ready as they land
        let imus_reach = (0..self.imus.len())
            .filter_map(|imu| self.heard.reach(imu, max_s))
            .reduce(f64::min);
        let levelling = imus_reach.is_some() && !self.leveller.levelled && !self.started;
        let imus = self.imus.len();
        for sensor in (0..self.heard.newest.len()).filter(|s| self.heard.reach(*s, max_s).is_none()) {
            let (kind, index) = if sensor < imus { ("imu", sensor) } else { ("lidar", sensor - imus) };
            crate::warn_throttled!(key = (sensor,); kind, index, max_wait_s = max_s, "sensor silent over max_wait_s: going on without it");
        }
        if let Some(scan) = self.sync.next_scan(imus_reach.unwrap_or(f64::INFINITY)) {
            if !levelling {
                return self.step_scan(scan);
            }
            // a scan before levelling only hands the IMUs' samples up to its end to their mean; the one that
            // levels seeds the map
            let Some(level) = self.leveller.level(scan.end) else {
                return Some(None);
            };
            self.level_body(level);
            return self.step_scan(scan);
        }
        let lidar_live = (0..self.lidars.len()).any(|lidar| self.heard.reach(self.imus.len() + lidar, max_s).is_some());
        if lidar_live {
            return None;
        }
        if let Some(reach) = imus_reach.filter(|_| levelling) {
            let level = self.leveller.level(reach)?;
            self.level_body(level);
        }
        // no live lidar: the IMUs move the filter, and without them the other measurements
        let now = imus_reach.or(self.measured.back().map(|m| m.stamp)).filter(|t| t.is_finite())?;
        if self.started && now <= self.state_at {
            return None;
        }
        self.catch_up(now);
        self.record_history(now);
        Some(Some(self.pose(ros_seconds(now))))
    }

    fn pose(&self, stamp: f64) -> LioPose {
        let x = &self.filter.x;
        LioPose {
            stamp,
            position: x.position,
            quaternion: quaternion(&x.rotation),
            velocity: x.velocity,
            angular_velocity: x.angular_velocity,
        }
    }

    /// The level the IMUs found, unless the filter has already started without it.
    fn level_body(&mut self, level: Level) {
        if !self.started {
            self.filter.x = LioState {
                rotation: level.rotation,
                gravity: level.gravity,
                specific_force: level.specific_force,
                ..LioState::default()
            };
        }
    }

    /// Runs a scan the live IMUs have reached.
    fn step_scan(&mut self, scan: SyncedScan) -> Option<Option<LioPose>> {
        if scan.parts.iter().all(|(_, points)| points.is_empty()) {
            return Some(None);
        }
        self.thin(scan.parts);
        let n = self.thinned.len();
        if !self.map_ready {
            let x = &self.filter.x;
            for (p, &lidar) in self.thinned.iter().zip(&self.thinned_lidar) {
                let Some(Some((mount_rotation, mount_translation))) = self.lidars.get(lidar).copied()
                else {
                    continue;
                };
                self.map_seed.push(to_world(
                    p,
                    &x.rotation,
                    &x.position,
                    &mount_rotation,
                    &mount_translation,
                ));
            }
            if self.map_seed.len() < self.config.map.seed_points {
                return Some(None);
            }
            self.map.insert(&self.map_seed);
            self.map_seed = Vec::new();
            self.map_ready = true;
            return Some(None);
        }
        let blank = SurfacePoint {
            position: [0.0; 3],
            reflectivity: 0.0,
            time_ms: 0.0,
        };
        self.world.resize(n, blank);
        self.neighbors.resize(n, Vec::new());
        if self.used.len() < n {
            self.used.resize(n, true);
        }
        let mut start = 0usize;
        // Points the filter had already passed: never matched, so never grown into the map either.
        let mut late = Vec::new();
        for run in self.runs() {
            let (Some(last), Some(&lidar)) = (
                self.thinned.get(start + run - 1),
                self.thinned_lidar.get(start),
            ) else {
                break;
            };
            let now = last.time_ms as f64 / 1000.0 + scan.begin;
            if self.started && now < self.state_at {
                // Another lidar's points the filter has already passed.
                self.late_points += run as u64;
                late.push(start..start + run);
                start += run;
                continue;
            }
            self.catch_up(now);
            let (Some(Some((mount_rotation, mount_translation))), Some(config)) =
                (self.lidars.get(lidar).copied(), self.lidar_configs.get(lidar))
            else {
                start += run;
                continue;
            };
            let m = LidarMeasurement {
                mount_rotation,
                mount_translation,
                point_variance: config.point_variance,
                plane_tolerance: config.plane_tolerance,
                range_per_distance_sq: config.range_per_distance_sq,
                neighbor_range: config.neighbor_range,
                plane_points: config.plane_points,
            };
            let mut group = PointGroup {
                body: &self.thinned[start..start + run],
                world: &mut self.world[start..start + run],
                neighbors: &mut self.neighbors[start..start + run],
                used: &mut self.used[start..start + run],
            };
            if n >= 1 {
                let map = &mut self.map;
                if self.filter.extra.is_empty() {
                    self.filter.update_points(&mut group, map, &m);
                } else {
                    let (before, before_p) = (self.filter.x.clone(), self.filter.p);
                    self.filter.update_points(&mut group, map, &m);
                    self.filter.carry_extra(&before, &before_p);
                }
            }
            start += run;
            self.record_trajectory(now);
            self.record_history(now);
        }
        let pose = self.pose(ros_seconds(scan.end));
        self.deskew_ready();
        if n > self.config.map.grow_min_points {
            if late.is_empty() {
                self.map.grow(
                    &self.world[..n],
                    &self.neighbors[..n],
                    self.config.map.spacing,
                );
            } else {
                // A skipped point's world position and neighbors are a previous scan's, left in the buffers.
                let mut fused = vec![true; n];
                for range in late {
                    fused[range].fill(false);
                }
                let (world, neighbors): (Vec<_>, Vec<_>) = (0..n)
                    .filter(|&i| fused[i])
                    .map(|i| (self.world[i], std::mem::take(&mut self.neighbors[i])))
                    .unzip();
                self.map.grow(&world, &neighbors, self.config.map.spacing);
            }
        }
        Some(Some(pose))
    }

    /// Each lidar's points thinned in its own frame, then all of them in time order (a tie
    /// keeps the lidars' order).
    fn thin(&mut self, parts: Vec<(usize, Vec<SurfacePoint>)>) {
        let mut merged: Vec<(SurfacePoint, usize)> = Vec::new();
        for (lidar, points) in parts {
            let cube = self.lidar_configs.get(lidar).map_or(0.0, |c| c.scan_cube);
            merged.extend(
                voxel_centroids(&points, cube)
                    .into_iter()
                    .map(|p| (p, lidar)),
            );
        }
        if merged.windows(2).any(|pair| pair[0].1 != pair[1].1) {
            merged.sort_by(|a, b| a.0.time_ms.total_cmp(&b.0.time_ms));
        }
        self.thinned = merged.iter().map(|(p, _)| *p).collect();
        self.thinned_lidar = merged.iter().map(|(_, l)| *l).collect();
    }

    /// Keeps the filter's pose at `now` for deskewing, dropping what no waiting scan needs.
    fn record_trajectory(&mut self, now: f64) {
        if !self.config.deskew.enabled {
            return;
        }
        let x = &self.filter.x;
        self.trajectory
            .push_back((now, UnitQuaternion::from_matrix(&x.rotation), x.position));
        // A scan still in flight, as long as the longest seen, may reach back before them all.
        let oldest = self
            .deskew_pending
            .iter()
            .map(|scan| scan.begin)
            .fold(now, f64::min)
            - self.longest_scan;
        while self.trajectory.get(1).is_some_and(|(t, _, _)| *t <= oldest) {
            self.trajectory.pop_front();
        }
    }

    /// The filter's pose at `t` (world from body), between the two recorded around it.
    fn pose_at(&self, t: f64) -> Option<(UnitQuaternion<f64>, Vector3<f64>)> {
        if let Some(&(newest, rotation, position)) = self.trajectory.back() {
            if t > newest {
                // the newest filtered state carried on by its own velocity (world) and angular velocity (body)
                let x = &self.filter.x;
                let dt = t - newest;
                return Some((rotation * UnitQuaternion::from_scaled_axis(x.angular_velocity * dt), position + x.velocity * dt));
            }
        }
        let after = self.trajectory.partition_point(|(at, _, _)| *at < t);
        let (t1, q1, p1) = self.trajectory.get(after).or(self.trajectory.back())?;
        let Some((t0, q0, p0)) = after.checked_sub(1).and_then(|i| self.trajectory.get(i)) else {
            return Some((*q1, *p1));
        };
        if t1 <= t0 || t >= *t1 {
            return Some((*q1, *p1));
        }
        let along = (t - t0) / (t1 - t0);
        Some((q0.slerp(q1, along), p0 + (p1 - p0) * along))
    }

    /// Deskews each waiting scan now; one too old for the trajectory (taken before the filter started) is dropped.
    fn deskew_ready(&mut self) {
        // every scan is deskewed as it lands: past the filter's newest state, its poses are carried on by it
        let Some(&(first, _, _)) = self.trajectory.front() else {
            return;
        };
        while let Some(scan) = self.deskew_pending.pop_front() {
            if scan.end < first {
                continue;
            }
            let masking = self.body_mask.is_some();
            match self.deskew(scan) {
                Some((deskewed, points_in, on_body)) => {
                    if masking {
                        self.body_mask_stats.scans += 1;
                        self.body_mask_stats.points_in += points_in as u64;
                        self.body_mask_stats.points_on_body += on_body as u64;
                    }
                    self.deskewed.push_back(deskewed);
                }
                None if masking => self.body_mask_stats.unposed += 1,
                None => {}
            }
        }
    }

    /// The scan moved to its end and, with a body mask, without the body (or with it labeled); None when it can't be
    /// (no pose, or a mask that can't be posed yet). Also how many points it had and how many were on the body.
    fn deskew(&self, scan: PendingDeskew) -> Option<(DeskewedScan, usize, usize)> {
        let (mount_rotation, mount_translation) = (*self.lidars.get(scan.lidar)?)?;
        let (end_rotation, end_position) = self.pose_at(scan.end)?;
        let to_end = end_rotation.inverse();
        let frame = self.config.deskew.frame;
        let mut kept = Vec::with_capacity(scan.points.len());
        // each point in the body frame at the scan's end, and in the world
        let mut body = Vec::with_capacity(scan.points.len());
        for p in &scan.points {
            let Some((rotation, position)) = self.pose_at(scan.begin + p.time_ms as f64 / 1000.0)
            else {
                continue;
            };
            let lidar = Vector3::new(
                p.position[0] as f64,
                p.position[1] as f64,
                p.position[2] as f64,
            );
            let world = rotation * (mount_rotation * lidar + mount_translation) + position;
            let at_end = to_end * (world - end_position);
            body.push([at_end.x, at_end.y, at_end.z]);
            kept.push((*p, world, at_end));
        }
        // the body is cut (or labeled) after deskewing, posed at the scan's end
        let labels = match &self.body_mask {
            Some(mask) => mask.labels(scan.end, &body).ok()?,
            None => vec![0; kept.len()],
        };
        let points_in = kept.len();
        let on_body = labels.iter().filter(|label| **label != 0).count();
        let labeling = self.body_mask.is_some() && self.body_mask_mode == BodyMaskMode::Label;
        let to_lidar = mount_rotation.transpose();
        let mut points = Vec::with_capacity(points_in);
        let mut point_labels = Vec::new();
        for ((p, world, at_end), label) in kept.into_iter().zip(labels) {
            if label != 0 && !labeling {
                continue;
            }
            let out = match frame {
                DeskewFrame::Odom => world,
                DeskewFrame::Output => at_end,
                DeskewFrame::Lidar => to_lidar * (at_end - mount_translation),
            };
            points.push(SurfacePoint {
                position: [out.x as f32, out.y as f32, out.z as f32],
                ..p
            });
            if labeling {
                point_labels.push(label);
            }
        }
        let voxel = self.config.deskew.voxel;
        if voxel > 0.0 {
            (points, point_labels) = voxel_by_label(&points, &point_labels, voxel);
        }
        Some((
            DeskewedScan {
                lidar: scan.lidar,
                stamp: scan.end,
                points,
                labels: point_labels,
            },
            points_in,
            on_body,
        ))
    }

    /// Deskewed scans lose (Filter) or label (Label) the body from here on (clouds in the body frame, the USD root link unless the mask says).
    pub fn set_body_mask(&mut self, mask: BodyMask, mode: BodyMaskMode) {
        self.body_mask = Some(mask);
        self.body_mask_mode = mode;
    }

    /// A joint state (s, named positions) for posing the body mask; false when there is no mask or it was refused.
    pub fn push_joint_state(&mut self, stamp: f64, positions: Vec<(String, f64)>) -> bool {
        self.body_mask.as_mut().is_some_and(|mask| mask.push_joint_state(stamp, positions))
    }

    /// Scans deskewed since the last call, oldest first.
    pub fn take_deskewed(&mut self) -> impl Iterator<Item = DeskewedScan> + '_ {
        self.deskewed.drain(..)
    }

    /// Lengths of the runs of thinned points taken at one instant by one lidar.
    fn runs(&self) -> Vec<usize> {
        let mut runs = Vec::with_capacity(self.thinned.len());
        let mut length = 0;
        for i in 1..self.thinned.len() {
            length += 1;
            if self.thinned[i].time_ms > self.thinned[i - 1].time_ms
                || self.thinned_lidar[i] != self.thinned_lidar[i - 1]
            {
                runs.push(length);
                length = 0;
            }
        }
        runs.push(length + 1);
        runs
    }

    /// Takes every measurement before `now` (predicting up to each, then measuring with it) and
    /// predicts the state on to `now`. The first call starts the filter at `now`.
    fn catch_up(&mut self, now: f64) {
        if !self.started {
            self.started = true;
            (self.state_at, self.covariance_at) = (now, now);
            // what came before the start says nothing about it
            while self.measured.pop_front_if(|m| m.stamp < now).is_some() {}
        }
        self.take_rates(now);
        self.filter
            .predict(now - self.state_at, &self.noise, true, false);
        self.state_at = now;
        let max_s = self.config.wait.max_s;
        if !(0..self.imus.len()).any(|imu| self.heard.reach(imu, max_s).is_some()) {
            // With no IMU to pace it, the covariance grows at every step.
            self.predict_to(now);
        }
    }
}

/// An IMU's mount with the angular acceleration between its `previous` sample and this one
/// (stamp, gyro): a difference of two gyro readings, so its variance is twice one reading's
/// over the interval squared.
fn angular_motion(
    rotation: Matrix3<f64>,
    lever: Vector3<f64>,
    previous: Option<(f64, Vector3<f64>)>,
    (at, gyro): (f64, Vector3<f64>),
    gyro_variance: f64,
) -> ImuMount {
    let (angular_acceleration, angular_acceleration_variance) = match previous {
        Some((t0, gyro0)) if at > t0 => {
            let dt = at - t0;
            (
                rotation * (gyro - gyro0) / dt,
                2.0 * gyro_variance / (dt * dt),
            )
        }
        _ => (Vector3::zeros(), 0.0),
    };
    ImuMount {
        rotation,
        lever,
        angular_acceleration,
        angular_acceleration_variance,
    }
}

/// The running median by the P² algorithm (Jain & Chlamtac, 1985): five markers, so constant memory however long
/// it runs; exact (the lower middle) over the first five values.
#[derive(Debug, Default)]
struct RunningMedian {
    /// Marker heights, ascending, and their positions (1-based counts) once there are five.
    heights: Vec<f64>,
    positions: [f64; 5],
}

impl RunningMedian {
    fn insert(&mut self, value: f64) {
        let (q, n) = (&mut self.heights, &mut self.positions);
        let [Some(&low), Some(&high)] = [q.first(), q.get(4)] else {
            q.insert(q.partition_point(|h| *h < value), value);
            *n = [1.0, 2.0, 3.0, 4.0, 5.0];
            return;
        };
        // the cell the value lands in, stretching an end marker to it
        let cell = match q.iter().rposition(|h| *h <= value) {
            None => 0,
            Some(4) => 3,
            Some(i) => i,
        };
        q[0] = low.min(value);
        q[4] = high.max(value);
        n.iter_mut().skip(cell + 1).for_each(|position| *position += 1.0);
        let count = n[4];
        for i in 1..4 {
            let desired = 1.0 + (count - 1.0) * i as f64 / 4.0;
            let off = desired - n[i];
            if (off >= 1.0 && n[i + 1] - n[i] > 1.0) || (off <= -1.0 && n[i - 1] - n[i] < -1.0) {
                let s = off.signum();
                let parabolic = q[i]
                    + s / (n[i + 1] - n[i - 1])
                        * ((n[i] - n[i - 1] + s) * (q[i + 1] - q[i]) / (n[i + 1] - n[i])
                            + (n[i + 1] - n[i] - s) * (q[i] - q[i - 1]) / (n[i] - n[i - 1]));
                let j = if s > 0.0 { i + 1 } else { i - 1 };
                q[i] = if q[i - 1] < parabolic && parabolic < q[i + 1] {
                    parabolic
                } else {
                    q[i] + s * (q[j] - q[i]) / (n[j] - n[i])
                };
                n[i] += s;
            }
        }
    }

    fn median(&self) -> Option<f64> {
        self.heights.get(self.heights.len().saturating_sub(1) / 2).copied()
    }
}

/// The unit quaternion [x, y, z, w] of a rotation matrix (Shoemake's method).
pub fn quaternion(m: &Matrix3<f64>) -> [f64; 4] {
    let mut q = [0.0; 4];
    let mut t = m[(0, 0)] + (m[(1, 1)] + m[(2, 2)]);
    if t > 0.0 {
        t = (t + 1.0).sqrt();
        q[3] = 0.5 * t;
        t = 0.5 / t;
        q[0] = (m[(2, 1)] - m[(1, 2)]) * t;
        q[1] = (m[(0, 2)] - m[(2, 0)]) * t;
        q[2] = (m[(1, 0)] - m[(0, 1)]) * t;
    } else {
        let mut i = 0;
        if m[(1, 1)] > m[(0, 0)] {
            i = 1;
        }
        if m[(2, 2)] > m[(i, i)] {
            i = 2;
        }
        let j = (i + 1) % 3;
        let k = (j + 1) % 3;
        t = (m[(i, i)] - m[(j, j)] - m[(k, k)] + 1.0).sqrt();
        q[i] = 0.5 * t;
        t = 0.5 / t;
        q[3] = (m[(k, j)] - m[(j, k)]) * t;
        q[j] = (m[(j, i)] + m[(i, j)]) * t;
        q[k] = (m[(k, i)] + m[(i, k)]) * t;
    }
    q
}


/// Voxel centroids per label (so a cube never mixes body and world), merged back in time order; no labels = one group.
fn voxel_by_label(points: &[SurfacePoint], labels: &[u32], voxel: f32) -> (Vec<SurfacePoint>, Vec<u32>) {
    if labels.is_empty() {
        return (voxel_centroids(points, voxel), Vec::new());
    }
    let mut distinct: Vec<u32> = labels.to_vec();
    distinct.sort_unstable();
    distinct.dedup();
    let mut merged: Vec<(SurfacePoint, u32)> = Vec::with_capacity(points.len());
    for label in distinct {
        let group: Vec<SurfacePoint> =
            points.iter().zip(labels).filter(|(_, l)| **l == label).map(|(p, _)| *p).collect();
        merged.extend(voxel_centroids(&group, voxel).into_iter().map(|p| (p, label)));
    }
    merged.sort_by(|a, b| a.0.time_ms.total_cmp(&b.0.time_ms));
    merged.into_iter().unzip()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::odometry_fusion::lio_filter::exp;

    /// A lidar on a body yawing at 2 rad/s while its scan sweeps a fixed ring of points: read in
    /// the turning frame they smear, deskewed they land back where the scan's end sees them.
    #[test]
    fn deskew_undoes_a_rotating_scan() {
        let w = 2.0;
        let lever = Vector3::new(0.3, 0.0, 0.1);
        let yaw = |t: f64| UnitQuaternion::from_scaled_axis(Vector3::new(0.0, 0.0, w * t));
        let moved = |t: f64| Vector3::new(0.5 * t, 0.0, 0.0);
        for frame in [DeskewFrame::Output, DeskewFrame::Odom, DeskewFrame::Lidar] {
            let mut config = LioConfig::default();
            config.deskew.enabled = true;
            config.deskew.frame = frame;
            let mut lio = LioOdometry::new(config, Vec::new(), vec![LidarConfig::default()]);
            lio.set_lidar_mount(0, Matrix3::identity(), lever);
            let (begin, end) = (10.0, 10.1);
            for i in 0..=20 {
                let t = begin + 0.005 * i as f64;
                lio.trajectory.push_back((t, yaw(t), moved(t)));
            }
            let world: Vec<Vector3<f64>> = (0..100)
                .map(|i| {
                    let a = i as f64 * 0.0628;
                    Vector3::new(5.0 * a.cos(), 5.0 * a.sin(), 0.5)
                })
                .collect();
            let points = world
                .iter()
                .enumerate()
                .map(|(i, p)| {
                    let t = begin + 0.001 * i as f64;
                    let lidar = yaw(t).inverse() * (p - moved(t)) - lever;
                    SurfacePoint {
                        position: [lidar.x as f32, lidar.y as f32, lidar.z as f32],
                        reflectivity: 0.0,
                        time_ms: (1.0 * i as f64) as f32,
                    }
                })
                .collect();
            lio.deskew_pending.push_back(PendingDeskew {
                lidar: 0,
                begin,
                end,
                points,
            });
            lio.deskew_ready();
            let scans: Vec<DeskewedScan> = lio.take_deskewed().collect();
            assert_eq!(scans.len(), 1);
            assert_eq!(scans[0].stamp, end);
            for (p, w) in scans[0].points.iter().zip(&world) {
                let expected = match frame {
                    DeskewFrame::Odom => *w,
                    DeskewFrame::Output => yaw(end).inverse() * (w - moved(end)),
                    DeskewFrame::Lidar => yaw(end).inverse() * (w - moved(end)) - lever,
                };
                let got = Vector3::new(p.position[0] as f64, p.position[1] as f64, p.position[2] as f64);
                assert!((got - expected).norm() < 1e-4, "{frame:?}: {got} vs {expected}");
            }
        }
    }

    /// The body is cut from the deskewed points, posed at the scan's end: a box around where some ring points sit at
    /// the end takes exactly those, though the raw points (each where the body was at its own instant) fall elsewhere.
    #[test]
    fn body_mask_cuts_after_deskewing() {
        let w = 2.0;
        let lever = Vector3::new(0.3, 0.0, 0.1);
        let yaw = |t: f64| UnitQuaternion::from_scaled_axis(Vector3::new(0.0, 0.0, w * t));
        let moved = |t: f64| Vector3::new(0.5 * t, 0.0, 0.0);
        let (begin, end) = (10.0, 10.1);
        let world: Vec<Vector3<f64>> = (0..100)
            .map(|i| {
                let a = i as f64 * 0.0628;
                Vector3::new(5.0 * a.cos(), 5.0 * a.sin(), 0.5)
            })
            .collect();
        let at_end: Vec<Vector3<f64>> = world.iter().map(|w| yaw(end).inverse() * (w - moved(end))).collect();
        // a box in the body frame around the end positions of points 0..10
        let (low, high) = at_end[..10].iter().fold(
            ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]),
            |(lo, hi), p| {
                ([lo[0].min(p.x), lo[1].min(p.y), lo[2].min(p.z)], [hi[0].max(p.x), hi[1].max(p.y), hi[2].max(p.z)])
            },
        );
        let centre: [f64; 3] = std::array::from_fn(|i| (low[i] + high[i]) / 2.0);
        let size: [f64; 3] = std::array::from_fn(|i| high[i] - low[i] + 0.002);
        let inside = |p: &Vector3<f64>| (0..3).all(|i| (p[i] - centre[i]).abs() <= size[i] / 2.0);
        let usda = format!(
            r#"#usda 1.0
def Xform "base" ( prepend apiSchemas = ["PhysicsRigidBodyAPI"] ) {{
    def Cube "box" ( prepend apiSchemas = ["PhysicsCollisionAPI"] ) {{
        double size = 1
        double3 xformOp:translate = ({}, {}, {})
        float3 xformOp:scale = ({}, {}, {})
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
    }}
}}"#,
            centre[0], centre[1], centre[2], size[0], size[1], size[2]
        );
        let body = usd_point_mask::Body::from_usd(&usda, &usd_point_mask::Options { padding_m: 0.0, links: None }).unwrap();
        let mut config = LioConfig::default();
        config.deskew.enabled = true;
        config.deskew.frame = DeskewFrame::Output;
        let mut lio = LioOdometry::new(config, Vec::new(), vec![LidarConfig::default()]);
        lio.set_lidar_mount(0, Matrix3::identity(), lever);
        lio.set_body_mask(BodyMask::new(body, usd_point_mask::Transform::IDENTITY, 5.0), BodyMaskMode::Filter);
        for i in 0..=20 {
            let t = begin + 0.005 * i as f64;
            lio.trajectory.push_back((t, yaw(t), moved(t)));
        }
        let raw: Vec<Vector3<f64>> = world
            .iter()
            .enumerate()
            .map(|(i, p)| yaw(begin + 0.001 * i as f64).inverse() * (p - moved(begin + 0.001 * i as f64)) - lever)
            .collect();
        let points: Vec<SurfacePoint> = raw
            .iter()
            .enumerate()
            .map(|(i, l)| SurfacePoint {
                position: [l.x as f32, l.y as f32, l.z as f32],
                reflectivity: 0.0,
                time_ms: i as f32,
            })
            .collect();
        let pending = || PendingDeskew { lidar: 0, begin, end, points: points.clone() };
        let expected_cut = at_end.iter().filter(|p| inside(p)).count();
        let raw_cut = raw.iter().map(|l| l + lever).filter(|p| inside(p)).count();
        assert!(expected_cut >= 10);
        assert_ne!(expected_cut, raw_cut, "the test must tell deskewed from raw positions");
        // a body that needs no joints is posed at once
        lio.deskew_pending.push_back(pending());
        lio.deskew_ready();
        let scans: Vec<DeskewedScan> = lio.take_deskewed().collect();
        assert_eq!(scans.len(), 1);
        assert_eq!(scans[0].points.len(), world.len() - expected_cut);
        for p in &scans[0].points {
            let got = Vector3::new(p.position[0] as f64, p.position[1] as f64, p.position[2] as f64);
            assert!(!inside(&got), "{got} is on the body");
        }
        assert_eq!(lio.body_mask_stats.points_on_body, expected_cut as u64);
        assert_eq!(lio.body_mask_stats.scans, 1);
        assert!(scans[0].labels.is_empty());
        // labeling keeps every point and labels exactly the body's, which sit inside the box
        lio.body_mask_mode = BodyMaskMode::Label;
        lio.deskew_pending.push_back(pending());
        lio.deskew_ready();
        let labeled: Vec<DeskewedScan> = lio.take_deskewed().collect();
        assert_eq!(labeled[0].points.len(), world.len());
        assert_eq!(labeled[0].labels.len(), world.len());
        assert_eq!(labeled[0].labels.iter().filter(|l| **l == 1).count(), expected_cut);
        for (p, label) in labeled[0].points.iter().zip(&labeled[0].labels) {
            let got = Vector3::new(p.position[0] as f64, p.position[1] as f64, p.position[2] as f64);
            assert_eq!(*label == 1, inside(&got), "{got} labeled {label}");
        }
    }

    /// The filter's own scans lose the body too, in either mode: points in a box ahead of the lidar never reach it.
    #[test]
    fn body_mask_cuts_the_scans_the_filter_matches() {
        let usda = r#"#usda 1.0
def Xform "base" ( prepend apiSchemas = ["PhysicsRigidBodyAPI"] ) {
    def Cube "box" ( prepend apiSchemas = ["PhysicsCollisionAPI"] ) {
        double size = 1
        double3 xformOp:translate = (2, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }
}"#;
        for mode in [BodyMaskMode::Filter, BodyMaskMode::Label] {
            let body = usd_point_mask::Body::from_usd(usda, &usd_point_mask::Options { padding_m: 0.0, links: None }).unwrap();
            // every point kept, so the cut is exactly the box's
            let lidar = LidarConfig { keep_every: 1, ..LidarConfig::default() };
            let mut lio = LioOdometry::new(LioConfig::default(), Vec::new(), vec![lidar]);
            lio.set_lidar_mount(0, Matrix3::identity(), Vector3::zeros());
            lio.set_body_mask(BodyMask::new(body, usd_point_mask::Transform::IDENTITY, 5.0), mode);
            // points at x = 0.6..5.9 m every 0.1 m: the box holds x in [1.5, 2.5]
            let points: Vec<[f32; 3]> = (0..60).map(|i| [0.6 + 0.1 * i as f32, 0.0, 0.0]).collect();
            let on_box = points.iter().filter(|p| (1.5..=2.5).contains(&(p[0] as f64))).count();
            let scan = LidarScan {
                timestamp_ns: 1_000_000_000,
                frame_id: "lidar".into(),
                offsets_ns: vec![0; points.len()],
                points,
                tags: Vec::new(),
                intensities: Vec::new(),
            };
            lio.push_scan(0, &scan);
            let cut = lio.body_mask_stats.filter_points_cut as usize;
            assert!(cut + 1 >= on_box && cut <= on_box, "{mode:?}: cut {cut}, box holds {on_box}");
            assert!(cut > 0);
        }
    }

    /// A scan is deskewed as it lands, before the filter reaches it: the poses past the filter's newest carried on by
    /// its velocity.
    #[test]
    fn deskew_goes_as_the_scan_lands() {
        let mut config = LioConfig::default();
        config.deskew.enabled = true;
        config.deskew.frame = DeskewFrame::Odom;
        let mut lio = LioOdometry::new(config, Vec::new(), vec![LidarConfig::default()]);
        lio.set_lidar_mount(0, Matrix3::identity(), Vector3::zeros());
        // the filter has fused up to 0.5 s, still, then moving at 1 m/s along x
        lio.trajectory.push_back((0.0, UnitQuaternion::identity(), Vector3::zeros()));
        lio.trajectory.push_back((0.5, UnitQuaternion::identity(), Vector3::zeros()));
        lio.filter.x.velocity = Vector3::new(1.0, 0.0, 0.0);
        lio.deskew_pending.push_back(PendingDeskew {
            lidar: 0,
            begin: 0.7,
            end: 0.8,
            points: vec![SurfacePoint { position: [2.0, 0.0, 0.0], reflectivity: 0.0, time_ms: 100.0 }],
        });
        lio.deskew_ready();
        // the point at 0.8 s, 0.3 s past the filter's newest at 1 m/s, is 2.3 m out
        let scans: Vec<DeskewedScan> = lio.take_deskewed().collect();
        assert_eq!(scans.len(), 1);
        let x = scans[0].points[0].position[0];
        assert!((x - 2.3).abs() < 1e-5, "{x}");
    }

    /// A body whose joints have no state yet can't be posed: the scan is dropped (counted), not published uncut.
    #[test]
    fn body_mask_drops_scans_until_a_joint_state() {
        let usda = r#"#usda 1.0
def Xform "robot" {
    def Xform "base" ( prepend apiSchemas = ["PhysicsRigidBodyAPI"] ) {}
    def Xform "leg" ( prepend apiSchemas = ["PhysicsRigidBodyAPI"] ) {
        def Cube "box" ( prepend apiSchemas = ["PhysicsCollisionAPI"] ) {
            double size = 1
            float3 xformOp:scale = (0.2, 0.2, 1)
            uniform token[] xformOpOrder = ["xformOp:scale"]
        }
    }
    def PhysicsRevoluteJoint "hip" {
        uniform token physics:axis = "Y"
        rel physics:body0 = </robot/base>
        rel physics:body1 = </robot/leg>
    }
}"#;
        let body = usd_point_mask::Body::from_usd(usda, &usd_point_mask::Options { padding_m: 0.0, links: None }).unwrap();
        let mut config = LioConfig::default();
        config.deskew.enabled = true;
        let mut lio = LioOdometry::new(config, Vec::new(), vec![LidarConfig::default()]);
        lio.set_lidar_mount(0, Matrix3::identity(), Vector3::zeros());
        lio.set_body_mask(BodyMask::new(body, usd_point_mask::Transform::IDENTITY, 5.0), BodyMaskMode::Filter);
        lio.trajectory.push_back((0.0, UnitQuaternion::identity(), Vector3::zeros()));
        lio.trajectory.push_back((1.0, UnitQuaternion::identity(), Vector3::zeros()));
        let scan = |begin: f64| PendingDeskew {
            lidar: 0,
            begin,
            end: begin + 0.1,
            points: vec![
                SurfacePoint { position: [0.0, 0.0, 0.0], reflectivity: 0.0, time_ms: 0.0 },
                SurfacePoint { position: [3.0, 0.0, 0.0], reflectivity: 0.0, time_ms: 0.0 },
            ],
        };
        lio.deskew_pending.push_back(scan(0.2));
        lio.deskew_ready();
        assert_eq!(lio.take_deskewed().count(), 0);
        assert_eq!(lio.body_mask_stats.unposed, 1);
        // the only state came long before the scan: the newest still poses it
        assert!(lio.push_joint_state(0.0, vec![("hip".to_string(), 0.0)]));
        lio.deskew_pending.push_back(scan(0.5));
        lio.deskew_ready();
        let scans: Vec<DeskewedScan> = lio.take_deskewed().collect();
        assert_eq!(scans.len(), 1);
        assert_eq!(scans[0].points.len(), 1);
        assert_eq!(scans[0].points[0].position, [3.0, 0.0, 0.0]);
    }

    /// A body at the origin, still for a second (to level), then spun up over half a second to
    /// turn about z at `w` rad/s, read by IMUs at `mounts` (body_from_imu rotation, lever,
    /// gyro bias), 200 Hz.
    fn turning(
        mounts: &[(Matrix3<f64>, Vector3<f64>, Vector3<f64>)],
        w: f64,
        seconds: f64,
    ) -> LioOdometry {
        let imus = mounts
            .iter()
            .map(|_| ImuSetup::new(point_lio_imu(), [0.0001, 0.0001]))
            .collect();
        let mut lio = LioOdometry::new(LioConfig::default(), imus, Vec::new());
        for (i, (rotation, lever, _)) in mounts.iter().enumerate() {
            lio.set_imu_mount(i, *rotation, *lever);
        }
        let up = Vector3::new(0.0, 0.0, 9.81);
        for k in 0..(seconds * 200.0) as usize {
            let t = k as f64 / 200.0;
            let spin_up = ((t - 1.0) / 0.5).clamp(0.0, 1.0);
            let rate = Vector3::new(0.0, 0.0, w * spin_up);
            let acceleration = Vector3::new(
                0.0,
                0.0,
                if spin_up > 0.0 && spin_up < 1.0 {
                    w / 0.5
                } else {
                    0.0
                },
            );
            for (i, (rotation, lever, bias)) in mounts.iter().enumerate() {
                let specific_force =
                    up + rate.cross(&rate.cross(lever)) + acceleration.cross(lever);
                let gyro = rotation.transpose() * rate + bias;
                let accel = rotation.transpose() * specific_force / 9.81;
                lio.push_imu(i, t, gyro, accel);
            }
            while lio.step().is_some() {}
        }
        lio
    }

    #[test]
    fn an_imu_away_from_the_body_reads_its_turn_and_its_lever_arm() {
        // Tilted on every axis and 0.3 m out: turning at 2 rad/s it feels 1.2 m/s^2 inward.
        let mount = (
            exp(&Vector3::new(-0.88, 0.88, -1.38)),
            Vector3::new(0.3, 0.0, 0.0),
            Vector3::zeros(),
        );
        let lio = turning(&[mount], 2.0, 4.0);
        let x = lio.state();
        assert!(
            (x.angular_velocity - Vector3::new(0.0, 0.0, 2.0)).norm() < 0.05,
            "{}",
            x.angular_velocity
        );
        assert!(
            x.velocity.norm() < 0.05,
            "the centripetal pull read as motion: {}",
            x.velocity
        );
        assert!(x.position.norm() < 0.05, "{}", x.position);
    }

    #[test]
    fn a_second_imu_learns_how_its_gyro_bias_differs() {
        let body = (Matrix3::identity(), Vector3::zeros(), Vector3::zeros());
        let bias = Vector3::new(0.05, -0.03, 0.02);
        let second = (
            exp(&Vector3::new(0.0, 0.0, std::f64::consts::FRAC_PI_2)),
            Vector3::new(0.0, 0.2, 0.0),
            bias,
        );
        let lio = turning(&[body, second], 1.0, 10.0);
        // Two gyros tell only their biases' difference apart (nothing says which one is
        // off), so that is what the filter must have found, in the body's axes.
        let learned = lio.filter.extra.fixed_rows::<3>(0).into_owned();
        let difference = second.0 * learned - lio.state().gyro_bias;
        assert!(
            (difference - second.0 * bias).norm() < 0.005,
            "{difference}"
        );
        // Nor which one to believe, so the turn is off by no more than the bias between them.
        let turn_error = (lio.state().angular_velocity - Vector3::new(0.0, 0.0, 1.0)).norm();
        assert!(turn_error < bias.norm(), "{turn_error}");
    }

    /// One 100 ms sweep from `start_s` of a closed 9.74 x 9.74 x 3.74 m box room seen from (0.3, -0.2, 0) (body frame =
    /// lidar frame), points on a `spacing` grid of each wall, the floor and the ceiling, timed by azimuth. Off the map's 0.5 m voxel boundaries,
    /// as real surfaces are: a point exactly on one flips voxels with any pose update, however small.
    fn room_scan(spacing: f64, start_s: f64) -> LidarScan {
        let origin = Vector3::new(0.3, -0.2, 0.0);
        let mut points = Vec::new();
        let steps = |lo: f64, hi: f64| {
            (0..=((hi - lo) / spacing).round() as i32).map(move |i| lo + spacing * i as f64)
        };
        let walls = steps(-4.87, 4.87).flat_map(|a| {
            steps(-0.87, 2.87).flat_map(move |z| {
                [Vector3::new(4.87, a, z), Vector3::new(-4.87, a, z), Vector3::new(a, 4.87, z), Vector3::new(a, -4.87, z)]
            })
        });
        let floor_and_ceiling = steps(-4.87, 4.87)
            .flat_map(|x| steps(-4.87, 4.87).flat_map(move |y| [Vector3::new(x, y, -0.87), Vector3::new(x, y, 2.87)]));
        for surface in walls.chain(floor_and_ceiling) {
            let p = surface - origin;
            let azimuth = p.y.atan2(p.x) + std::f64::consts::PI;
            let offset = (azimuth / (2.0 * std::f64::consts::PI) * 99e6) as u32;
            points.push(([p.x as f32, p.y as f32, p.z as f32], offset));
        }
        points.sort_by_key(|(_, t)| *t);
        LidarScan {
            timestamp_ns: (start_s * 1e9).round() as i64,
            points: points.iter().map(|(p, _)| *p).collect(),
            offsets_ns: points.iter().map(|(_, t)| *t).collect(),
            ..Default::default()
        }
    }

    /// A still body in that room for `seconds` from 1 s: lidar 0 sweeping at 10 Hz until `lidar_until` s, lidar 1
    /// never mounted (as the M20's rear lidar with its laser off), IMU k at 200 Hz until `imus_until[k]` s. The
    /// filter, and the most scans and measurements ever waiting.
    fn still_room(imus_until: &[f64], lidar_until: f64, seconds: f64) -> (LioOdometry, usize) {
        let imus = imus_until.iter().map(|_| ImuSetup::new(point_lio_imu(), [0.0001, 0.0001])).collect();
        let mut lio = LioOdometry::new(LioConfig::default(), imus, vec![LidarConfig::default(); 2]);
        (0..imus_until.len()).for_each(|imu| lio.set_imu_mount(imu, Matrix3::identity(), Vector3::zeros()));
        lio.set_lidar_mount(0, Matrix3::identity(), Vector3::zeros());
        let (mut imu_t, mut most_waiting) = (0.9, 0);
        for k in 0..(seconds * 10.0) as usize {
            let begin = 1.0 + k as f64 * 0.1;
            while imu_t <= begin + 0.15 {
                for (imu, _) in imus_until.iter().enumerate().filter(|(_, until)| imu_t < **until) {
                    lio.push_imu(imu, imu_t, Vector3::zeros(), Vector3::new(0.0, 0.0, 1.0));
                }
                imu_t += 0.005;
            }
            if begin < lidar_until {
                lio.push_scan(0, &room_scan(0.5, begin));
            }
            while lio.step().is_some() {}
            most_waiting = most_waiting.max(lio.pending().0 + lio.pending().1);
        }
        (lio, most_waiting)
    }

    #[test]
    fn a_dead_sensor_costs_quality_never_the_odometry_and_nothing_waits_on_it_for_long() {
        let newest = |lio: &LioOdometry| lio.history().newest().unwrap_or(0.0);
        // The M20 on 2026-12-08: its only IMU never mounted, and every front scan waited for it until memory ran
        // out. Now the lidar goes on alone; and so it does when either IMU dies, or there is none.
        for imus in [&[0.0][..], &[3.0, f64::INFINITY], &[f64::INFINITY, 3.0], &[]] {
            let (lio, most_waiting) = still_room(imus, f64::INFINITY, 10.0);
            assert!(newest(&lio) > 10.5 && most_waiting <= 11 + 2 * 201, "{imus:?}: {} {most_waiting}", newest(&lio));
            assert!(lio.state().position.norm() < 0.05, "{imus:?}: {}", lio.state().position);
        }
        // The lidar dies at 5 s: the IMUs go on alone.
        let (lio, _) = still_room(&[f64::INFINITY, f64::INFINITY], 5.0, 10.0);
        assert!(newest(&lio) > 10.5, "{}", newest(&lio));
        // Everything dies at 5 s: the odometry stops, and no pose is made up past the wait bound.
        let (lio, most_waiting) = still_room(&[5.0], 5.0, 10.0);
        let stopped = newest(&lio);
        assert!(stopped < 5.2 && most_waiting <= 11 + 201, "{stopped} {most_waiting}");
        assert!(lio.location_at(stopped + 0.5).is_some() && lio.location_at(stopped + 1.5).is_none());
    }

    #[test]
    fn late_points_never_grow_the_map_so_a_still_robot_costs_the_same_forever() {
        // A second, denser lidar whose stream runs 0.4 s behind: the filter never waits for it,
        // so all its points are late. They used to be grown into the map from whatever the
        // per-point buffers held (a previous scan's points, or blanks at the origin), every scan.
        let mut lio = LioOdometry::new(
            LioConfig::default(),
            vec![ImuSetup::new(point_lio_imu(), [0.0001, 0.0001])],
            vec![LidarConfig::default(), LidarConfig::default()],
        );
        lio.set_imu_mount(0, Matrix3::identity(), Vector3::zeros());
        for lidar in 0..2 {
            lio.set_lidar_mount(lidar, Matrix3::identity(), Vector3::zeros());
        }
        let mut imu_t = 0.0;
        let mut sizes = Vec::new();
        for k in 0..300usize {
            let begin = 1.0 + k as f64 * 0.1;
            while imu_t <= begin + 0.15 {
                lio.push_imu(0, imu_t, Vector3::zeros(), Vector3::new(0.0, 0.0, 1.0));
                imu_t += 0.005;
            }
            lio.push_scan(0, &room_scan(0.5, begin));
            if k >= 4 {
                lio.push_scan(1, &room_scan(0.2, begin - 0.4 + 0.005));
            }
            while lio.step().is_some() {}
            sizes.push(lio.map_points());
        }
        assert!(lio.late_points() > 0, "the test must make late points");
        let (early, late) = (sizes[150], sizes[299]);
        assert!(late <= early + early / 50, "the map grew from {early} to {late} points at rest");
        assert!(lio.state().position.norm() < 0.05, "{}", lio.state().position);
    }

    #[test]
    fn location_at_interpolates_recent_states_and_carries_the_newest_on_by_its_velocity() {
        let mut lio = LioOdometry::new(LioConfig::default(), Vec::new(), vec![LidarConfig::default()]);
        // nothing to say before the filter has a state
        assert!(lio.location_at(1.0).is_none());
        let state = |stamp: f64, x: f64| LioPose {
            stamp,
            position: Vector3::new(x, 0.0, 0.0),
            quaternion: [0.0, 0.0, 0.0, 1.0],
            velocity: Vector3::new(2.0, 0.0, 0.0),
            angular_velocity: Vector3::new(0.0, 0.0, 1.0),
        };
        lio.history.record(state(1.0, 0.0), 1.0);
        lio.history.record(state(1.1, 0.2), 1.0);
        // between two kept states: linear, at the instant asked
        let between = lio.location_at(1.05).expect("between");
        assert_eq!(between.stamp, 1.05);
        assert!((between.position.x - 0.1).abs() < 1e-12, "{}", between.position);
        // past the newest: its velocity and angular velocity carry it on
        let ahead = lio.location_at(1.2).expect("ahead");
        assert!((ahead.position.x - 0.4).abs() < 1e-12, "{}", ahead.position);
        let yaw = UnitQuaternion::from_quaternion(nalgebra::Quaternion::new(
            ahead.quaternion[3],
            ahead.quaternion[0],
            ahead.quaternion[1],
            ahead.quaternion[2],
        ))
        .euler_angles()
        .2;
        assert!((yaw - 0.1).abs() < 1e-9, "{yaw}");
        // before the kept history: nothing
        assert!(lio.location_at(0.5).is_none());
        // cheap enough for any rate: 100k readings (100 s at 1 kHz) well under a second, even unoptimized
        let start = std::time::Instant::now();
        for i in 0..100_000u32 {
            std::hint::black_box(lio.location_at(1.0 + f64::from(i) * 1e-6));
        }
        assert!(start.elapsed().as_secs_f64() < 1.0, "{:?}", start.elapsed());
    }

    #[test]
    fn the_running_median_is_the_middle_value() {
        let mut median = RunningMedian::default();
        for (value, expected) in [(5.0, 5.0), (1.0, 1.0), (3.0, 3.0), (9.0, 3.0), (7.0, 5.0)] {
            median.insert(value);
            assert_eq!(median.median(), Some(expected));
        }
    }

    #[test]
    fn quaternion_matches_the_rotation_on_both_branches() {
        for v in [Vector3::new(0.0, 0.0, 1.0), Vector3::new(3.0, 0.1, 0.0)] {
            let r = exp(&v);
            let [x, y, z, w] = quaternion(&r);
            let back =
                nalgebra::UnitQuaternion::from_quaternion(nalgebra::Quaternion::new(w, x, y, z));
            assert!((back.to_rotation_matrix().into_inner() - r).norm() < 1e-12);
        }
    }
}
