// Copyright 2026 Dimensional Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Scans and IMU samples grouped the way Point-LIO groups them, and the filter levelled the way
// it levels: so the two can be compared stage by stage, bit for bit. A scan is taken once the
// IMU has reached its last point; until enough samples have been seen, every scan's samples
// join one growing batch whose running mean is the stationary specific force, and the first
// scan past that count turns the body so the mean points against gravity.

use std::collections::VecDeque;

use nalgebra::{Matrix3, Vector3};

use super::scan_points::SurfacePoint;
use crate::log::WaitBound;

/// How the filter is levelled from its first IMU.
#[derive(Clone, Copy, Debug)]
pub struct LevelConfig {
    /// m/s^2: the gravity the levelled world frame holds.
    pub gravity: f64,
    /// The running mean is trusted once it has counted past this many samples.
    pub samples: u32,
    /// rad/s: a sample turning faster restarts levelling; 0 never restarts.
    pub gyro_limit: f64,
}

impl Default for LevelConfig {
    fn default() -> Self {
        Self {
            gravity: 9.81,
            samples: 100,
            gyro_limit: 0.0,
        }
    }
}

/// One IMU sample: seconds as ROS stamps them, rad/s and g.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StampedImu {
    pub stamp: f64,
    pub gyro: Vector3<f64>,
    pub accel_g: Vector3<f64>,
}

/// What levelling decides: the body's world rotation, the world's gravity and the specific
/// force the body then reads at rest.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Level {
    pub rotation: Matrix3<f64>,
    pub gravity: Vector3<f64>,
    pub specific_force: Vector3<f64>,
}

/// A scan taken with the IMU samples that reach it, merged with every other lidar's scan that
/// began before it ended: each lidar's points, timed from `begin`.
#[derive(Clone, Debug)]
pub struct SyncedScan {
    pub begin: f64,
    pub end: f64,
    pub parts: Vec<(usize, Vec<SurfacePoint>)>,
    /// Set on the scan that levelled the filter.
    pub level: Option<Level>,
}

/// One lidar's timing, learned from its scans: what tells a lidar that has gone quiet from
/// one whose next scan is merely still in flight.
#[derive(Clone, Copy, Debug, Default)]
struct LidarTiming {
    newest_end: f64,
    scans: u32,
    /// s: mean begin-to-begin interval.
    mean_period: f64,
    newest_begin: f64,
    /// Its own periods it may run quiet before another lidar's scan goes on without it.
    max_wait_periods: f64,
}

impl LidarTiming {
    /// Quiet for a whole interval past its usual one, as the newest scan of any lidar measures
    /// it: scans share their path to the filter, so a delay on it holds them all back alike,
    /// while IMU samples (small, on their own path) can run far ahead of every scan.
    fn overdue(&self, newest_scan_begin: f64) -> bool {
        self.scans >= 2
            && newest_scan_begin > self.newest_end + self.max_wait_periods * self.mean_period
    }
}

/// Seconds rounded to the nanosecond, as a ROS time holds them.
pub fn ros_seconds(t: f64) -> f64 {
    let mut sec = t.floor() as u64;
    let mut nsec = ((t - sec as f64) * 1e9).round() as u64;
    sec += nsec / 1_000_000_000;
    nsec %= 1_000_000_000;
    sec as f64 + 1e-9 * nsec as f64
}

/// A message stamp in ns as seconds, the way a ROS header's sec and nsec add up.
pub fn header_seconds(stamp_ns: i64) -> f64 {
    let sec = stamp_ns.div_euclid(1_000_000_000);
    let nsec = stamp_ns.rem_euclid(1_000_000_000);
    sec as f64 + nsec as f64 * 1e-9
}

#[derive(Debug, Default)]
pub struct ScanSync {
    /// Per lidar, its scans' begin and points, oldest first.
    scans: Vec<VecDeque<(f64, Vec<SurfacePoint>)>>,
    timing: Vec<LidarTiming>,
    /// Without an IMU a scan is ready as it arrives and nothing levels.
    pub inertial: bool,
    /// Samples not yet taken: the filter's update loop reads them from here once levelled.
    pub imus: VecDeque<StampedImu>,
    newest_imu: f64,
    /// Bounds both queues and the filter's measurements.
    pub wait: WaitBound,
    /// Until the map has its first points, scans still take the samples that reach them.
    map_ready: bool,
    /// The scan at the head of `scans`, with its end, once taken up.
    taken: Option<f64>,
    /// Every sample handed to levelling so far; never emptied, so the mean recounts them.
    batch: Vec<StampedImu>,
    mean_accel: Vector3<f64>,
    mean_gyro: Vector3<f64>,
    counted: u64,
    started: bool,
    levelled: bool,
    level_config: LevelConfig,
    /// The samples bracketing the scan start once levelled.
    pub imu_before: StampedImu,
    pub imu_after: StampedImu,
}

impl ScanSync {
    pub fn new(inertial: bool) -> Self {
        Self::with_level(inertial, LevelConfig::default())
    }

    pub fn with_level(inertial: bool, level_config: LevelConfig) -> Self {
        Self {
            mean_accel: Vector3::new(0.0, 0.0, -1.0),
            counted: 1,
            inertial,
            levelled: !inertial,
            level_config,
            ..Self::default()
        }
    }

    /// How many of its own scan periods a lidar may run quiet before the others go on without
    /// it (each lidar's own, by index; unset lidars wait 2 periods).
    pub fn set_max_wait_periods(&mut self, lidar: usize, periods: f64) {
        self.ensure_lidar(lidar);
        if let Some(timing) = self.timing.get_mut(lidar) {
            timing.max_wait_periods = periods;
        }
    }

    fn ensure_lidar(&mut self, lidar: usize) {
        if self.scans.len() <= lidar {
            self.scans.resize_with(lidar + 1, VecDeque::new);
            self.timing.resize(
                lidar + 1,
                LidarTiming {
                    max_wait_periods: 2.0,
                    ..LidarTiming::default()
                },
            );
        }
    }

    pub fn newest_imu(&self) -> f64 {
        self.newest_imu
    }

    /// `stamp` in seconds; samples older than the newest are dropped.
    pub fn push_imu(&mut self, stamp: f64, gyro: Vector3<f64>, accel_g: Vector3<f64>) {
        let stamp = ros_seconds(stamp);
        if stamp < self.newest_imu {
            return;
        }
        self.imus.push_back(StampedImu {
            stamp,
            gyro,
            accel_g,
        });
        self.newest_imu = stamp;
        self.wait.trim(&mut self.imus, |s| s.stamp, stamp, "imu samples", || "a scan from a lidar".into());
    }

    /// `start_ns` the scan's stamp; a lidar's scans older than its newest are dropped.
    pub fn push_scan(&mut self, lidar: usize, start_ns: u64, points: Vec<SurfacePoint>) {
        self.ensure_lidar(lidar);
        let stamp = ros_seconds(start_ns as f64 / 1e9);
        let Some(timing) = self.timing.get_mut(lidar) else {
            return;
        };
        if timing.scans > 0 && stamp < timing.newest_begin {
            return;
        }
        let end = stamp + latest_ms(&points) as f64 / 1000.0;
        if timing.scans > 0 {
            let n = timing.scans as f64;
            timing.mean_period += (stamp - timing.newest_begin - timing.mean_period) / n;
        }
        timing.scans += 1;
        timing.newest_begin = stamp;
        timing.newest_end = timing.newest_end.max(end);
        if let Some(queue) = self.scans.get_mut(lidar) {
            queue.push_back((stamp, points));
        }
        let newest = self.timing.iter().map(|t| t.newest_begin).fold(f64::NEG_INFINITY, f64::max);
        let (imu, inertial) = (self.newest_imu, self.inertial);
        let waiting_for = || match imu {
            0.0 if inertial => "the first IMU: none of its samples has come (is its frame mounted?)".to_string(),
            _ => format!("the first IMU (newest sample {:.1} s behind) or another lidar", newest - imu),
        };
        for queue in &mut self.scans {
            if self.wait.trim(queue, |(begin, _)| *begin, newest, "lidar scans", waiting_for) {
                self.taken = None;
            }
        }
    }

    /// The map has its first points: from here the filter takes the samples itself.
    pub fn set_map_ready(&mut self) {
        self.map_ready = true;
    }

    pub fn pending_scans(&self) -> usize {
        self.scans.iter().map(VecDeque::len).sum()
    }

    /// The lidar whose oldest pending scan began first.
    fn head(&self) -> Option<usize> {
        self.scans
            .iter()
            .enumerate()
            .filter_map(|(l, queue)| queue.front().map(|(begin, _)| (l, *begin)))
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(l, _)| l)
    }

    /// The next scan whose samples have all arrived, if any. A scan before levelling comes
    /// back without points: it only fed the mean.
    pub fn next_scan(&mut self) -> Option<SyncedScan> {
        let lead = self.head()?;
        if self.inertial && self.imus.is_empty() {
            return None;
        }
        let end = match self.taken {
            Some(end) => end,
            None => {
                let (begin, points) = self.scans.get(lead)?.front()?;
                if points.is_empty() {
                    if let Some(queue) = self.scans.get_mut(lead) {
                        queue.pop_front();
                    }
                    return None;
                }
                let end = begin + latest_ms(points) as f64 / 1000.0;
                self.taken = Some(end);
                end
            }
        };
        let newest_scan_begin = self
            .timing
            .iter()
            .map(|t| t.newest_begin)
            .fold(f64::NEG_INFINITY, f64::max);
        if self.inertial && self.newest_imu < end {
            return None;
        }
        // Another lidar may still deliver a scan that began before this one ended.
        let waiting = self.timing.iter().enumerate().any(|(l, timing)| {
            l != lead
                && timing.scans >= 2
                && timing.newest_begin + timing.mean_period < end
                && !timing.overdue(newest_scan_begin)
        });
        if waiting && self.inertial {
            return None;
        }
        if self.inertial && (!self.levelled || !self.map_ready) {
            let mut stamp = self.imus.front().map_or(end, |s| s.stamp);
            while stamp < end && self.imus.front().is_some_and(|s| s.stamp <= end) && self.next_imu() {
                stamp = self.imu_after.stamp;
                self.batch.push(self.imu_after);
            }
        }
        let (begin, points) = self.scans.get_mut(lead)?.pop_front()?;
        self.taken = None;
        let mut parts = vec![(lead, points)];
        for (l, queue) in self.scans.iter_mut().enumerate() {
            if l == lead {
                continue;
            }
            // Another lidar's points up to this scan's end join it; the rest wait for the
            // next one, so overlapping lidars never hand the filter a point it has passed.
            while let Some((other_begin, queued)) = queue.front_mut().filter(|(b, _)| *b < end) {
                let other_begin = *other_begin;
                let cut = ((end - other_begin) * 1000.0) as f32;
                let (mut points, later): (Vec<_>, Vec<_>) =
                    queued.drain(..).partition(|p| p.time_ms <= cut);
                let whole = later.is_empty();
                if whole {
                    queue.pop_front();
                } else {
                    *queued = later;
                }
                let shift = ((other_begin - begin) * 1000.0) as f32;
                for p in &mut points {
                    p.time_ms += shift;
                }
                if !points.is_empty() {
                    parts.push((l, points));
                }
                if !whole {
                    break;
                }
            }
        }
        let level = self.level(begin);
        if !self.levelled {
            parts.clear();
        }
        Some(SyncedScan {
            begin,
            end,
            parts,
            level,
        })
    }

    /// Moves `imu_before` and `imu_after` on by the oldest queued sample; false when none is queued.
    pub fn next_imu(&mut self) -> bool {
        let Some(next) = self.imus.pop_front() else {
            return false;
        };
        self.imu_before = std::mem::replace(&mut self.imu_after, next);
        true
    }

    /// Levels from the samples so far without a scan, for a filter with no lidar: true once
    /// levelled.
    pub fn level_without_scans(&mut self) -> Option<Level> {
        if self.levelled || self.imus.is_empty() {
            return None;
        }
        let newest = self.newest_imu;
        while self.next_imu() {
            self.batch.push(self.imu_after);
        }
        self.level(newest)
    }

    fn level(&mut self, begin: f64) -> Option<Level> {
        if self.levelled || self.batch.is_empty() {
            return None;
        }
        let limit = self.level_config.gyro_limit;
        if limit > 0.0 && self.batch.iter().any(|sample| sample.gyro.norm() > limit) {
            // the body turned: start again from the samples that follow
            self.batch.clear();
            self.started = false;
            return None;
        }
        if !self.started {
            let first = self.batch.first()?;
            self.started = true;
            self.counted = 1;
            self.mean_accel = first.accel_g;
            self.mean_gyro = first.gyro;
        }
        for sample in &self.batch {
            let n = self.counted as f64;
            self.mean_accel += (sample.accel_g - self.mean_accel) / n;
            self.mean_gyro += (sample.gyro - self.mean_gyro) / n;
            self.counted += 1;
        }
        if self.counted <= u64::from(self.level_config.samples) {
            return None;
        }
        self.levelled = true;
        while begin > self.imu_after.stamp && self.next_imu() {}
        let world_gravity = self.level_config.gravity;
        let measured = (-1.0 * self.mean_accel) * world_gravity / 1.0;
        let gravity = Vector3::new(0.0, 0.0, -world_gravity);
        let rotation = rotation_onto(&measured, &gravity);
        Some(Level {
            rotation,
            gravity,
            specific_force: -rotation.transpose() * gravity,
        })
    }
}

/// ms: a scan's latest point, the last one counting first.
fn latest_ms(points: &[SurfacePoint]) -> f32 {
    let Some(last) = points.last() else {
        return 0.0;
    };
    points.iter().fold(
        last.time_ms,
        |m, p| if p.time_ms > m { p.time_ms } else { m },
    )
}

/// The rotation turning `from` onto `onto`'s direction, about their common normal.
fn rotation_onto(from: &Vector3<f64>, onto: &Vector3<f64>) -> Matrix3<f64> {
    let g = onto;
    let cross = Matrix3::new(0.0, g[2], -g[1], -g[2], 0.0, g[0], g[1], -g[0], 0.0);
    let normal = cross * from;
    let sine = normal.norm() / from.norm() / g.norm();
    let cosine = g.dot(from) / g.norm() / from.norm();
    if sine < 1e-6 {
        return if cosine > 1e-6 {
            Matrix3::identity()
        } else {
            -Matrix3::identity()
        };
    }
    let axis_angle = normal / normal.norm() * cosine.acos();
    exp_map(axis_angle[0], axis_angle[1], axis_angle[2])
}

/// Rodrigues' rotation for the axis-angle vector (v1, v2, v3); identity below 1e-5 rad.
fn exp_map(v1: f64, v2: f64, v3: f64) -> Matrix3<f64> {
    let angle = (v1 * v1 + v2 * v2 + v3 * v3).sqrt();
    if angle <= 0.00001 {
        return Matrix3::identity();
    }
    let (x, y, z) = (v1 / angle, v2 / angle, v3 / angle);
    let k = Matrix3::new(0.0, -z, y, z, 0.0, -x, -y, x, 0.0);
    let (sin, cos) = (angle.sin(), angle.cos());
    let scaled = (1.0 - cos) * k;
    let mut rotation = Matrix3::identity();
    for i in 0..3 {
        for j in 0..3 {
            let kk = scaled[(i, 0)] * k[(0, j)]
                + scaled[(i, 1)] * k[(1, j)]
                + scaled[(i, 2)] * k[(2, j)];
            rotation[(i, j)] = rotation[(i, j)] + sin * k[(i, j)] + kk;
        }
    }
    rotation
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn levelling_turns_the_mean_specific_force_onto_up() {
        let tilted = Vector3::new(0.3, -0.5, 0.8).normalize();
        let mut sync = ScanSync::new(true);
        let point = SurfacePoint {
            position: [1.0, 0.0, 0.0],
            reflectivity: 0.0,
            time_ms: 99.0,
        };
        let mut level = None;
        for scan in 0..30u64 {
            for i in 0..20 {
                let t = scan as f64 * 0.1 + i as f64 * 0.005;
                sync.push_imu(t, Vector3::zeros(), tilted);
            }
            sync.push_scan(0, scan * 100_000_000, vec![point]);
            while let Some(synced) = sync.next_scan() {
                level = level.or(synced.level);
            }
        }
        let level = level.expect("levelled");
        let up = level.rotation * tilted;
        assert!((up - Vector3::z()).norm() < 1e-12, "{up}");
        assert_eq!(level.gravity, Vector3::new(0.0, 0.0, -LevelConfig::default().gravity));
    }

    #[test]
    fn a_second_lidars_overlapping_scan_is_merged_in_time() {
        let at = |time_ms: f32| SurfacePoint {
            position: [1.0, 0.0, 0.0],
            reflectivity: 0.0,
            time_ms,
        };
        let mut sync = ScanSync::new(false);
        // The first lidar sweeps 0..90 ms; the second, starting 50 ms in, 0..50 ms of its own.
        sync.push_scan(0, 1_000_000_000, vec![at(0.0), at(90.0)]);
        sync.push_scan(1, 1_050_000_000, vec![at(0.0), at(50.0)]);
        sync.push_scan(0, 1_100_000_000, vec![at(0.0), at(90.0)]);
        let scan = sync.next_scan().expect("ready without an IMU");
        assert_eq!(scan.begin, 1.0);
        let times: Vec<(usize, Vec<f32>)> = scan
            .parts
            .iter()
            .map(|(l, p)| (*l, p.iter().map(|p| p.time_ms).collect()))
            .collect();
        // The second lidar's point past the first's end (100 ms) waits for the next scan.
        assert_eq!(times, vec![(0, vec![0.0, 90.0]), (1, vec![50.0])]);
        let rest = sync.next_scan().expect("the second lidar's remainder");
        assert_eq!((rest.begin, rest.parts.len()), (1.05, 1));
        assert_eq!(rest.parts[0].1.iter().map(|p| p.time_ms).collect::<Vec<_>>(), vec![50.0]);
        // The first lidar's next scan began as the remainder ended: nothing left to merge in.
        assert_eq!(sync.next_scan().expect("next").parts.len(), 1);
    }

    #[test]
    fn overlapping_lidars_never_hand_over_a_point_past_the_scan_end() {
        let at = |time_ms: f32| SurfacePoint {
            position: [1.0, 0.0, 0.0],
            reflectivity: 0.0,
            time_ms,
        };
        let sweep = || (0..=100).map(|ms| at(ms as f32)).collect::<Vec<_>>();
        let mut sync = ScanSync::new(false);
        // Two 100 ms lidars, the second 5 ms behind the first, as the M20's Airys run.
        for k in 0..6u64 {
            sync.push_scan(0, 1_000_000_000 + k * 100_000_000, sweep());
            sync.push_scan(1, 1_005_000_000 + k * 100_000_000, sweep());
        }
        let (mut previous_end, mut points) = (0.0f64, 0usize);
        while let Some(scan) = sync.next_scan() {
            for (_, part) in &scan.parts {
                for p in part {
                    let t = scan.begin + p.time_ms as f64 / 1000.0;
                    assert!(t <= scan.end + 1e-6 && t >= previous_end - 1e-6, "{t} outside {previous_end}..{}", scan.end);
                }
                points += part.len();
            }
            previous_end = scan.end;
        }
        assert_eq!(points, 12 * 101, "every point handed over once");
    }

    #[test]
    fn header_and_ros_seconds_round_to_the_nanosecond() {
        assert_eq!(header_seconds(1_500_000_001), 1.0 + 500_000_001.0 * 1e-9);
        assert_eq!(ros_seconds(2.000_000_000_4), 2.0);
    }
}
