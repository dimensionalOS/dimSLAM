// Copyright 2026 Dimensional Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Scans grouped the way Point-LIO groups them, and the filter levelled the way it levels. A scan
// is taken once the IMUs have reached its last point; until enough samples have been seen, the
// running mean of every IMU's specific force (in the body frame) is the stationary one, and the
// body is turned so it points against gravity.

use std::collections::VecDeque;

use nalgebra::{Matrix3, Vector3};

use super::scan_points::SurfacePoint;
use crate::log::WaitBound;

/// How the filter is levelled from its IMUs.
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

/// What levelling decides: the body's world rotation, the world's gravity and the specific
/// force the body then reads at rest.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Level {
    pub rotation: Matrix3<f64>,
    pub gravity: Vector3<f64>,
    pub specific_force: Vector3<f64>,
}

/// The running mean of the IMUs' specific force at rest, each sample turned into the body frame, counted as
/// Point-LIO counts it: every sample handed over so far is recounted at each try.
#[derive(Clone, Debug)]
pub struct Leveller {
    config: LevelConfig,
    /// Samples (s, gyro, accel) not yet handed over.
    waiting: VecDeque<(f64, Vector3<f64>, Vector3<f64>)>,
    batch: Vec<(Vector3<f64>, Vector3<f64>)>,
    mean_accel: Vector3<f64>,
    counted: u64,
    started: bool,
    pub levelled: bool,
}

impl Leveller {
    pub fn new(config: LevelConfig) -> Self {
        Self {
            config,
            waiting: VecDeque::new(),
            batch: Vec::new(),
            mean_accel: Vector3::zeros(),
            counted: 0,
            started: false,
            levelled: false,
        }
    }

    /// One sample in the body frame (s, rad/s, the accelerometer's unit).
    pub fn push(&mut self, stamp: f64, gyro: Vector3<f64>, accel: Vector3<f64>) {
        if !self.levelled {
            self.waiting.push_back((stamp, gyro, accel));
        }
    }

    /// Hands over every sample up to `until` (s): the level once the mean has counted past `samples`.
    pub fn level(&mut self, until: f64) -> Option<Level> {
        if self.levelled {
            return None;
        }
        while let Some((_, gyro, accel)) = self.waiting.pop_front_if(|(stamp, _, _)| *stamp <= until) {
            self.batch.push((gyro, accel));
        }
        let &(_, first) = self.batch.first()?;
        let limit = self.config.gyro_limit;
        if limit > 0.0 && self.batch.iter().any(|(gyro, _)| gyro.norm() > limit) {
            // the body turned: start again from the samples that follow
            self.batch.clear();
            self.started = false;
            return None;
        }
        if !self.started {
            self.started = true;
            self.counted = 1;
            self.mean_accel = first;
        }
        for (_, accel) in &self.batch {
            self.mean_accel += (accel - self.mean_accel) / self.counted as f64;
            self.counted += 1;
        }
        if self.counted <= u64::from(self.config.samples) {
            return None;
        }
        self.levelled = true;
        (self.waiting, self.batch) = (VecDeque::new(), Vec::new());
        let world_gravity = self.config.gravity;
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

/// A scan merged with every other lidar's scan that began before it ended: each lidar's
/// points, timed from `begin`.
#[derive(Clone, Debug)]
pub struct SyncedScan {
    pub begin: f64,
    pub end: f64,
    pub parts: Vec<(usize, Vec<SurfacePoint>)>,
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
    pub wait: WaitBound,
    /// The scan at the head of `scans`, with its end, once taken up.
    taken: Option<f64>,
}

impl ScanSync {
    /// Per lidar, how many of its own scan periods it may run quiet before the others go on
    /// without it.
    pub fn new(max_wait_periods: impl IntoIterator<Item = f64>, wait: WaitBound) -> Self {
        let timing: Vec<LidarTiming> = max_wait_periods
            .into_iter()
            .map(|max_wait_periods| LidarTiming { max_wait_periods, ..LidarTiming::default() })
            .collect();
        Self {
            scans: vec![VecDeque::new(); timing.len()],
            timing,
            wait,
            taken: None,
        }
    }

    /// `start_ns` the scan's stamp; a lidar's scans older than its newest are dropped, and so
    /// is every scan over the wait bound behind the newest.
    pub fn push_scan(&mut self, lidar: usize, start_ns: u64, points: Vec<SurfacePoint>) {
        let stamp = ros_seconds(start_ns as f64 / 1e9);
        let (Some(timing), Some(queue)) = (self.timing.get_mut(lidar), self.scans.get_mut(lidar)) else {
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
        queue.push_back((stamp, points));
        let newest = self.timing.iter().map(|t| t.newest_begin).fold(f64::NEG_INFINITY, f64::max);
        for queue in &mut self.scans {
            if self.wait.trim(queue, |(begin, _)| *begin, newest, "lidar scans", || "the IMUs or another lidar".into()) {
                self.taken = None;
            }
        }
    }

    /// s: the shortest mean period among the lidars that have sent two scans or more.
    pub fn sweep_period(&self) -> Option<f64> {
        self.timing
            .iter()
            .filter(|timing| timing.scans >= 2 && timing.mean_period > 0.0)
            .map(|timing| timing.mean_period)
            .reduce(f64::min)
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

    /// The next scan ending by `until` (s, as far as the IMUs reach), if any.
    pub fn next_scan(&mut self, until: f64) -> Option<SyncedScan> {
        let lead = self.head()?;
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
        if until < end {
            return None;
        }
        let newest_scan_begin = self
            .timing
            .iter()
            .map(|t| t.newest_begin)
            .fold(f64::NEG_INFINITY, f64::max);
        // Another lidar may still deliver a scan that began before this one ended.
        let waiting = self.timing.iter().enumerate().any(|(l, timing)| {
            l != lead
                && timing.scans >= 2
                && timing.newest_begin + timing.mean_period < end
                && !timing.overdue(newest_scan_begin)
        });
        if waiting {
            return None;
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
        Some(SyncedScan { begin, end, parts })
    }
}

/// ms: a scan's latest point, the last one counting first.
pub fn latest_ms(points: &[SurfacePoint]) -> f32 {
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
        let mut leveller = Leveller::new(LevelConfig::default());
        let level = (0..30)
            .find_map(|scan| {
                (0..20).for_each(|i| leveller.push(scan as f64 * 0.1 + i as f64 * 0.005, Vector3::zeros(), tilted));
                leveller.level(scan as f64 * 0.1 + 0.099)
            })
            .expect("levelled");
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
        let mut sync = ScanSync::new([2.0; 2], WaitBound::default());
        // The first lidar sweeps 0..90 ms; the second, starting 50 ms in, 0..50 ms of its own.
        sync.push_scan(0, 1_000_000_000, vec![at(0.0), at(90.0)]);
        sync.push_scan(1, 1_050_000_000, vec![at(0.0), at(50.0)]);
        sync.push_scan(0, 1_100_000_000, vec![at(0.0), at(90.0)]);
        let scan = sync.next_scan(f64::INFINITY).expect("ready without an IMU");
        assert_eq!(scan.begin, 1.0);
        let times: Vec<(usize, Vec<f32>)> = scan
            .parts
            .iter()
            .map(|(l, p)| (*l, p.iter().map(|p| p.time_ms).collect()))
            .collect();
        // The second lidar's point past the first's end (100 ms) waits for the next scan.
        assert_eq!(times, vec![(0, vec![0.0, 90.0]), (1, vec![50.0])]);
        let rest = sync.next_scan(f64::INFINITY).expect("the second lidar's remainder");
        assert_eq!((rest.begin, rest.parts.len()), (1.05, 1));
        assert_eq!(rest.parts[0].1.iter().map(|p| p.time_ms).collect::<Vec<_>>(), vec![50.0]);
        // The first lidar's next scan began as the remainder ended: nothing left to merge in.
        assert_eq!(sync.next_scan(f64::INFINITY).expect("next").parts.len(), 1);
    }

    #[test]
    fn overlapping_lidars_never_hand_over_a_point_past_the_scan_end() {
        let at = |time_ms: f32| SurfacePoint {
            position: [1.0, 0.0, 0.0],
            reflectivity: 0.0,
            time_ms,
        };
        let sweep = || (0..=100).map(|ms| at(ms as f32)).collect::<Vec<_>>();
        let mut sync = ScanSync::new([2.0; 2], WaitBound::default());
        // Two 100 ms lidars, the second 5 ms behind the first, as the M20's Airys run.
        for k in 0..6u64 {
            sync.push_scan(0, 1_000_000_000 + k * 100_000_000, sweep());
            sync.push_scan(1, 1_005_000_000 + k * 100_000_000, sweep());
        }
        let (mut previous_end, mut points) = (0.0f64, 0usize);
        while let Some(scan) = sync.next_scan(f64::INFINITY) {
            for (_, part) in &scan.parts {
                for p in part {
                    let t = scan.begin + p.time_ms as f64 / 1000.0;
                    assert!(t <= scan.end + 1e-6 && t >= previous_end - 1e-6, "{t} outside {previous_end}..{}", scan.end);
                }
                points += part.len();
            }
            previous_end = scan.end;
        }
        // every point handed over once, but the second lidar's last 5 ms, which wait for the first lidar's next scan
        assert_eq!(points, 12 * 101 - 5);
    }

    #[test]
    fn header_and_ros_seconds_round_to_the_nanosecond() {
        assert_eq!(header_seconds(1_500_000_001), 1.0 + 500_000_001.0 * 1e-9);
        assert_eq!(ros_seconds(2.000_000_000_4), 2.0);
    }
}
