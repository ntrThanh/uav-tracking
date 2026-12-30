//! Two-way counting of tracks that cross a line segment.
//!
//! A track's side changes only once it is `margin` pixels clear of the line, so a box that jitters on the line is
//! not counted again and again. The path must also pass through the segment itself, not its extension. Each track
//! counts at most once per direction.

use std::collections::HashMap;

#[derive(Clone, Copy)]
pub struct Line {
    pub a: (f64, f64),
    pub b: (f64, f64),
}

impl Line {
    /// Signed distance in pixels. Positive is the side that direction 1 leads to.
    fn distance(&self, p: (f64, f64)) -> f64 {
        let (dx, dy) = (self.b.0 - self.a.0, self.b.1 - self.a.1);
        (dx * (p.1 - self.a.1) - dy * (p.0 - self.a.0)) / dx.hypot(dy)
    }

    /// True when the move p -> q passes through the segment. A point exactly on the line belongs to the positive
    /// side, so two consecutive moves through it cannot both, or neither, be seen as the crossing.
    fn crossed_by(&self, p: (f64, f64), q: (f64, f64)) -> bool {
        let (d0, d1) = (self.distance(p), self.distance(q));
        if (d0 >= 0.0) == (d1 >= 0.0) {
            return false;
        }
        let t = d0 / (d0 - d1);
        let hit = (p.0 + t * (q.0 - p.0), p.1 + t * (q.1 - p.1));
        let (dx, dy) = (self.b.0 - self.a.0, self.b.1 - self.a.1);
        let along = ((hit.0 - self.a.0) * dx + (hit.1 - self.a.1) * dy) / (dx * dx + dy * dy);
        (0.0..=1.0).contains(&along)
    }
}

struct TrackState {
    last: (f64, f64),
    side: Option<bool>,
    through_segment: bool,
    counted: [bool; 2],
}

pub struct Counter {
    line: Line,
    tracks: HashMap<i64, TrackState>,
}

impl Counter {
    pub fn new(line: Line) -> Result<Self, String> {
        let values = [line.a.0, line.a.1, line.b.0, line.b.1];
        let length = (line.b.0 - line.a.0).hypot(line.b.1 - line.a.1);
        if !values.iter().all(|v| v.is_finite()) || length < 1.0 {
            return Err("The counting line is too short".into());
        }
        Ok(Self { line, tracks: HashMap::new() })
    }

    /// Feed the road contact point (bottom center) of one box. Returns the direction, 1 or 2, when it is counted.
    pub fn update(&mut self, id: i64, bbox: [f64; 4]) -> Option<u8> {
        let point = ((bbox[0] + bbox[2]) / 2.0, bbox[3]);
        let margin = (0.05 * (bbox[3] - bbox[1])).max(2.0);
        let distance = self.line.distance(point);
        let clear = (distance.abs() >= margin).then_some(distance >= 0.0);
        let Some(track) = self.tracks.get_mut(&id) else {
            let state = TrackState { last: point, side: clear, through_segment: false, counted: [false; 2] };
            self.tracks.insert(id, state);
            return None;
        };
        let last = std::mem::replace(&mut track.last, point);
        if (self.line.distance(last) >= 0.0) != (distance >= 0.0) {
            track.through_segment = self.line.crossed_by(last, point);
        }
        let side = clear?;
        let previous = track.side.replace(side);
        if previous.is_none() || previous == Some(side) {
            return None;
        }
        let direction = usize::from(!side);
        if !track.through_segment || std::mem::replace(&mut track.counted[direction], true) {
            return None;
        }
        Some(direction as u8 + 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(points: &[(f64, f64)]) -> Vec<u8> {
        let mut counter = Counter::new(Line { a: (0.0, 100.0), b: (200.0, 100.0) }).unwrap();
        points.iter().filter_map(|&(x, y)| counter.update(1, [x - 10.0, y - 20.0, x + 10.0, y])).collect()
    }

    #[test]
    fn counts_each_direction() {
        assert_eq!(run(&[(50.0, 80.0), (50.0, 95.0), (50.0, 110.0)]), [1]);
        assert_eq!(run(&[(50.0, 120.0), (50.0, 80.0)]), [2]);
        assert_eq!(run(&[(50.0, 80.0), (50.0, 100.0), (50.0, 120.0)]), [1], "point exactly on the line");
    }

    #[test]
    fn jitter_counts_once() {
        assert_eq!(run(&[(50.0, 80.0), (50.0, 99.5), (50.0, 100.5), (50.0, 99.0), (50.0, 101.0), (50.0, 130.0)]), [1]);
        assert!(run(&[(50.0, 80.0), (50.0, 100.5), (50.0, 99.5), (50.0, 80.0)]).is_empty(), "touched and went back");
    }

    #[test]
    fn once_per_direction_even_when_turning_back() {
        assert_eq!(run(&[(50.0, 80.0), (50.0, 120.0), (50.0, 80.0), (50.0, 120.0)]), [1, 2]);
    }

    #[test]
    fn passing_beside_the_segment_is_ignored() {
        assert!(run(&[(300.0, 80.0), (300.0, 120.0)]).is_empty());
        assert!(run(&[(300.0, 80.0), (300.0, 120.0), (50.0, 120.0)]).is_empty());
    }

    #[test]
    fn a_track_that_appears_on_the_line_is_not_counted() {
        assert!(run(&[(50.0, 100.0), (50.0, 130.0)]).is_empty());
    }

    #[test]
    fn rejects_a_degenerate_line() {
        assert!(Counter::new(Line { a: (5.0, 5.0), b: (5.0, 5.0) }).is_err());
    }
}
