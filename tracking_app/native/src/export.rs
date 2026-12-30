//! Streaming statistics and text exports. Rows arrive in chunks, so memory does not grow with the session length.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufWriter, Result, Write};

use crate::counter::Counter;

/// frame, time (s), track, x1, y1, x2, y2, class, confidence
pub type Row = (i64, f64, i64, f64, f64, f64, f64, String, f64);
/// vehicles, direction 1, direction 2
pub type Cell = (u32, u32, u32);
/// frame, time (s), track, class, direction
pub type Crossing = (i64, f64, i64, String, u8);

/// Rows in frame order -> time bins, totals, crossings, and optionally the CSV and MOT files.
pub struct Flow {
    classes: Vec<String>,
    counter: Option<Counter>,
    origin: f64,
    bin_s: f64,
    csv: Option<BufWriter<File>>,
    mot: Option<(BufWriter<File>, HashMap<String, i64>)>,
    current: u64,
    cells: Vec<Cell>,
    in_bin: HashSet<i64>,
    running: Vec<(u32, u32)>,
    votes: HashMap<i64, Vec<u32>>,
    pub bins: Vec<(f64, Vec<Cell>)>,
    pub crossings: Vec<Crossing>,
}

impl Flow {
    pub fn new(classes: Vec<String>, counter: Option<Counter>, origin: f64, bin_s: f64, csv: Option<File>,
               mot: Option<(File, HashMap<String, i64>)>) -> Result<Self> {
        let n = classes.len();
        let mut csv = csv.map(BufWriter::new);
        if let Some(out) = &mut csv {
            writeln!(out, "time_s,class,vehicles,direction_1,direction_2,total_1,total_2")?;
        }
        Ok(Self {
            classes, counter, origin, bin_s, csv,
            mot: mot.map(|(file, ids)| (BufWriter::new(file), ids)),
            current: 0, cells: vec![(0, 0, 0); n], in_bin: HashSet::new(), running: vec![(0, 0); n],
            votes: HashMap::new(), bins: Vec::new(), crossings: Vec::new(),
        })
    }

    pub fn push(&mut self, (frame, time, id, x1, y1, x2, y2, class, confidence): Row) -> Result<()> {
        if let Some((out, ids)) = &mut self.mot {
            // MOTChallenge frames start at 1.
            writeln!(out, "{},{id},{x1:.2},{y1:.2},{:.2},{:.2},{confidence:.4},{},-1,-1",
                     frame + 1, x2 - x1, y2 - y1, ids.get(&class).copied().unwrap_or(-1))?;
        }
        let time = (time - self.origin).max(0.0);
        let bin = (time / self.bin_s + 1e-9) as u64;
        while self.current < bin {
            self.close_bin()?;
        }
        let index = match self.classes.iter().position(|name| *name == class) {
            Some(index) => index,
            None => {
                self.classes.push(class.clone());
                self.cells.push((0, 0, 0));
                self.running.push((0, 0));
                self.classes.len() - 1
            }
        };
        if self.in_bin.insert(id) {
            self.cells[index].0 += 1;
        }
        let votes = self.votes.entry(id).or_default();
        votes.resize(self.classes.len().max(votes.len()), 0);
        votes[index] += 1;
        if let Some(direction) = self.counter.as_mut().and_then(|c| c.update(id, [x1, y1, x2, y2])) {
            if direction == 1 {
                self.cells[index].1 += 1;
                self.running[index].0 += 1;
            } else {
                self.cells[index].2 += 1;
                self.running[index].1 += 1;
            }
            self.crossings.push((frame, time, id, class, direction));
        }
        Ok(())
    }

    fn close_bin(&mut self) -> Result<()> {
        let start = self.current as f64 * self.bin_s;
        if let Some(out) = &mut self.csv {
            for ((class, cell), total) in self.classes.iter().zip(&self.cells).zip(&self.running) {
                writeln!(out, "{start},{class},{},{},{},{},{}", cell.0, cell.1, cell.2, total.0, total.1)?;
            }
        } else {
            self.bins.push((start, self.cells.clone()));
        }
        self.cells.fill((0, 0, 0));
        self.in_bin.clear();
        self.current += 1;
        Ok(())
    }

    /// Totals per class. A track belongs to the class it was seen as most often.
    pub fn finish(&mut self) -> Result<Vec<(String, u32, u32, u32)>> {
        if !self.votes.is_empty() {
            self.close_bin()?;
        }
        if let Some(out) = &mut self.csv {
            out.flush()?;
        }
        if let Some((out, _)) = &mut self.mot {
            out.flush()?;
        }
        let mut vehicles = vec![0u32; self.classes.len()];
        for votes in self.votes.values() {
            let best = votes.iter().enumerate().max_by_key(|&(i, &n)| (n, std::cmp::Reverse(i))).map_or(0, |(i, _)| i);
            vehicles[best] += 1;
        }
        Ok(self.classes.iter().cloned().zip(vehicles).zip(&self.running)
            .map(|((class, count), total)| (class, count, total.0, total.1)).collect())
    }
}

/// Rows in track order -> one JSON object per track.
pub struct Trajectories {
    out: BufWriter<File>,
    plates: HashMap<i64, String>,
    origin: f64,
    track: Option<i64>,
    first: bool,
    rows: Vec<Row>,
}

impl Trajectories {
    /// `header` is a JSON object; its fields are written before "tracks".
    pub fn new(file: File, header: &str, plates: HashMap<i64, String>, origin: f64) -> Result<Self> {
        let mut out = BufWriter::new(file);
        let inner = header.trim().strip_suffix('}').unwrap_or("{").trim_end();
        write!(out, "{inner}{}\"tracks\":[", if inner.ends_with('{') { "" } else { "," })?;
        Ok(Self { out, plates, origin, track: None, first: true, rows: Vec::new() })
    }

    pub fn push(&mut self, row: Row) -> Result<()> {
        if self.track != Some(row.2) {
            self.close_track()?;
            self.track = Some(row.2);
        }
        self.rows.push(row);
        Ok(())
    }

    fn close_track(&mut self) -> Result<()> {
        let (Some(id), Some(last)) = (self.track, self.rows.last()) else { return Ok(()) };
        let mut votes: Vec<(&str, u32)> = Vec::new();
        for row in &self.rows {
            match votes.iter_mut().find(|(name, _)| *name == row.7) {
                Some(vote) => vote.1 += 1,
                None => votes.push((&row.7, 1)),
            }
        }
        let class = votes.iter().rev().max_by_key(|vote| vote.1).map_or("", |vote| vote.0);
        let out = &mut self.out;
        let comma = if std::mem::take(&mut self.first) { "\n" } else { ",\n" };
        write!(out, "{comma}{{\"id\":{id},\"class\":{},\"plate\":{},\"first_seen_s\":{:.3},\"last_seen_s\":{:.3},",
               serde_json::to_string(class)?, serde_json::to_string(&self.plates.get(&id))?,
               self.rows[0].1 - self.origin, last.1 - self.origin)?;
        write!(out, "\"frames\":[")?;
        for (i, row) in self.rows.iter().enumerate() {
            write!(out, "{}{}", if i > 0 { "," } else { "" }, row.0)?;
        }
        write!(out, "],\"boxes\":[")?;
        for (i, row) in self.rows.iter().enumerate() {
            write!(out, "{}[{:.1},{:.1},{:.1},{:.1}]", if i > 0 { "," } else { "" },
                   row.3, row.4, row.5 - row.3, row.6 - row.4)?;
        }
        write!(out, "],\"centers\":[")?;
        for (i, row) in self.rows.iter().enumerate() {
            write!(out, "{}[{:.1},{:.1}]", if i > 0 { "," } else { "" }, (row.3 + row.5) / 2.0, (row.4 + row.6) / 2.0)?;
        }
        write!(out, "]}}")?;
        self.rows.clear();
        Ok(())
    }

    pub fn finish(&mut self) -> Result<()> {
        self.close_track()?;
        writeln!(self.out, "\n]}}")?;
        self.out.flush()
    }
}
