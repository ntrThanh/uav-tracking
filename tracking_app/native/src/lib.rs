//! Native part of the traffic app: line counting, flow statistics, CSV/MOT/JSON exports and MP4 encoding.

mod color;
mod counter;
mod export;
mod video;

use std::collections::HashMap;
use std::fs::File;

use numpy::{PyReadonlyArray3, PyUntypedArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use counter::{Counter, Line};
use export::{Cell, Crossing, Flow, Row, Trajectories};

type Points = (f64, f64, f64, f64);

fn make_counter((x1, y1, x2, y2): Points) -> PyResult<Counter> {
    Counter::new(Line { a: (x1, y1), b: (x2, y2) }).map_err(PyValueError::new_err)
}

fn finished() -> PyErr {
    PyRuntimeError::new_err("Already finished")
}

/// Live two-way counter for one line, in pixels.
#[pyclass(name = "LineCounter")]
struct PyLineCounter(Counter);

#[pymethods]
impl PyLineCounter {
    #[new]
    fn new(line: Points) -> PyResult<Self> {
        make_counter(line).map(Self)
    }

    /// Returns 1 or 2 when this box makes the track cross the line, otherwise 0.
    fn update(&mut self, track_id: i64, bbox: [f64; 4]) -> u8 {
        self.0.update(track_id, bbox).unwrap_or(0)
    }
}

#[pyclass(name = "Flow")]
struct PyFlow(Option<Flow>);

#[pymethods]
impl PyFlow {
    #[new]
    #[pyo3(signature = (classes, line=None, origin=0.0, bin_s=1.0, csv_path=None, mot_path=None, class_ids=HashMap::new()))]
    fn new(classes: Vec<String>, line: Option<Points>, origin: f64, bin_s: f64, csv_path: Option<&str>,
           mot_path: Option<&str>, class_ids: HashMap<String, i64>) -> PyResult<Self> {
        if !(bin_s.is_finite() && bin_s > 0.0) {
            return Err(PyValueError::new_err("bin_s must be positive"));
        }
        let counter = line.map(make_counter).transpose()?;
        let csv = csv_path.map(File::create).transpose()?;
        let mot = mot_path.map(File::create).transpose()?.map(|file| (file, class_ids));
        Ok(Self(Some(Flow::new(classes, counter, origin, bin_s, csv, mot)?)))
    }

    /// Rows in frame order.
    fn push(&mut self, rows: Vec<Row>) -> PyResult<()> {
        let flow = self.0.as_mut().ok_or_else(finished)?;
        rows.into_iter().try_for_each(|row| flow.push(row)).map_err(Into::into)
    }

    /// (totals per class, bins, crossings). Bins are empty when a CSV was written instead.
    #[allow(clippy::type_complexity)]
    fn finish(&mut self) -> PyResult<(Vec<(String, u32, u32, u32)>, Vec<(f64, Vec<Cell>)>, Vec<Crossing>)> {
        let mut flow = self.0.take().ok_or_else(finished)?;
        let totals = flow.finish()?;
        Ok((totals, flow.bins, flow.crossings))
    }
}

#[pyclass(name = "TrajectoryJson")]
struct PyTrajectories(Option<Trajectories>);

#[pymethods]
impl PyTrajectories {
    #[new]
    fn new(path: &str, header: &str, plates: HashMap<i64, String>, origin: f64) -> PyResult<Self> {
        Ok(Self(Some(Trajectories::new(File::create(path)?, header, plates, origin)?)))
    }

    /// Rows in track order, then frame order.
    fn push(&mut self, rows: Vec<Row>) -> PyResult<()> {
        let out = self.0.as_mut().ok_or_else(finished)?;
        rows.into_iter().try_for_each(|row| out.push(row)).map_err(Into::into)
    }

    fn finish(&mut self) -> PyResult<()> {
        Ok(self.0.take().ok_or_else(finished)?.finish()?)
    }
}

#[pyclass(name = "VideoWriter")]
struct PyVideoWriter(Option<video::Video>);

#[pymethods]
impl PyVideoWriter {
    /// `qp` is the H.264 quantizer: higher makes smaller, blurrier files.
    #[new]
    #[pyo3(signature = (path, width, height, fps, qp=29))]
    fn new(path: &str, width: usize, height: usize, fps: f64, qp: u8) -> PyResult<Self> {
        video::Video::create(path, width, height, fps, qp).map(|v| Self(Some(v)))
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))
    }

    /// BGR uint8 frame. Encoding releases the GIL, so inference and the window keep running.
    fn write(&mut self, py: Python<'_>, frame: PyReadonlyArray3<'_, u8>, time_s: f64) -> PyResult<()> {
        let video = self.0.as_mut().ok_or_else(finished)?;
        if frame.shape() != [video.source_size().1, video.source_size().0, 3] {
            return Err(PyValueError::new_err("The frame size changed"));
        }
        let pixels = frame.as_slice().map_err(|error| PyValueError::new_err(error.to_string()))?;
        py.detach(|| video.write(pixels, time_s)).map_err(|error| PyRuntimeError::new_err(error.to_string()))
    }

    fn finish(&mut self, py: Python<'_>) -> PyResult<()> {
        let video = self.0.take().ok_or_else(finished)?;
        py.detach(|| video.finish()).map_err(|error| PyRuntimeError::new_err(error.to_string()))
    }
}

#[pymodule]
fn traffic_core(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyLineCounter>()?;
    module.add_class::<PyFlow>()?;
    module.add_class::<PyTrajectories>()?;
    module.add_class::<PyVideoWriter>()
}
