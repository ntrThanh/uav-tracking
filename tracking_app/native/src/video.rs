//! H.264 MP4 writer. OpenH264 is compiled in, so the files play in browsers and on Windows without extra codecs.

use std::error::Error;
use std::fs::File;
use std::io::BufWriter;

use bytes::Bytes;
use mp4::{AvcConfig, Mp4Config, Mp4Sample, Mp4Writer};
use openh264::encoder::{Encoder, EncoderConfig, FrameRate, IntraFramePeriod, QpRange, RateControlMode, VuiConfig};
use openh264::formats::YUVSlices;
use openh264::OpenH264API;

use crate::color::bgr_to_yuv;

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;
const TIMESCALE: f64 = 90_000.0;

pub struct Video {
    encoder: Encoder,
    mp4: Mp4Writer<BufWriter<File>>,
    planes: [Vec<u8>; 3],
    source: (usize, usize),
    size: (usize, usize),
    fps: f64,
    has_track: bool,
    pending: Option<(u64, bool, Bytes)>,
}

/// Split an Annex B stream into NAL units without their start codes.
fn nal_units(stream: &[u8]) -> Vec<&[u8]> {
    let mut starts = Vec::new();
    let mut i = 0;
    while i + 3 <= stream.len() {
        if stream[i..i + 3] == [0, 0, 1] {
            starts.push(i);
            i += 3;
        } else {
            i += 1;
        }
    }
    let mut units = Vec::new();
    for (n, &start) in starts.iter().enumerate() {
        let mut end = starts.get(n + 1).copied().unwrap_or(stream.len());
        // Zero bytes before the next start code are padding, never NAL data.
        while end > start + 3 && stream[end - 1] == 0 {
            end -= 1;
        }
        if end > start + 3 {
            units.push(&stream[start + 3..end]);
        }
    }
    units
}

impl Video {
    pub fn create(path: &str, width: usize, height: usize, fps: f64, qp: u8) -> Result<Self> {
        let size = (width & !1, height & !1);
        if size.0 < 16 || size.1 < 16 || width > 65_535 || height > 65_535 || qp > 51 || !(fps.is_finite() && fps > 0.0) {
            return Err(format!("Unsupported video size {width}x{height} at {fps} fps").into());
        }
        let config = EncoderConfig::new()
            .max_frame_rate(FrameRate::from_hz(fps as f32))
            // Constant quality: files have no bandwidth limit, and rate control blurs busy scenes.
            .rate_control_mode(RateControlMode::Off)
            .qp(QpRange::new(qp, qp))
            .skip_frames(false)
            .vui(VuiConfig::bt601())
            .intra_frame_period(IntraFramePeriod::from_num_frames((fps * 2.0).round().max(1.0) as u32));
        let encoder = Encoder::with_api_config(OpenH264API::from_source(), config)?;
        let brands = ["isom", "iso2", "avc1", "mp41"];
        let mp4 = Mp4Writer::write_start(BufWriter::new(File::create(path)?), &Mp4Config {
            major_brand: "isom".parse()?,
            minor_version: 512,
            compatible_brands: brands.iter().map(|b| b.parse()).collect::<std::result::Result<_, _>>()?,
            timescale: 1000,
        })?;
        let quarter = size.0 * size.1 / 4;
        let planes = [vec![0; quarter * 4], vec![0; quarter], vec![0; quarter]];
        Ok(Self { encoder, mp4, planes, source: (width, height),
                  size, fps, has_track: false, pending: None })
    }

    pub fn source_size(&self) -> (usize, usize) {
        self.source
    }

    /// Write one BGR frame shown from `time_s`, which must increase.
    pub fn write(&mut self, bgr: &[u8], time_s: f64) -> Result<()> {
        let ((sw, sh), (w, h)) = (self.source, self.size);
        if bgr.len() != sw * sh * 3 {
            return Err(format!("Expected a {sw}x{sh} BGR frame").into());
        }
        // H.264 4:2:0 needs even sizes, so an odd last column or row is dropped.
        let [y, u, v] = &mut self.planes;
        bgr_to_yuv(bgr, sw * 3, w, h, y, u, v);
        let yuv = YUVSlices::new((y, u, v), (w, h), (w, w / 2, w / 2));
        let stream = self.encoder.encode(&yuv)?.to_vec();

        let (mut sps, mut pps, mut keyframe) = (Vec::new(), Vec::new(), false);
        let mut sample = Vec::with_capacity(stream.len() + 16);
        for unit in nal_units(&stream) {
            match unit[0] & 0x1f {
                7 => sps = unit.to_vec(),
                8 => pps = unit.to_vec(),
                kind => {
                    keyframe |= kind == 5;
                    sample.extend_from_slice(&(unit.len() as u32).to_be_bytes());
                    sample.extend_from_slice(unit);
                }
            }
        }
        if sample.is_empty() {
            return Ok(());
        }
        if !self.has_track {
            if sps.is_empty() || pps.is_empty() {
                return Err("The encoder returned no stream header".into());
            }
            let avc = AvcConfig { width: w as u16, height: h as u16, seq_param_set: sps, pic_param_set: pps };
            let mut track = mp4::TrackConfig::from(avc);
            track.timescale = TIMESCALE as u32;
            self.mp4.add_track(&track)?;
            self.has_track = true;
        }
        let mut start = (time_s.max(0.0) * TIMESCALE).round() as u64;
        if let Some(previous) = &self.pending {
            start = start.max(previous.0 + 1);
        }
        self.flush(Some(start))?;
        self.pending = Some((start, keyframe, Bytes::from(sample)));
        Ok(())
    }

    /// A sample's duration is known only when the next one arrives.
    fn flush(&mut self, next: Option<u64>) -> Result<()> {
        if let Some((start_time, is_sync, bytes)) = self.pending.take() {
            let duration = next.map_or((TIMESCALE / self.fps).round() as u64, |next| next - start_time);
            let duration = duration.min(u64::from(u32::MAX)) as u32;
            self.mp4.write_sample(1, &Mp4Sample { start_time, duration, rendering_offset: 0, is_sync, bytes })?;
        }
        Ok(())
    }

    pub fn finish(mut self) -> Result<()> {
        if !self.has_track {
            return Err("The video has no frames".into());
        }
        self.flush(None)?;
        self.mp4.write_end()?;
        self.mp4.into_writer().into_inner().map_err(|error| error.into_error())?.sync_all()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::nal_units;

    #[test]
    fn splits_both_start_code_lengths() {
        let stream = [0, 0, 0, 1, 0x67, 9, 0, 0, 1, 0x68, 7, 0, 0, 0, 1, 0x65, 1, 0, 2];
        assert_eq!(nal_units(&stream), [&[0x67, 9][..], &[0x68, 7], &[0x65, 1, 0, 2]]);
    }
}
