//! BGR to YUV 4:2:0, BT.601 limited range: what players assume, and what the stream header declares.

/// `width` and `height` must be even. `stride` is the source row length in bytes.
pub fn bgr_to_yuv(bgr: &[u8], stride: usize, width: usize, height: usize, y: &mut [u8], u: &mut [u8], v: &mut [u8]) {
    let rows = bgr.chunks(stride * 2).zip(y.chunks_exact_mut(width * 2))
        .zip(u.chunks_exact_mut(width / 2).zip(v.chunks_exact_mut(width / 2)));
    for ((source, luma), (u_row, v_row)) in rows.take(height / 2) {
        let (top, bottom) = source.split_at(stride);
        let (top, bottom) = (&top[..width * 3], &bottom[..width * 3]);
        let (luma_top, luma_bottom) = luma.split_at_mut(width);
        for (line, out) in [(top, luma_top), (bottom, luma_bottom)] {
            for (p, y) in line.chunks_exact(3).zip(out) {
                *y = ((25 * u32::from(p[0]) + 129 * u32::from(p[1]) + 66 * u32::from(p[2]) + 4224) >> 8) as u8;
            }
        }
        for (((a, b), u), v) in top.chunks_exact(6).zip(bottom.chunks_exact(6)).zip(u_row).zip(v_row) {
            let sum = |c: usize| i32::from(a[c]) + i32::from(a[c + 3]) + i32::from(b[c]) + i32::from(b[c + 3]);
            let (blue, green, red) = (sum(0), sum(1), sum(2));
            *u = ((112 * blue - 74 * green - 38 * red + 131_584) >> 10) as u8;
            *v = ((112 * red - 94 * green - 18 * blue + 131_584) >> 10) as u8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::bgr_to_yuv;

    fn convert(bgr: [u8; 3]) -> (u8, u8, u8) {
        let (mut y, mut u, mut v) = ([0; 4], [0; 1], [0; 1]);
        // One padding pixel per row checks that the stride is respected.
        let row: Vec<u8> = bgr.iter().chain(&bgr).copied().chain([255, 0, 255]).collect();
        bgr_to_yuv(&[row.clone(), row].concat(), 9, 2, 2, &mut y, &mut u, &mut v);
        assert!(y.iter().all(|value| *value == y[0]));
        (y[0], u[0], v[0])
    }

    #[test]
    fn matches_bt601_reference_values() {
        assert_eq!(convert([0, 0, 0]), (16, 128, 128));
        assert_eq!(convert([255, 255, 255]), (235, 128, 128));
        assert_eq!(convert([0, 0, 255]), (82, 90, 240));
        assert_eq!(convert([255, 0, 0]), (41, 240, 110));
    }
}
