//! Image decoding: JPEG/PNG via `image`, RAW via `rawloader` with a small demosaic,
//! plus EXIF DateTimeOriginal extraction for burst grouping.

use std::path::Path;

use anyhow::{Context, Result};
use image::RgbImage;

/// A decoded RGB image plus the capture timestamp (if known).
#[derive(Debug, Clone)]
pub struct Decoded {
    pub rgb: RgbImage,
    #[allow(dead_code)]
    pub datetime_original: Option<String>,
}

pub fn decode(path: &Path) -> Result<Decoded> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .unwrap_or_default();

    let datetime = read_datetime_original(path).ok().flatten();

    let img = if matches!(ext.as_str(), "jpg" | "jpeg" | "png") {
        let dynimg = image::open(path).with_context(|| format!("decode {}", path.display()))?;
        dynimg.to_rgb8()
    } else {
        decode_raw(path)?
    };

    Ok(Decoded {
        rgb: img,
        datetime_original: datetime,
    })
}

/// Read EXIF DateTimeOriginal as "YYYY:MM:DD HH:MM:SS" (ISO fallback).
fn read_datetime_original(path: &Path) -> Result<Option<String>> {
    let file = std::fs::File::open(path)?;
    let mut bufreader = std::io::BufReader::new(file);
    let exif_reader = exif::Reader::new();
    let exif = match exif_reader.read_from_container(&mut bufreader) {
        Ok(e) => e,
        Err(_) => return Ok(None),
    };
    if let Some(field) = exif.get_field(exif::Tag::DateTimeOriginal, exif::In::PRIMARY) {
        let v = field.display_value().to_string();
        return Ok(Some(normalize_datetime(&v)));
    }
    Ok(None)
}

fn normalize_datetime(s: &str) -> String {
    // EXIF: "YYYY:MM:DD HH:MM:SS"; ISO: "YYYY-MM-DDTHH:MM:SS"
    s.replace(['T'], " ")
        .split(|c: char| c == '+' || c == 'Z')
        .next()
        .unwrap_or(s)
        .replace('-', ":")
}

/// Decode a RAW file with rawloader and demosaic to RGB8.
fn decode_raw(path: &Path) -> Result<RgbImage> {
    let raw = rawloader::decode_file(path).with_context(|| format!("raw decode {}", path.display()))?;
    Ok(demosaic(&raw))
}

/// Minimal demosaic pipeline: black/white level, white balance,
/// XYZ->camera matrix inversion, bilinear CFA interpolation, gamma.
fn demosaic(raw: &rawloader::RawImage) -> RgbImage {
    let w = raw.width;
    let h = raw.height;

    // Black/white levels (blacklevels/whitelevels are in RGBE order; use max of RGB).
    let black = raw.blacklevels[0..3].iter().map(|&v| v as f32).fold(0.0f32, f32::max);
    let white = raw.whitelevels[0..3].iter().map(|&v| v as f32).fold(65535.0f32, f32::min).max(black + 1.0);
    let scale = 255.0 / (white - black);

    // Samples as f32 linear-ish values.
    let data: Vec<f32> = match &raw.data {
        rawloader::RawImageData::Integer(v) => v.iter().map(|&x| x as f32).collect(),
        rawloader::RawImageData::Float(v) => v.clone(),
    };

    // White balance multipliers (camera or identity defaults), RGBE order.
    let wb = raw.wb_coeffs;
    let (r_mul, g_mul, b_mul) = if wb[0] > 0.0 && wb[3] > 0.0 {
        let norm = 1.0 / wb[1].max(1e-6); // normalize to green
        (wb[0] * norm, 1.0, wb[3] * norm)
    } else {
        (1.0, 1.0, 1.0)
    };

    // Color matrix: xyz_to_cam is XYZ -> camera RGB (4 rows RGBE). Invert top 3x3.
    // xyz_to_cam is stored scaled by 10000 (rational encoding convention).
    let m: [[f32; 3]; 3] = [
        [raw.xyz_to_cam[0][0] / 10000.0, raw.xyz_to_cam[0][1] / 10000.0, raw.xyz_to_cam[0][2] / 10000.0],
        [raw.xyz_to_cam[1][0] / 10000.0, raw.xyz_to_cam[1][1] / 10000.0, raw.xyz_to_cam[1][2] / 10000.0],
        [raw.xyz_to_cam[2][0] / 10000.0, raw.xyz_to_cam[2][1] / 10000.0, raw.xyz_to_cam[2][2] / 10000.0],
    ];

    let cfa = &raw.cfa;

    // Bilinear demosaic: for each output pixel, average same-color neighbors in 3x3.
    let mut out = RgbImage::new(w as u32, h as u32);

    let sample = |x: usize, y: usize| -> f32 {
        let v = data[y * w + x];
        ((v - black) * scale).clamp(0.0, 255.0)
    };

    let color_at = |x: usize, y: usize| -> usize { cfa.color_at(y, x) };

    for y in 0..h {
        for x in 0..w {
            let (mut r, mut g, mut b) = (0.0f32, 0.0f32, 0.0f32);
            let mut cr = (0.0f32, 0u32);
            let mut cg = (0.0f32, 0u32);
            let mut cb = (0.0f32, 0u32);
            for dy in -1i64..=1 {
                for dx in -1i64..=1 {
                    let nx = x as i64 + dx;
                    let ny = y as i64 + dy;
                    if nx < 0 || ny < 0 || nx >= w as i64 || ny >= h as i64 {
                        continue;
                    }
                    let s = sample(nx as usize, ny as usize);
                    match color_at(nx as usize, ny as usize) {
                        0 => { cr.0 += s; cr.1 += 1; }
                        1 => { cg.0 += s; cg.1 += 1; }
                        2 => { cb.0 += s; cb.1 += 1; }
                        _ => {}
                    }
                }
            }
            if cr.1 > 0 { r = cr.0 / cr.1 as f32; }
            if cg.1 > 0 { g = cg.0 / cg.1 as f32; }
            if cb.1 > 0 { b = cb.0 / cb.1 as f32; }

            // Apply white balance per channel.
            r *= r_mul;
            g *= g_mul;
            b *= b_mul;

            // Camera RGB -> XYZ -> sRGB.
            // m is XYZ->camera, so invert it.
            let inv = invert3(m);
            let (xr, yr, zr) = apply3(inv, r / 255.0, g / 255.0, b / 255.0);
            let (sr, sg, sb) = xyz_to_srgb(xr, yr, zr);

            out.put_pixel(
                x as u32,
                y as u32,
                image::Rgb([
                    (srgb_encode(sr).clamp(0.0, 1.0) * 255.0).round() as u8,
                    (srgb_encode(sg).clamp(0.0, 1.0) * 255.0).round() as u8,
                    (srgb_encode(sb).clamp(0.0, 1.0) * 255.0).round() as u8,
                ]),
            );
        }
    }
    out
}

fn invert3(m: [[f32; 3]; 3]) -> [[f32; 3]; 3] {
    let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    if det.abs() < 1e-9 {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    let inv_det = 1.0 / det;
    [
        [
            (m[1][1] * m[2][2] - m[1][2] * m[2][1]) * inv_det,
            (m[0][2] * m[2][1] - m[0][1] * m[2][2]) * inv_det,
            (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * inv_det,
        ],
        [
            (m[1][2] * m[2][0] - m[1][0] * m[2][2]) * inv_det,
            (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * inv_det,
            (m[0][2] * m[1][0] - m[0][0] * m[1][2]) * inv_det,
        ],
        [
            (m[1][0] * m[2][1] - m[1][1] * m[2][0]) * inv_det,
            (m[0][1] * m[2][0] - m[0][0] * m[2][1]) * inv_det,
            (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * inv_det,
        ],
    ]
}

fn apply3(m: [[f32; 3]; 3], a: f32, b: f32, c: f32) -> (f32, f32, f32) {
    (
        m[0][0] * a + m[0][1] * b + m[0][2] * c,
        m[1][0] * a + m[1][1] * b + m[1][2] * c,
        m[2][0] * a + m[2][1] * b + m[2][2] * c,
    )
}

fn xyz_to_srgb(x: f32, y: f32, z: f32) -> (f32, f32, f32) {
    // D65
    (
        3.2406 * x - 1.5372 * y - 0.4986 * z,
        -0.9689 * x + 1.8758 * y + 0.0415 * z,
        0.0557 * x - 0.2040 * y + 1.0570 * z,
    )
}

fn srgb_encode(c: f32) -> f32 {
    if c <= 0.0031308 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// Downscale so the long edge is at most `max_edge`, preserving aspect ratio.
/// Uses a fast filter: scoring doesn't need high-quality resampling.
pub fn downscale_max(img: &RgbImage, max_edge: u32) -> RgbImage {
    let (w, h) = img.dimensions();
    let long = w.max(h);
    if long <= max_edge {
        return img.clone();
    }
    let scale = max_edge as f32 / long as f32;
    let nw = ((w as f32 * scale) as u32).max(1);
    let nh = ((h as f32 * scale) as u32).max(1);
    image::imageops::resize(img, nw, nh, image::imageops::FilterType::Triangle)
}

/// Convert to grayscale luma.
pub fn to_gray(img: &RgbImage) -> image::GrayImage {
    image::imageops::grayscale(img)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn datetime_normalization() {
        assert_eq!(normalize_datetime("2026:10:30 03:07:27"), "2026:10:30 03:07:27");
        assert_eq!(normalize_datetime("2026-10-30T03:07:27"), "2026:10:30 03:07:27");
        assert_eq!(normalize_datetime("2026-10-30T03:07:27+02:00"), "2026:10:30 03:07:27");
    }

    #[test]
    fn downscale_bounds() {
        let img = RgbImage::from_pixel(4000, 2000, image::Rgb([1, 2, 3]));
        let d = downscale_max(&img, 1024);
        assert_eq!(d.dimensions(), (1024, 512));
        let small = RgbImage::from_pixel(100, 50, image::Rgb([1, 2, 3]));
        assert_eq!(downscale_max(&small, 1024).dimensions(), (100, 50));
    }
}
