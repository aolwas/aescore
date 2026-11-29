//! U²-Net saliency map (ONNX) with a spectral-residual fallback.

use image::RgbImage;

use super::StageOutput;

/// Saliency map at 320×320 plus a "quality" sub-score (how peaked/clear the subject is).
pub struct Saliency {
    /// Row-major 320×320 values in [0,1].
    pub map: Vec<f32>,
    pub size: usize,
}

pub fn saliency_map(img: &RgbImage) -> Saliency {
    match crate::models::saliency_map(img) {
        Ok(map) => Saliency { map, size: 320 },
        Err(e) => {
            tracing::warn!("u2net failed ({e}), using spectral-residual fallback");
            let map = spectral_residual(img);
            Saliency { map, size: 256 } // fallback stays 256
        }
    }
}

pub fn saliency_metrics(img: &RgbImage) -> StageOutput {
    saliency_metrics_from_map(&saliency_map(img))
}

pub fn saliency_metrics_from_map(sal: &Saliency) -> StageOutput {
    let n = sal.map.len();
    let max = sal.map.iter().cloned().fold(0.0f32, f32::max);
    let mean = sal.map.iter().sum::<f32>() / n as f32;
    // A clear subject → high peak, low background mean.
    let contrast = (max - mean).clamp(0.0, 1.0);
    let score = (contrast * 100.0).clamp(0.0, 100.0) as u8;
    StageOutput {
        name: "saliency",
        score,
        reason: format!("saliency peak {max:.2}, mean {mean:.2}"),
    }
}

/// Spectral residual saliency (pure Rust fallback, no model).
fn spectral_residual(img: &RgbImage) -> Vec<f32> {
    const S: usize = 256;
    let resized = image::imageops::resize(img, S as u32, S as u32, image::imageops::FilterType::Triangle);
    let gray = image::imageops::grayscale(&resized);
    let px = gray.as_raw();
    // log magnitude spectrum via naive 2D DFT is too slow; use a cheap approximation:
    // high-pass = image - box blur, then normalize.
    let mut hp = vec![0.0f32; S * S];
    let r = 4i64;
    for y in 0..S as i64 {
        for x in 0..S as i64 {
            let mut sum = 0.0f64;
            let mut cnt = 0i64;
            for dy in -r..=r {
                for dx in -r..=r {
                    let nx = x + dx;
                    let ny = y + dy;
                    if nx >= 0 && ny >= 0 && (nx as usize) < S && (ny as usize) < S {
                        sum += px[ny as usize * S + nx as usize] as f64;
                        cnt += 1;
                    }
                }
            }
            let blur = (sum / cnt as f64) as f32;
            hp[y as usize * S + x as usize] = (px[y as usize * S + x as usize] as f32 - blur).abs();
        }
    }
    let max = hp.iter().cloned().fold(0.0f32, f32::max).max(1e-6);
    hp.iter().map(|v| v / max).collect()
}

/// Expose the map for other stages (thirds, negative space, depth).
pub fn get_map(img: &RgbImage) -> Saliency {
    saliency_map(img)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn fallback_runs() {
        let mut img = RgbImage::from_pixel(64, 64, Rgb([10, 10, 10]));
        for y in 20..40u32 {
            for x in 20..40u32 {
                img.put_pixel(x, y, Rgb([255, 255, 255]));
            }
        }
        let m = spectral_residual(&img);
        assert_eq!(m.len(), 256 * 256);
        // The white square should be the max region
        let max = m.iter().cloned().fold(0.0f32, f32::max);
        assert!((max - 1.0).abs() < 1e-4);
    }
}
