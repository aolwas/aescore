//! Sharpness: variance of the Laplacian on the full-resolution grayscale image.

use image::GrayImage;

use super::StageOutput;

/// Raw Laplacian variance (shared with defect detection).
pub fn laplacian_variance(gray: &GrayImage) -> f64 {
    let (w, h) = gray.dimensions();
    if w < 3 || h < 3 {
        return 0.0;
    }
    let (gw, gh) = (w as usize, h as usize);
    let px = gray.as_raw();
    let mut sum = 0.0f64;
    let mut n = 0usize;
    let mut vals = Vec::with_capacity((gw - 2) * (gh - 2));
    for y in 1..gh - 1 {
        for x in 1..gw - 1 {
            let c = px[y * gw + x] as i32;
            let lap = px[(y - 1) * gw + x] as i32
                + px[(y + 1) * gw + x] as i32
                + px[y * gw + x - 1] as i32
                + px[y * gw + x + 1] as i32
                - 4 * c;
            vals.push(lap as f64);
            sum += lap as f64;
            n += 1;
        }
    }
    let mean = sum / n as f64;
    vals.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n as f64
}

pub fn sharpness(gray: &GrayImage) -> StageOutput {
    let (w, h) = gray.dimensions();
    if w < 3 || h < 3 {
        return StageOutput {
            name: "sharpness",
            score: 0,
            reason: "image too small".into(),
        };
    }
    let var = laplacian_variance(gray);

    // Log-normalized: variance 1000 ≈ very sharp for photos, < 20 ≈ blurry.
    let norm = ((var + 1.0).log10() / 3.5).min(1.0); // log10(1001)≈3.5
    let score = (norm * 100.0).clamp(0.0, 100.0) as u8;

    StageOutput {
        name: "sharpness",
        score,
        reason: format!("laplacian variance {var:.0}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{GrayImage, Luma};

    #[test]
    fn sharp_beats_blurry() {
        let mut sharp = GrayImage::new(200, 200);
        let blurry = GrayImage::from_pixel(200, 200, Luma([128]));
        for y in 0..200u32 {
            for x in 0..200u32 {
                let v = if (x + y) % 2 == 0 { 255u8 } else { 0u8 };
                sharp.put_pixel(x, y, Luma([v]));
            }
        }
        // Blur the "blurry" one is already flat; give sharp high freq
        let s_sharp = sharpness(&sharp).score;
        let s_blur = sharpness(&blurry).score;
        assert!(s_sharp > s_blur, "{s_sharp} vs {s_blur}");
    }
}
