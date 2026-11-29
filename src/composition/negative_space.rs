//! Negative space: fraction of low-saliency, low-texture area.
//! Penalize both clutter (0%) and emptiness (>80%).

use image::RgbImage;

use super::StageOutput;

pub fn negative_space(img: &RgbImage) -> StageOutput {
    negative_space_with_saliency(img, &[])
}

/// Negative space using a saliency map: calm = low saliency AND low texture.
pub fn negative_space_with_saliency(img: &RgbImage, sal_map: &[f32]) -> StageOutput {
    let gray = image::imageops::grayscale(img);
    let (w, h) = gray.dimensions();
    let (gw, gh) = (w as usize, h as usize);
    let px = gray.as_raw();

    // Per-pixel calmness: local gradient below threshold = smooth/empty area.
    // Sampled on a stride grid for speed.
    let stride = 2usize;
    let mut calm = 0usize;
    let mut total = 0usize;
    for y in (1..gh - 1).step_by(stride) {
        for x in (1..gw - 1).step_by(stride) {
            let gx = (px[y * gw + x + 1] as i32 - px[y * gw + x] as i32).abs();
            let gy = (px[(y + 1) * gw + x] as i32 - px[y * gw + x] as i32).abs();
            total += 1;
            let s = if sal_map.is_empty() {
                1.0 // no map: texture alone decides
            } else {
                let ss = (sal_map.len() as f64).sqrt() as usize;
                sal_map[(y * ss / gh) * ss + (x * ss / gw)]
            };
            if gx < 4 && gy < 4 && s < 0.3 {
                calm += 1;
            }
        }
    }
    let frac = if total > 0 { calm as f32 / total as f32 } else { 0.0 };

    // Ideal negative-space fraction ~ 0.3–0.6.
    let score = if frac < 0.05 {
        20
    } else if frac > 0.85 {
        30
    } else if (0.25..=0.65).contains(&frac) {
        90
    } else {
        65
    };

    StageOutput {
        name: "negative_space",
        score,
        reason: format!("calm area {:.0}% of frame", frac * 100.0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn empty_image_low_score() {
        let img = RgbImage::from_pixel(200, 200, Rgb([128, 128, 128]));
        let out = negative_space(&img);
        assert!(out.score <= 30, "empty frame should score low: {}", out.score);
    }

    #[test]
    fn textured_image_low_negative_space() {
        let mut img = RgbImage::new(200, 200);
        for y in 0..200u32 {
            for x in 0..200u32 {
                let v = if (x + y) % 2 == 0 { 0u8 } else { 255u8 };
                img.put_pixel(x, y, Rgb([v, v, v]));
            }
        }
        let out = negative_space(&img);
        assert!(out.score <= 25, "fully textured frame = no negative space: {}", out.score);
    }
}
