//! Subject/background separation from a relative depth map + saliency mask.

use image::RgbImage;

use super::saliency::Saliency;
use super::StageOutput;

pub fn depth_separation(img: &RgbImage, sal: &Saliency) -> StageOutput {
    match crate::models::depth_map(img) {
        Ok(depth) => score_with_depth(img, sal, &depth, 224),
        Err(e) => {
            tracing::debug!("depth model failed ({e}), skipping depth separation");
            StageOutput {
                name: "depth_separation",
                score: 50,
                reason: "depth model unavailable".into(),
            }
        }
    }
}

fn score_with_depth(img: &RgbImage, sal: &Saliency, depth: &[f32], dsize: usize) -> StageOutput {
    let (w, h) = img.dimensions();
    let (gw, gh) = (w as usize, h as usize);
    let ss = sal.size;

    // Resample depth (dsize) and saliency (ss) onto the analysis grid via nearest neighbor.
    let mut subject_depth = Vec::new();
    let mut bg_depth = Vec::new();
    let mut bg_edge = 0.0f32;
    let mut bg_n = 0usize;

    let gray = image::imageops::grayscale(img);
    let px = gray.as_raw();

    for y in 0..gh {
        for x in 0..gw {
            let s = sal.map[(y * ss / gh) * ss + (x * ss / gw)];
            let d = depth[(y * dsize / gh) * dsize + (x * dsize / gw)];
            if s > 0.5 {
                subject_depth.push(d);
            } else {
                bg_depth.push(d);
                // background simplicity: local gradient
                if x > 0 && y > 0 && x + 1 < gw && y + 1 < gh {
                    let gx = (px[y * gw + x + 1] as i32 - px[y * gw + x] as i32).abs() as f32;
                    let gy = (px[(y + 1) * gw + x] as i32 - px[y * gw + x] as i32).abs() as f32;
                    bg_edge += gx + gy;
                    bg_n += 1;
                }
            }
        }
    }

    if subject_depth.is_empty() || bg_depth.is_empty() {
        return StageOutput {
            name: "depth_separation",
            score: 50,
            reason: "no clear subject/background split".into(),
        };
    }

    let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len() as f32;
    let sd = mean(&subject_depth);
    let bd = mean(&bg_depth);
    // Depth Anything returns disparity-like values: larger = closer. Separation = subject closer.
    let sep = (sd - bd).max(0.0);
    let sep_score = (sep / 1.5).min(1.0); // 1.5 disparity units = strong separation

    let bg_simplicity = if bg_n > 0 {
        let e = bg_edge / bg_n as f32;
        1.0 - (e / 20.0).min(1.0)
    } else {
        0.5
    };

    let score = ((0.6 * sep_score + 0.4 * bg_simplicity) * 100.0).clamp(0.0, 100.0) as u8;
    StageOutput {
        name: "depth_separation",
        score,
        reason: format!("subject-bg depth sep {sep:.2}, bg edge {:.1}", bg_edge / bg_n.max(1) as f32),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flat_depth_scores_low() {
        let img = image::RgbImage::from_pixel(64, 64, image::Rgb([100, 100, 100]));
        let sal = Saliency { map: vec![0.9; 256 * 256], size: 256 };
        let depth = vec![2.0f32; 224 * 224]; // no separation
        let out = score_with_depth(&img, &sal, &depth, 224);
        assert!(out.score < 70, "flat depth should not score high: {}", out.score);
    }
}
