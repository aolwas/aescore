//! Exposure quality: histogram analysis — clipping, midtone placement, contrast.

use image::RgbImage;

use super::StageOutput;

pub fn exposure_quality(img: &RgbImage) -> StageOutput {
    let gray = image::imageops::grayscale(img);
    let px = gray.as_raw();
    let n = px.len();

    let mut hist = [0u32; 256];
    for &v in px {
        hist[v as usize] += 1;
    }
    let total = n as f32;

    let clipped_shadow = hist[0..=3].iter().sum::<u32>() as f32 / total;
    let clipped_high = hist[252..].iter().sum::<u32>() as f32 / total;
    let clipping = clipped_shadow + clipped_high;

    // Mean luma and placement: ideal midtone ~ 0.45 of range.
    let mean = px.iter().map(|&v| v as f32).sum::<f32>() / total;
    let mean_score = 1.0 - ((mean / 255.0 - 0.45).abs() / 0.45).min(1.0);

    // Contrast: std of luma; ideal ~ 0.2 of range.
    let var = px.iter().map(|&v| {
        let d = v as f32 - mean;
        d * d
    }).sum::<f32>() / total;
    let std = var.sqrt() / 255.0;
    let contrast_score = 1.0 - ((std - 0.20).abs() / 0.20).min(1.0);

    let clip_penalty = (clipping / 0.10).min(1.0); // 10% clipping = max penalty
    let score = ((0.45 * mean_score + 0.30 * contrast_score + 0.25 * (1.0 - clip_penalty)) * 100.0)
        .clamp(0.0, 100.0) as u8;

    let reason = format!(
        "mean luma {:.0}, std {:.2}, clipped {:.1}%",
        mean,
        std * 255.0,
        clipping * 100.0
    );

    StageOutput {
        name: "exposure",
        score,
        reason,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn mid_gray_scores_better_than_clipped() {
        let mid = RgbImage::from_pixel(100, 100, Rgb([115, 115, 115]));
        let black = RgbImage::from_pixel(100, 100, Rgb([0, 0, 0]));
        let s_mid = exposure_quality(&mid).score;
        let s_black = exposure_quality(&black).score;
        assert!(s_mid > s_black, "mid {s_mid} vs black {s_black}");
    }
}
