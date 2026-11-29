//! Color harmony: hue histogram analysis (complementary / analogous / triadic),
//! saturation balance.

use image::RgbImage;

use super::StageOutput;

pub fn color_harmony(img: &RgbImage) -> StageOutput {
    let (w, h) = img.dimensions();
    let px = img.as_raw();
    let n = (w * h) as usize;

    // Hue histogram (36 bins of 10°), weighted by saturation so gray pixels don't count.
    let mut hist = [0.0f32; 36];
    let mut sat_sum = 0.0f32;
    let mut sat_sq = 0.0f32;
    for i in 0..n {
        let r = px[i * 3] as f32 / 255.0;
        let g = px[i * 3 + 1] as f32 / 255.0;
        let b = px[i * 3 + 2] as f32 / 255.0;
        let max = r.max(g).max(b);
        let min = r.min(g).min(b);
        let d = max - min;
        let s = if max > 1e-6 { d / max } else { 0.0 };
        sat_sum += s;
        sat_sq += s * s;
        if s > 0.15 && d > 1e-6 {
            let hue = if max == r {
                60.0 * (((g - b) / d) % 6.0)
            } else if max == g {
                60.0 * ((b - r) / d + 2.0)
            } else {
                60.0 * ((r - g) / d + 4.0)
            };
            let hue = hue.rem_euclid(360.0);
            let bin = (hue / 10.0) as usize % 36;
            hist[bin] += s;
        }
    }
    let total: f32 = hist.iter().sum();
    if total <= 1e-6 {
        return StageOutput {
            name: "color_harmony",
            score: 60,
            reason: "near-monochrome image".into(),
        };
    }
    let mean_sat = sat_sum / n as f32;
    let var_sat = (sat_sq / n as f32 - mean_sat * mean_sat).max(0.0);

    // Harmony: mass concentrated in 1–3 hue regions that are analogous (adjacent bins),
    // or two complementary regions (~180° apart), or three triadic (~120° apart).
    let norm: Vec<f32> = hist.iter().map(|v| v / total).collect();

    // Find dominant hue regions (peaks separated by >= 30°).
    let mut peaks: Vec<(usize, f32)> = Vec::new();
    for i in 0..36 {
        let v = norm[i];
        if v > 0.08 && v >= norm[(i + 35) % 36] && v >= norm[(i + 1) % 36] {
            peaks.push((i, v));
        }
    }
    peaks.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    peaks.truncate(4);

    let harmony = if peaks.len() <= 1 {
        0.9 // monochromatic / single hue
    } else if peaks.len() == 2 {
        let d = hue_distance(peaks[0].0, peaks[1].0);
        if (160.0..=200.0).contains(&d) {
            1.0 // complementary
        } else if d <= 40.0 {
            0.85 // analogous
        } else {
            0.4
        }
    } else {
        // triadic check: pairwise distances near 120°
        let mut triadic = true;
        for a in 0..peaks.len().min(3) {
            for b in a + 1..peaks.len().min(3) {
                let d = hue_distance(peaks[a].0, peaks[b].0);
                if !(100.0..=140.0).contains(&d) {
                    triadic = false;
                }
            }
        }
        if triadic {
            1.0
        } else {
            0.5
        }
    };

    // Saturation balance: very low or very high average saturation scores lower.
    let sat_score = if mean_sat < 0.08 {
        0.5
    } else if mean_sat > 0.85 {
        0.6
    } else {
        1.0 - (var_sat * 4.0).min(0.3)
    };

    let score = ((0.7 * harmony + 0.3 * sat_score) * 100.0).clamp(0.0, 100.0) as u8;
    let reason = format!(
        "{} dominant hue{} (harmony {:.2}), mean sat {:.2}",
        peaks.len(),
        if peaks.len() == 1 { "" } else { "s" },
        harmony,
        mean_sat
    );

    StageOutput {
        name: "color_harmony",
        score,
        reason,
    }
}

/// Minimal circular distance in degrees between two 10°-bin hue indices.
fn hue_distance(a: usize, b: usize) -> f32 {
    let d = ((a as i32 - b as i32).abs() * 10) as f32;
    d.min(360.0 - d)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn complementary_scores_high() {
        // Red + cyan (complementary)
        let mut img = RgbImage::new(100, 100);
        for y in 0..100u32 {
            for x in 0..100u32 {
                img.put_pixel(x, y, if x < 50 { Rgb([220, 30, 30]) } else { Rgb([30, 200, 220]) });
            }
        }
        let out = color_harmony(&img);
        assert!(out.score >= 70, "complementary should score high: {} ({})", out.score, out.reason);
    }

    #[test]
    fn gray_is_neutral() {
        let img = RgbImage::from_pixel(50, 50, Rgb([120, 120, 120]));
        let out = color_harmony(&img);
        assert_eq!(out.score, 60);
    }
}
