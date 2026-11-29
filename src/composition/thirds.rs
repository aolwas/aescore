//! Subject placement vs. rule of thirds, using a simple center-surround saliency proxy.

use image::RgbImage;

use super::StageOutput;

/// Saliency proxy: local contrast (std-dev of luma in a window) — cheap, model-free.
fn saliency_map(img: &RgbImage) -> Vec<f32> {
    let gray = image::imageops::grayscale(img);
    let (w, h) = gray.dimensions();
    let (gw, gh) = (w as usize, h as usize);
    let px = gray.as_raw();
    let win = 8usize.min(gw.max(gh) / 16).max(2);
    let mut map = vec![0.0f32; gw * gh];
    for y in 0..gh {
        for x in 0..gw {
            let mut vals = Vec::with_capacity((2 * win + 1) * (2 * win + 1));
            for dy in -(win as i64)..=(win as i64) {
                for dx in -(win as i64)..=(win as i64) {
                    let nx = x as i64 + dx;
                    let ny = y as i64 + dy;
                    if nx >= 0 && ny >= 0 && (nx as usize) < gw && (ny as usize) < gh {
                        vals.push(px[ny as usize * gw + nx as usize] as f32);
                    }
                }
            }
            let mean = vals.iter().sum::<f32>() / vals.len() as f32;
            let var = vals.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / vals.len() as f32;
            map[y * gw + x] = var.sqrt();
        }
    }
    // Normalize 0..1
    let max = map.iter().cloned().fold(0.0f32, f32::max).max(1e-6);
    map.iter_mut().for_each(|v| *v /= max);
    map
}

/// Subject placement using an external saliency map (U²-Net), falling back to the
/// internal center-surround proxy when `external` is None.
pub fn subject_placement_with_saliency(img: &RgbImage, sal_map: &[f32]) -> StageOutput {
    subject_placement_from_map(img, sal_map)
}

pub fn subject_placement(img: &RgbImage) -> StageOutput {
    let map = saliency_map(img);
    subject_placement_from_map(img, &map)
}

fn subject_placement_from_map(img: &RgbImage, map: &[f32]) -> StageOutput {
    let (w, h) = img.dimensions();
    let (gw, gh) = (w as usize, h as usize);
    let ss = (map.len() as f64).sqrt() as usize; // saliency map is square
    let map_at = |x: usize, y: usize| -> f32 {
        map[(y * ss / gh) * ss + (x * ss / gw)]
    };

    // Saliency-weighted centroid.
    let mut total = 0.0f32;
    let mut sx = 0.0f32;
    let mut sy = 0.0f32;
    for y in 0..gh {
        for x in 0..gw {
            let v = map_at(x, y);
            total += v;
            sx += x as f32 * v;
            sy += y as f32 * v;
        }
    }
    if total <= 1e-6 {
        return StageOutput {
            name: "subject_placement",
            score: 50,
            reason: "flat image, no clear subject".into(),
        };
    }
    let cx = sx / total / gw as f32;
    let cy = sy / total / gh as f32;

    // Third intersections (normalized coords).
    let thirds = [(1.0 / 3.0, 1.0 / 3.0), (2.0 / 3.0, 1.0 / 3.0), (1.0 / 3.0, 2.0 / 3.0), (2.0 / 3.0, 2.0 / 3.0)];
    let d_center = ((cx - 0.5).powi(2) + (cy - 0.5).powi(2)).sqrt();
    let d_thirds = thirds.iter().map(|(tx, ty)| ((cx - tx).powi(2) + (cy - ty).powi(2)).sqrt()).fold(f32::INFINITY, f32::min);

    // Score: distance to nearest third intersection; dead center is fine only if symmetric.
    let symmetry = symmetry_score(img);
    let (score, reason) = if symmetry > 0.85 && d_center < 0.08 {
        (85, "centered symmetric composition".to_string())
    } else {
        // Ideal distance to thirds ~ 0 → score 100; distance 0.5 → score ~0.
        let s = (100.0 * (1.0 - d_thirds / 0.5)).clamp(0.0, 100.0) as u8;
        let r = format!("subject centroid at ({:.2},{:.2}), dist to thirds {:.2}", cx, cy, d_thirds);
        (s, r)
    };

    StageOutput {
        name: "subject_placement",
        score,
        reason,
    }
}

/// Horizontal/vertical flip correlation as a symmetry proxy (0..1).
fn symmetry_score(img: &RgbImage) -> f32 {
    let (w, h) = img.dimensions();
    let (gw, gh) = (w as usize, h as usize);
    let gray = image::imageops::grayscale(img);
    let px = gray.as_raw();

    let corr = |flip_h: bool| -> f32 {
        let mut num = 0.0f32;
        let mut a2 = 0.0f32;
        let mut b2 = 0.0f32;
        for y in 0..gh {
            for x in 0..gw {
                let a = px[y * gw + x] as f32;
                let bx = if flip_h { gw - 1 - x } else { x };
                let by = if !flip_h { gh - 1 - y } else { y };
                let b = px[by * gw + bx] as f32;
                num += a * b;
                a2 += a * a;
                b2 += b * b;
            }
        }
        if a2 <= 1e-6 || b2 <= 1e-6 {
            0.0
        } else {
            (num / (a2 * b2).sqrt()).clamp(0.0, 1.0)
        }
    };
    corr(true).max(corr(false))
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    fn img_with_dot(x: usize, y: usize, w: u32, h: u32) -> RgbImage {
        let mut img = RgbImage::from_pixel(w, h, Rgb([30, 30, 30]));
        for dy in 0..20u32.min(h) {
            for dx in 0..20u32.min(w) {
                let nx = x + dx as usize;
                let ny = y + dy as usize;
                if nx < w as usize && ny < h as usize {
                    img.put_pixel(nx as u32, ny as u32, Rgb([255, 255, 255]));
                }
            }
        }
        img
    }

    #[test]
    fn dot_on_third_scores_higher_than_center() {
        let w = 300u32;
        let h = 200u32;
        let on_third = img_with_dot((w as f32 / 3.0) as usize, (h as f32 / 3.0) as usize, w, h);
        let center = img_with_dot((w / 2) as usize, (h / 2) as usize, w, h);
        let s_third = subject_placement(&on_third).score;
        let s_center = subject_placement(&center).score;
        assert!(s_third > s_center, "third {s_third} should beat center {s_center}");
    }
}
