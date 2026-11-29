//! Horizon tilt and leading lines: Canny edges + probabilistic Hough (custom, small).

use image::RgbImage;

use super::StageOutput;

pub fn horizon_and_leading(img: &RgbImage) -> StageOutput {
    let gray = image::imageops::grayscale(img);
    let (w, h) = gray.dimensions();
    let (gw, gh) = (w as usize, h as usize);
    if gw < 16 || gh < 16 {
        return StageOutput {
            name: "lines",
            score: 50,
            reason: "image too small for line detection".into(),
        };
    }
    let edges = canny(&gray);

    let lines = hough_lines(&edges, gw, gh, 60);

    if lines.is_empty() {
        return StageOutput {
            name: "lines",
            score: 55,
            reason: "no dominant lines detected".into(),
        };
    }

    // Dominant line = longest.
    let mut lines = lines;
    lines.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap());
    let (theta, _rho, len) = lines[0];
    // Hough theta is the *normal* angle; the line direction is perpendicular to it.
    let dir = (theta.to_degrees() + 90.0).rem_euclid(180.0);
    let horizon_tilt = dir.min(180.0 - dir); // 0 = perfectly horizontal
    let tilt_penalty = (horizon_tilt / 15.0).min(1.0); // >15° is bad

    // Leading lines: strong diagonals (direction 20°–70° from horizontal) that are long.
    let diagonals = lines
        .iter()
        .filter(|(t, _, l)| {
            let d = (t.to_degrees() + 90.0).rem_euclid(180.0);
            let m = d.min(180.0 - d);
            (20.0..=70.0).contains(&m) && *l as f32 > 0.25 * gw.max(gh) as f32
        })
        .count();

    let mut score = 70.0 - 60.0 * tilt_penalty + 10.0 * diagonals.min(3) as f32;
    score = score.clamp(0.0, 100.0);

    let reason = format!(
        "dominant line dir {dir:.1}° (tilt {horizon_tilt:.1}°), {diagonals} leading diagonals, len {len}"
    );

    StageOutput {
        name: "lines",
        score: score as u8,
        reason,
    }
}

/// Simple Canny: gaussian blur (3x3), Sobel gradients, non-max suppression, double threshold.
fn canny(gray: &image::GrayImage) -> Vec<u8> {
    let (w, h) = gray.dimensions();
    let (gw, gh) = (w as usize, h as usize);
    let px = gray.as_raw();

    // 3x3 gaussian-ish blur
    let mut blur = vec![0u8; gw * gh];
    for y in 1..gh - 1 {
        for x in 1..gw - 1 {
            let mut acc = 0u32;
            for dy in -1i32..=1 {
                for dx in -1i32..=1 {
                    let wt = if dx == 0 && dy == 0 { 4 } else if dx == 0 || dy == 0 { 2 } else { 1 };
                    acc += px[(y as i32 + dy) as usize * gw + (x as i32 + dx) as usize] as u32 * wt;
                }
            }
            blur[y * gw + x] = (acc / 16) as u8;
        }
    }

    let mut mag = vec![0f32; gw * gh];
    let mut dir = vec![0f32; gw * gh];
    for y in 1..gh - 1 {
        for x in 1..gw - 1 {
            let p = |dx: i32, dy: i32| blur[(y as i32 + dy) as usize * gw + (x as i32 + dx) as usize] as f32;
            let gx = -p(-1, -1) - 2.0 * p(-1, 0) - p(-1, 1) + p(1, -1) + 2.0 * p(1, 0) + p(1, 1);
            let gy = -p(-1, -1) - 2.0 * p(0, -1) - p(1, -1) + p(-1, 1) + 2.0 * p(0, 1) + p(1, 1);
            mag[y * gw + x] = (gx * gx + gy * gy).sqrt();
            dir[y * gw + x] = gy.atan2(gx);
        }
    }

    // Non-max suppression + hysteresis
    let high = 60.0f32;
    let low = 25.0f32;
    let mut out = vec![0u8; gw * gh];
    for y in 1..gh - 1 {
        for x in 1..gw - 1 {
            let m = mag[y * gw + x];
            if m < low {
                continue;
            }
            let angle = dir[y * gw + x];
            // Quantize direction to 4 neighbors
            let (n1, n2) = neighbors(x, y, gw, gh, angle);
            if m >= mag[n1] && m >= mag[n2] {
                out[y * gw + x] = if m >= high { 255 } else { 128 };
            }
        }
    }
    // Hysteresis: keep 128 only if connected to a 255 (approximate with one dilation pass)
    let mut strong: Vec<usize> = out.iter().enumerate().filter(|(_, &v)| v == 255).map(|(i, _)| i).collect();
    let mut final_edges = vec![0u8; gw * gh];
    for &i in &strong {
        final_edges[i] = 255;
    }
    let mut changed = true;
    while changed && !strong.is_empty() {
        changed = false;
        let mut next = Vec::new();
        for &i in &strong {
            let x = i % gw;
            let y = i / gw;
            for dy in -1i32..=1 {
                for dx in -1i32..=1 {
                    let nx = x as i32 + dx;
                    let ny = y as i32 + dy;
                    if nx >= 0 && ny >= 0 && (nx as usize) < gw && (ny as usize) < gh {
                        let j = ny as usize * gw + nx as usize;
                        if out[j] == 128 && final_edges[j] == 0 {
                            final_edges[j] = 255;
                            next.push(j);
                            changed = true;
                        }
                    }
                }
            }
        }
        strong = next;
    }
    final_edges
}

fn neighbors(x: usize, y: usize, w: usize, h: usize, angle: f32) -> (usize, usize) {
    // angle of gradient; edge direction is perpendicular. Compare along gradient direction.
    let a = angle.to_degrees().rem_euclid(180.0);
    let (dx, dy): (i32, i32) = if (0.0..22.5).contains(&a) || (157.5..180.0).contains(&a) {
        (1, 0)
    } else if (22.5..67.5).contains(&a) {
        (1, 1)
    } else if (67.5..112.5).contains(&a) {
        (0, 1)
    } else {
        (-1, 1)
    };
    let x1 = (x as i32 + dx).clamp(0, w as i32 - 1) as usize;
    let y1 = (y as i32 + dy).clamp(0, h as i32 - 1) as usize;
    let x2 = (x as i32 - dx).clamp(0, w as i32 - 1) as usize;
    let y2 = (y as i32 - dy).clamp(0, h as i32 - 1) as usize;
    (y1 * w + x1, y2 * w + x2)
}

/// Probabilistic-ish Hough: accumulate (theta, rho) over edge pixels, return top lines.
/// Returns Vec<(theta_rad, rho, length)>
fn hough_lines(edges: &[u8], w: usize, h: usize, max_lines: usize) -> Vec<(f32, f32, usize)> {
    let diag = ((w * w + h * h) as f32).sqrt();
    let n_theta = 180;
    let n_rho = (diag as usize * 2) + 1;
    let mut acc = vec![0u32; n_theta * n_rho];
    let mut pixels: Vec<usize> = edges.iter().enumerate().filter(|(_, &v)| v == 255).map(|(i, _)| i).collect();
    if pixels.is_empty() {
        return Vec::new();
    }
    // Subsample for speed if too many edges
    if pixels.len() > 20000 {
        let step = pixels.len() / 20000;
        pixels = pixels.iter().step_by(step.max(1)).copied().collect();
    }
    for &i in &pixels {
        let x = (i % w) as f32;
        let y = (i / w) as f32;
        for t in 0..n_theta {
            let theta = (t as f32) * std::f32::consts::PI / n_theta as f32;
            let rho = x * theta.cos() + y * theta.sin();
            let ri = (rho + diag) as usize;
            if ri < n_rho {
                acc[t * n_rho + ri] += 1;
            }
        }
    }
    // Find peaks with non-max suppression in (theta, rho) space.
    let threshold = (pixels.len() as f32 * 0.15) as u32;
    let mut peaks: Vec<(u32, usize, usize)> = Vec::new();
    for t in 0..n_theta {
        for r in 0..n_rho {
            let v = acc[t * n_rho + r];
            if v < threshold.max(20) {
                continue;
            }
            let mut is_max = true;
            for dt in -2i32..=2 {
                for dr in -4i32..=4 {
                    let nt = t as i32 + dt;
                    let nr = r as i32 + dr;
                    if nt >= 0 && nr >= 0 && nt < n_theta as i32 && nr < n_rho as i32 {
                        if acc[nt as usize * n_rho + nr as usize] > v {
                            is_max = false;
                            break;
                        }
                    }
                }
                if !is_max {
                    break;
                }
            }
            if is_max {
                peaks.push((v, t, r));
            }
        }
    }
    peaks.sort_by(|a, b| b.0.cmp(&a.0));
    peaks.truncate(max_lines);
    let diag = diag;
    peaks
        .iter()
        .map(|(_v, t, r)| {
            let theta = (*t as f32) * std::f32::consts::PI / n_theta as f32;
            let rho = (*r as f32) - diag;
            // Approximate line length by counting edge pixels near this (theta, rho)
            let mut len = 0usize;
            for &i in &pixels {
                let x = (i % w) as f32;
                let y = (i / w) as f32;
                let rr = x * theta.cos() + y * theta.sin();
                if (rr - rho).abs() < 1.5 {
                    len += 1;
                }
            }
            (theta, rho, len)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{GrayImage, Luma};

    #[test]
    fn detects_horizontal_line() {
        let w = 200u32;
        let h = 100u32;
        let mut g = GrayImage::from_pixel(w, h, Luma([0]));
        for x in 0..w {
            g.put_pixel(x, 50, Luma([255]));
        }
        let out = horizon_and_leading(&image::DynamicImage::ImageLuma8(g).to_rgb8());
        assert!(out.score >= 60, "flat horizon should score well, got {}", out.score);
        assert!(!out.reason.contains("tilt 9"), "{}", out.reason);
    }

    #[test]
    fn tilted_horizon_penalized() {
        let w = 200u32;
        let h = 100u32;
        let mut g = GrayImage::from_pixel(w, h, Luma([0]));
        // 20° tilted line
        for x in 0..w {
            let y = (50.0 + (x as f32 - 100.0) * 0.36) as i32;
            if y >= 0 && (y as u32) < h {
                g.put_pixel(x, y as u32, Luma([255]));
            }
        }
        let out = horizon_and_leading(&image::DynamicImage::ImageLuma8(g).to_rgb8());
        assert!(out.score < 65, "tilted horizon should score lower, got {}", out.score);
    }
}
