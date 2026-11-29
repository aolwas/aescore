//! Defect detection — flags *erroneous* shots (operator mistakes), independent of
//! aesthetic quality:
//! - blown highlights / crushed shadows (wrong exposure parameters)
//! - high sensor noise (extreme ISO etc.)
//! - camera-shake motion blur (directional blur, low sharpness with anisotropy)
//! - defocus blur (low sharpness, isotropic)
//!
//! Each defect becomes an `aescore-defect-<name>` dc:subject tag (searchable in
//! RapidRAW's library search) and is listed in `aescore:Defects`.

use image::{GrayImage, RgbImage};
use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct Defect {
    pub name: &'static str,
    pub severity: u8, // 0-100, higher = worse
    pub detail: String,
}

/// Stage 0: ultra-cheap luma short-circuit on the analysis image, run before any
/// ONNX model. Catches lens-cap / pocket / fully-blown / fully-crushed frames.
/// Returns a severe defect if the frame is garbage.
pub fn stage0(img: &RgbImage) -> Option<Defect> {
    let gray = image::imageops::grayscale(img);
    let px = gray.as_raw();
    let n = px.len();
    if n == 0 {
        return None;
    }
    // Stride sample every 4th pixel for speed.
    let mut hi = 0usize;
    let mut lo = 0usize;
    let mut sum = 0.0f64;
    let mut sumsq = 0.0f64;
    let mut cnt = 0usize;
    for &v in px.iter().step_by(4) {
        let v = v as usize;
        if v > 248 {
            hi += 1;
        }
        if v < 8 {
            lo += 1;
        }
        let f = v as f64;
        sum += f;
        sumsq += f * f;
        cnt += 1;
    }
    let mean = sum / cnt as f64;
    let std = (sumsq / cnt as f64 - mean * mean).max(0.0).sqrt();
    let hi_pct = hi as f64 / cnt as f64;
    let lo_pct = lo as f64 / cnt as f64;
    if std < 6.0 && mean < 20.0 {
        Some(Defect {
            name: "pocket-or-lenscap",
            severity: 100,
            detail: format!("near-black flat frame (mean {mean:.1}, std {std:.1})"),
        })
    } else if std < 6.0 && mean > 235.0 {
        Some(Defect {
            name: "blown-frame",
            severity: 100,
            detail: format!("near-white flat frame (mean {mean:.1}, std {std:.1})"),
        })
    } else if hi_pct > 0.92 {
        Some(Defect {
            name: "blown-highlights",
            severity: 100,
            detail: format!("{:.0}% pixels > 248", hi_pct * 100.0),
        })
    } else if lo_pct > 0.92 {
        Some(Defect {
            name: "crushed-shadows",
            severity: 100,
            detail: format!("{:.0}% pixels < 8", lo_pct * 100.0),
        })
    } else {
        None
    }
}

/// Histogram-based exposure defects. `hist` is a 256-bin luma histogram.
pub fn exposure_defects(analysis: &RgbImage) -> Vec<Defect> {
    let gray = image::imageops::grayscale(analysis);
    let px = gray.as_raw();
    let n = px.len() as f64;
    let mut hist = [0u32; 256];
    for &v in px {
        hist[v as usize] += 1;
    }
    let pct = |lo: usize, hi: usize| hist[lo..hi].iter().sum::<u32>() as f64 / n * 100.0;

    let blown = pct(250, 256); // near-white
    let crushed = pct(0, 6); // near-black
    let mut out = Vec::new();
    if blown > 1.0 {
        out.push(Defect {
            name: "blown-highlights",
            severity: (blown.min(20.0) / 20.0 * 100.0) as u8,
            detail: format!("{blown:.1}% of pixels at 250+"),
        });
    }
    if crushed > 1.0 {
        out.push(Defect {
            name: "crushed-shadows",
            severity: (crushed.min(20.0) / 20.0 * 100.0) as u8,
            detail: format!("{crushed:.1}% of pixels at 0-5"),
        });
    }
    out
}

/// Noise estimate: variance of (pixel − 3×3 box blur) over *flat* blocks only,
/// so real image detail doesn't count as noise. Returns 0..100.
pub fn noise_score(gray: &GrayImage) -> (u8, f64) {
    let (w, h) = gray.dimensions();
    let (gw, gh) = (w as usize, h as usize);
    let px = gray.as_raw();
    let bs = 16usize;
    let mut noise_vals = Vec::new();
    for by in (0..gh.saturating_sub(bs)).step_by(bs) {
        for bx in (0..gw.saturating_sub(bs)).step_by(bs) {
            // block luma std: low = flat area (sky, wall) where noise is visible
            let mut bsum = 0.0f64;
            let mut bsq = 0.0f64;
            for y in by..by + bs {
                for x in bx..bx + bs {
                    let v = px[y * gw + x] as f64;
                    bsum += v;
                    bsq += v * v;
                }
            }
            let bn = (bs * bs) as f64;
            let bmean = bsum / bn;
            let bstd = (bsq / bn - bmean * bmean).max(0.0).sqrt();
            // weight: flat blocks matter most; textured blocks contribute less
            let weight = 1.0 / (1.0 + bstd);
            // high-frequency energy in this flat block
            let mut acc = 0.0f64;
            let mut cnt = 0usize;
            for y in by + 1..by + bs - 1 {
                for x in bx + 1..bx + bs - 1 {
                    let c = px[y * gw + x] as f64;
                    let blur = (px[(y - 1) * gw + x] as f64
                        + px[(y + 1) * gw + x] as f64
                        + px[y * gw + x - 1] as f64
                        + px[y * gw + x + 1] as f64
                        + c) / 5.0;
                    acc += (c - blur).powi(2);
                    cnt += 1;
                }
            }
            if cnt > 0 {
                noise_vals.push((acc / cnt as f64) * weight);
            }
        }
    }
    if noise_vals.is_empty() {
        return (0, 0.0);
    }
    noise_vals.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med = noise_vals[noise_vals.len() / 2];
    // median high-freq variance: <4 clean, 4-15 mild, 15-40 noisy, >40 very noisy
    let score = ((med / 40.0).min(1.0) * 100.0) as u8;
    (score, med)
}

pub fn noise_defect(gray: &GrayImage) -> Option<Defect> {
    let (score, med) = noise_score(gray);
    if score >= 45 {
        Some(Defect {
            name: "high-noise",
            severity: score,
            detail: format!("flat-region HF variance {med:.1}"),
        })
    } else {
        None
    }
}

/// Blur classification from the full(-ish)-res grayscale using a 2D FFT:
/// motion blur (camera shake) smears the spectrum along one direction, so the
/// radially-averaged spectrum is anisotropic; defocus spreads it isotropically.
/// Returns defects for motion-blur / defocus.
///
/// `threshold` is the Laplacian variance below which a shot is considered blurry,
/// in units of the *analysis resolution* (2048 px long edge). The naive rescale from
/// RapidRAW's auto-cull (100 on a 720 px thumb → ~809 at 2048 px) is far too high for
/// small sensors (1/1.7" LX5 + in-camera NR). On a 57-image LX5 night set the variance
/// spans 64–272 with a clean gap at ~190–214; we therefore flag only the unambiguous
/// bottom tail (var < 45% of 200 = 90), which matched the visually-blurry shots.
/// Per-camera adaptive thresholds are future work (`aescore calibrate`).
pub fn blur_defects(gray: &GrayImage, sharp_var: f64) -> Vec<Defect> {
    // Native center-crop calibration (256px): LX5 night set — visually blurry shots
    // at var 25–141, sharp ones ≥590 (measured on the embedded previews). Cut at 300.
    // The old 2048px path scaled the RapidRAW-derived 200 threshold; the native crop
    // separates much better, so use an absolute 300 for crop-sized inputs and the
    // scaled value otherwise.
    let side = gray.dimensions().0.max(gray.dimensions().1) as f64;
    let threshold = if side <= 512.0 {
        300.0
    } else {
        200.0 * (side / 2048.0).powi(2)
    };
    blur_defects_with(gray, sharp_var, threshold)
}

/// Directional energy ratio from the 2D FFT power spectrum of the (downscaled)
/// grayscale: >1 means energy concentrated along one axis → directional (motion) blur.
/// Computed on a 256×256 center crop for speed; returns 1.0 (isotropic) on failure.
fn spectrum_anisotropy(gray: &GrayImage) -> f64 {
    const N: usize = 256;
    let (w, h) = gray.dimensions();
    if w < N as u32 || h < N as u32 {
        return 1.0;
    }
    let x0 = (w as usize - N) / 2;
    let y0 = (h as usize - N) / 2;
    let px = gray.as_raw();
    let gw = w as usize;

    // 2D DFT via row-then-column 1D FFTs on f64 (simple O(N^2 log N) is fine at 256).
    // Use a naive DFT for simplicity and zero deps beyond std — 256^2 * 256 = 16M ops, ok.
    // Better: separable FFT. Implement simple radix-2 FFT.
    let mut re = vec![0.0f64; N * N];
    let mut im = vec![0.0f64; N * N];
    for y in 0..N {
        for x in 0..N {
            // mean-center + hann window to reduce leakage
            let v = px[(y0 + y) * gw + (x0 + x)] as f64 - 128.0;
            let wx = 0.5 * (1.0 - (2.0 * std::f64::consts::PI * x as f64 / (N - 1) as f64).cos());
            let wy = 0.5 * (1.0 - (2.0 * std::f64::consts::PI * y as f64 / (N - 1) as f64).cos());
            re[y * N + x] = v * wx * wy;
        }
    }
    // rows
    for y in 0..N {
        fft(&mut re[y * N..(y + 1) * N], &mut im[y * N..(y + 1) * N]);
    }
    // columns
    let mut cre = vec![0.0f64; N];
    let mut cim = vec![0.0f64; N];
    for x in 0..N {
        for y in 0..N {
            cre[y] = re[y * N + x];
            cim[y] = im[y * N + x];
        }
        fft(&mut cre, &mut cim);
        for y in 0..N {
            re[y * N + x] = cre[y];
            im[y * N + x] = cim[y];
        }
    }
    // power spectrum, shift DC to center
    let mut power = vec![0.0f64; N * N];
    for y in 0..N {
        for x in 0..N {
            power[y * N + x] = re[y * N + x] * re[y * N + x] + im[y * N + x] * im[y * N + x];
        }
    }
    // anisotropy: mean power in horizontal band (|fy| small, |fx| large) vs vertical band
    let cx = N / 2;
    let cy = N / 2;
    // Mean log-power in a directional band of the spectrum; orientation given by
    // unit vector (ux, uy). Band = points whose (fx,fy) is nearly parallel to (ux,uy)
    // with radius in [N/8, N/2].
    let band = |ux: f64, uy: f64| -> f64 {
        let mut s = 0.0f64;
        let mut n = 0usize;
        for y in 0..N {
            for x in 0..N {
                let fx = x as f64 - cx as f64;
                let fy = y as f64 - cy as f64;
                let r = (fx * fx + fy * fy).sqrt();
                if r < N as f64 / 8.0 || r > N as f64 / 2.0 {
                    continue;
                }
                // angular deviation from (ux,uy)
                let dot = (fx * ux + fy * uy).abs() / r;
                if dot > 0.985 {
                    // ~11° half-angle
                    s += power[y * N + x].ln_1p();
                    n += 1;
                }
            }
        }
        if n > 0 { s / n as f64 } else { 0.0 }
    };
    // Sample 8 orientations; anisotropy = max band vs min band (log-power diff).
    let mut bands = Vec::new();
    for k in 0..8 {
        let a = k as f64 * std::f64::consts::PI / 8.0;
        bands.push(band(a.cos(), a.sin()));
    }
    let max = bands.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let min = bands.iter().cloned().fold(f64::INFINITY, f64::min);
    let diff = max - min;
    if diff < 0.15 {
        1.0
    } else {
        diff.exp().min(10.0)
    }
}

/// In-place radix-2 FFT on f64 slices (len must be power of two).
fn fft(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    if n <= 1 {
        return;
    }
    // bit reversal
    let bits = n.trailing_zeros();
    for i in 0..n {
        let j = i.reverse_bits() >> (usize::BITS - bits);
        if j > i {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2usize;
    while len <= n {
        let ang = -2.0 * std::f64::consts::PI / len as f64;
        let (wre, wim) = (ang.cos(), ang.sin());
        let mut i = 0;
        while i < n {
            let (mut cre, mut cim) = (1.0f64, 0.0f64);
            for j in 0..len / 2 {
                let ure = re[i + j];
                let uim = im[i + j];
                let vre = re[i + j + len / 2] * cre - im[i + j + len / 2] * cim;
                let vim = re[i + j + len / 2] * cim + im[i + j + len / 2] * cre;
                re[i + j] = ure + vre;
                im[i + j] = uim + vim;
                re[i + j + len / 2] = ure - vre;
                im[i + j + len / 2] = uim - vim;
                let nre = cre * wre - cim * wim;
                cim = cre * wim + cim * wre;
                cre = nre;
            }
            i += len;
        }
        len *= 2;
    }
}

pub fn blur_defects_with(gray: &GrayImage, sharp_var: f64, threshold: f64) -> Vec<Defect> {
    let _ = (gray, sharp_var, threshold);
    blur_defects_with_topiq(gray, sharp_var, threshold, None)
}

/// Same as blur_defects_with, but also takes the TOPIQ-NR score (0-100) so the
/// heuristic and learned signals can be combined: flag if EITHER the native-crop
/// variance is in the blurry tail OR (topiq very low AND var below 60% of threshold).
pub fn blur_defects_with_topiq(
    gray: &GrayImage,
    sharp_var: f64,
    threshold: f64,
    topiq: Option<u8>,
) -> Vec<Defect> {
    let (w, h) = gray.dimensions();
    if w < 8 || h < 8 {
        return Vec::new();
    }
    let aniso = spectrum_anisotropy(gray);

    let mut out = Vec::new();
    // Calibration on the LX5 night set (native 256px center crop): blurry shots
    // (P1020160/61/62) at var 25–141, sharp at ≥320 → heuristic cut at 48% of
    // threshold (=144 at 256px). If TOPIQ-NR < 30 and var < 60% of threshold,
    // the learned model agrees it's the bottom tail → also flag.
    let heuristic_blurry = sharp_var < threshold * 0.48;
    let learned_blurry = matches!(topiq, Some(q) if q < 30) && sharp_var < threshold * 0.60;
    let blurry = heuristic_blurry || learned_blurry;
    if blurry && aniso > 1.15 { // FFT directional smear
        out.push(Defect {
            name: "motion-blur",
            severity: (((threshold - sharp_var) / threshold).clamp(0.0, 1.0) * 100.0) as u8,
            detail: format!("lap var {sharp_var:.0}, spectrum aniso {aniso:.2} (directional smear = unsteady shot)"),
        });
    } else if blurry {
        out.push(Defect {
            name: "defocus-blur",
            severity: (((threshold - sharp_var) / threshold).clamp(0.0, 1.0) * 100.0) as u8,
            detail: format!("lap var {sharp_var:.0}, isotropic (out of focus / missed focus)"),
        });
    }
    out
}

/// Run all defect checks. `analysis` ≤1024px color, `gray2048` ≤2048px grayscale.
/// `center_native` is a native-resolution center crop (no downscale) for true
/// pixel-level blur/noise measurement.
pub fn detect(analysis: &RgbImage, gray2048: &GrayImage, sharp_var: f64) -> Vec<Defect> {
    detect_with_center(analysis, gray2048, sharp_var, None)
}

pub fn detect_with_center_topiq(
    analysis: &RgbImage,
    gray2048: &GrayImage,
    sharp_var: f64,
    center_native: Option<&GrayImage>,
    topiq: Option<u8>,
) -> Vec<Defect> {
    let mut out = exposure_defects(analysis);
    if let Some(c) = center_native {
        let cv = crate::composition::sharpness::laplacian_variance(c);
        if let Some(d) = noise_defect(c) {
            out.push(d);
        }
        out.extend(blur_defects_with_topiq(c, cv, native_threshold(c), topiq));
        return out;
    }
    if let Some(d) = noise_defect(gray2048) {
        out.push(d);
    }
    out.extend(blur_defects(gray2048, sharp_var));
    out
}

fn native_threshold(gray: &GrayImage) -> f64 {
    let side = gray.dimensions().0.max(gray.dimensions().1) as f64;
    if side <= 512.0 {
        300.0
    } else {
        200.0 * (side / 2048.0).powi(2)
    }
}

pub fn detect_with_center(
    analysis: &RgbImage,
    gray2048: &GrayImage,
    sharp_var: f64,
    center_native: Option<&GrayImage>,
) -> Vec<Defect> {
    let mut out = exposure_defects(analysis);
    // Noise/blur measured on the native-res center crop when available (preserves
    // true motion blur / missed focus / ISO noise that downscaling smears).
    if let Some(c) = center_native {
        let cv = crate::composition::sharpness::laplacian_variance(c);
        if let Some(d) = noise_defect(c) {
            out.push(d);
        }
        out.extend(blur_defects(c, cv));
        return out;
    }
    if let Some(d) = noise_defect(gray2048) {
        out.push(d);
    }
    out.extend(blur_defects(gray2048, sharp_var));
    out
}

/// Native-resolution center crop (up to `size`×`size`) from an RGB image, as grayscale.
pub fn center_crop_gray(img: &RgbImage, size: u32) -> GrayImage {
    let (w, h) = img.dimensions();
    let side = size.min(w).min(h);
    let x0 = (w - side) / 2;
    let y0 = (h - side) / 2;
    let gray = image::imageops::grayscale(img);
    image::imageops::crop_imm(&gray, x0, y0, side, side).to_image()
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Luma, Rgb};

    #[test]
    fn blown_highlights_detected() {
        let mut img = RgbImage::from_pixel(100, 100, Rgb([255, 255, 255]));
        // left half blown, right half mid
        for y in 0..100u32 {
            for x in 50..100u32 {
                img.put_pixel(x, y, Rgb([255, 255, 255]));
            }
            for x in 0..50u32 {
                img.put_pixel(x, y, Rgb([120, 120, 120]));
            }
        }
        let d = exposure_defects(&img);
        assert!(d.iter().any(|x| x.name == "blown-highlights"), "{d:?}");
    }

    #[test]
    fn clean_image_no_exposure_defects() {
        let img = RgbImage::from_pixel(100, 100, Rgb([120, 120, 120]));
        assert!(exposure_defects(&img).is_empty());
    }

    #[test]
    fn noisy_vs_clean() {
        let clean = GrayImage::from_pixel(128, 128, Luma([128]));
        // pseudo-noise
        let mut noisy = GrayImage::new(128, 128);
        let mut seed = 12345u64;
        for y in 0..128u32 {
            for x in 0..128u32 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let v = ((seed >> 33) % 60) as u8;
                noisy.put_pixel(x, y, Luma([(128i32 + v as i32 - 30).clamp(0, 255) as u8]));
            }
        }
        let (cs, _) = noise_score(&clean);
        let (ns, _) = noise_score(&noisy);
        assert!(ns > cs, "noisy {ns} should exceed clean {cs}");
    }
}

/// Test-visible wrapper.
pub fn spectrum_anisotropy_pub(gray: &image::GrayImage) -> f64 {
    spectrum_anisotropy(gray)
}
