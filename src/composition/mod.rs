//! Composition & technical-quality metrics and score fusion.
//!
//! Phase 1: deterministic heuristics only (no learned model yet).

pub mod color;
pub mod defects;
pub mod depth_sep;
pub mod exposure;
pub mod faces;
pub mod lines;
pub mod negative_space;
pub mod saliency;
pub mod sharpness;
pub mod thirds;

use serde::Serialize;

/// Pipeline version: bump on any metric or weight change (invalidates cached scores in XMP).
pub const PIPELINE_VERSION: u32 = 6;

/// One metric's output: a 0–100 sub-score plus a short human-readable reason.
#[derive(Debug, Clone, Serialize)]
pub struct StageOutput {
    pub name: &'static str,
    pub score: u8,
    pub reason: String,
}

/// Full scoring result for one photo.
#[derive(Debug, Clone, Serialize)]
pub struct ScoreReport {
    pub overall: u8,
    pub composition: u8,
    pub technical: u8,
    pub stages: Vec<StageOutput>,
    pub defects: Vec<defects::Defect>,
    pub pipeline_version: u32,
}

// Fusion weights (sum to 1.0). Calibrated on a 400-image AVA sample by grid
// search over Spearman vs MOS (best 0.80/0.00/0.20, CV ~0.21); the learned
// CLIP+LAION head carries most of the signal on AVA, with technical quality
// (sharpness/exposure) as a useful guardrail. Composition metrics remain in
// the report for explainability and RapidRAW tag search. Full-AVA recalibration
// is PLAN.md §8 phase work.
const W_LEARNED: f64 = 0.80;
const W_COMPOSITION: f64 = 0.00;
const W_TECHNICAL: f64 = 0.20;

/// Inputs to the full scoring pipeline.
pub struct ScoreInput<'a> {
    /// Analysis image (long edge <= 1024).
    pub analysis: &'a image::RgbImage,
    /// Full-res grayscale for sharpness.
    pub full_gray: &'a image::GrayImage,
    /// Learned aesthetic score 0-100 from the CLIP+LAION head (if available).
    pub learned: Option<u8>,
    /// Pre-computed defect list (exposure/noise/blur), if the pipeline ran it.
    pub defects: Option<Vec<defects::Defect>>,
}

/// Run all stages and fuse into a report.
pub fn score_image(input: &ScoreInput) -> ScoreReport {
    let mut stages: Vec<StageOutput> = Vec::new();

    let sal_data = saliency::get_map(input.analysis);
    let sal = saliency::saliency_metrics_from_map(&sal_data);
    let thirds = thirds::subject_placement_with_saliency(input.analysis, &sal_data.map);
    let lines = lines::horizon_and_leading(input.analysis);
    let depth = depth_sep::depth_separation(input.analysis, &sal_data);
    let faces = faces::face_prominence(input.analysis);
    let negspace = negative_space::negative_space_with_saliency(input.analysis, &sal_data.map);
    let color_stage = color::color_harmony(input.analysis);
    let exposure = exposure::exposure_quality(input.analysis);
    let sharp = sharpness::sharpness(input.full_gray);

    let composition_stages = [&thirds, &lines, &depth, &faces, &negspace, &color_stage];
    let technical_stages = [&exposure, &sharp];

    let composition = weighted_avg(composition_stages.iter().map(|s| s.score));
    let technical = weighted_avg(technical_stages.iter().map(|s| s.score));

    let overall = match input.learned {
        Some(l) => {
            (W_LEARNED * l as f64 + W_COMPOSITION * composition as f64 + W_TECHNICAL * technical as f64)
                .round() as u8
        }
        None => {
            // Without the learned head, renormalize composition/technical.
            ((W_COMPOSITION * composition as f64 + W_TECHNICAL * technical as f64)
                / (W_COMPOSITION + W_TECHNICAL))
                .round() as u8
        }
    };

    stages.extend_from_slice(&[sal, thirds, lines, depth, faces, negspace, color_stage, exposure, sharp]);

    // Defect detection (operator mistakes): needs the raw Laplacian variance, so
    // recompute cheaply here from the sharpness stage is not possible — pipeline passes it in.
    let defects = input.defects.clone().unwrap_or_default();

    ScoreReport {
        overall: overall.clamp(0, 100),
        composition,
        technical,
        stages,
        defects,
        pipeline_version: PIPELINE_VERSION,
    }
}

fn weighted_avg<'a, I: Iterator<Item = u8> + 'a>(scores: I) -> u8 {
    let v: Vec<u8> = scores.collect();
    if v.is_empty() {
        return 50;
    }
    (v.iter().map(|&s| s as u64).sum::<u64>() / v.len() as u64) as u8
}

/// Map an overall 0–100 score to an XMP star rating 0–5.
pub fn score_to_rating(overall: u8) -> i8 {
    match overall {
        0..=19 => 0,
        20..=39 => 1,
        40..=59 => 2,
        60..=74 => 3,
        75..=89 => 4,
        _ => 5,
    }
}

/// Map an overall 0–100 score to an XMP color label.
pub fn score_to_label(overall: u8) -> Option<&'static str> {
    match overall {
        85..=100 => Some("Blue"),
        70..=84 => Some("Green"),
        50..=69 => Some("Yellow"),
        30..=49 => Some("Orange"),
        1..=29 => Some("Red"),
        _ => None,
    }
}

/// Score-bucket tag for dc:subject search filtering in RapidRAW.
pub fn score_bucket_tag(overall: u8) -> String {
    match overall {
        90..=100 => "aescore-90+".to_string(),
        70..=89 => "aescore-70-89".to_string(),
        50..=69 => "aescore-50-69".to_string(),
        30..=49 => "aescore-30-49".to_string(),
        _ => "aescore-0-29".to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rating_mapping() {
        assert_eq!(score_to_rating(0), 0);
        assert_eq!(score_to_rating(25), 1);
        assert_eq!(score_to_rating(50), 2);
        assert_eq!(score_to_rating(65), 3);
        assert_eq!(score_to_rating(80), 4);
        assert_eq!(score_to_rating(95), 5);
    }

    #[test]
    fn label_mapping() {
        assert_eq!(score_to_label(95), Some("Blue"));
        assert_eq!(score_to_label(75), Some("Green"));
        assert_eq!(score_to_label(55), Some("Yellow"));
        assert_eq!(score_to_label(35), Some("Orange"));
        assert_eq!(score_to_label(10), Some("Red"));
        assert_eq!(score_to_label(0), None);
    }
}
