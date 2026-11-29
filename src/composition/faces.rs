//! Face prominence: YuNet detection → size, position (thirds), count.

use image::RgbImage;

use super::StageOutput;

pub fn face_prominence(img: &RgbImage) -> StageOutput {
    match crate::models::detect_faces(img) {
        Ok(faces) => score_faces(&faces),
        Err(e) => {
            tracing::debug!("yunet failed ({e})");
            StageOutput {
                name: "faces",
                score: 50,
                reason: "face model unavailable".into(),
            }
        }
    }
}

fn score_faces(faces: &[crate::models::Face]) -> StageOutput {
    if faces.is_empty() {
        return StageOutput {
            name: "faces",
            score: 55, // no faces is neutral, not bad
            reason: "no faces detected".into(),
        };
    }
    let main = faces.iter().max_by(|a, b| (a.w * a.h).partial_cmp(&(b.w * b.h)).unwrap()).unwrap();
    let area = main.w * main.h; // normalized 0..1
    // Ideal face area ~ 2%–15% of frame.
    let size_score = if area < 0.005 {
        30.0
    } else if area > 0.30 {
        55.0
    } else if (0.02..=0.15).contains(&area) {
        95.0
    } else {
        75.0
    };
    // Position: distance of face center to nearest third intersection.
    let cx = main.x + main.w / 2.0;
    let cy = main.y + main.h / 2.0;
    let thirds = [(1.0 / 3.0, 1.0 / 3.0), (2.0 / 3.0, 1.0 / 3.0), (1.0 / 3.0, 2.0 / 3.0), (2.0 / 3.0, 2.0 / 3.0)];
    let d = thirds.iter().map(|(tx, ty)| ((cx - tx).powi(2) + (cy - ty).powi(2)).sqrt()).fold(f32::INFINITY, f32::min);
    let pos_score = (100.0 * (1.0 - d / 0.5)).clamp(0.0, 100.0);
    let count_bonus = if faces.len() == 1 { 10.0 } else { 0.0 }; // single clear subject

    let score = ((0.5 * size_score + 0.4 * pos_score + count_bonus)).clamp(0.0, 100.0) as u8;
    StageOutput {
        name: "faces",
        score,
        reason: format!(
            "{} face(s), main area {:.1}%, center ({:.2},{:.2})",
            faces.len(),
            area * 100.0,
            cx,
            cy
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::Face;

    #[test]
    fn third_placed_face_scores_high() {
        let f = vec![Face { x: 2.0 / 3.0 - 0.05, y: 1.0 / 3.0 - 0.05, w: 0.1, h: 0.1, score: 0.9 }];
        let out = score_faces(&f);
        assert!(out.score >= 70, "got {}", out.score);
    }

    #[test]
    fn no_faces_neutral() {
        assert_eq!(score_faces(&[]).score, 55);
    }
}
