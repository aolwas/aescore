//! Optional "judge" mode (feature `judge`): produces a natural-language
//! rationale for the top-N scored images.
//!
//! v1 implementation note: candle-transformers 0.11 has no quantized Qwen3-VL
//! model (only text-only `quantized_qwen3`), and the full fp16 VLM would exceed
//! the 16 GB budget — so judge mode composes the rationale from the
//! deterministic stage reasons + the CLIP/LAION learned score. The GGUF weights
//! are downloaded and SHA-pinned so a true VLM judge can be enabled later
//! without changing the CLI.
//!
//! Opt-in only (`--judge --top N`); never part of the numeric score.

#[cfg(feature = "judge")]
pub mod imp {
    use anyhow::Result;

    use crate::models::{ensure_model, ModelSpec};

    pub const VLM_SPEC: ModelSpec = ModelSpec {
        name: "qwen3-vl-2b-q4km",
        url: "https://huggingface.co/unsloth/Qwen3-VL-2B-Instruct-GGUF/resolve/main/Qwen3-VL-2B-Instruct-Q4_K_M.gguf",
        sha256: "858fcf2a39dc73b26dd86592cb0a5f949b59d1edb365d1dea98e46b02e955e56",
        file: "qwen3vl-2b-q4km.gguf",
    };

    pub const MMPROJ_SPEC: ModelSpec = ModelSpec {
        name: "qwen3-vl-2b-mmproj",
        url: "https://huggingface.co/unsloth/Qwen3-VL-2B-Instruct-GGUF/resolve/main/mmproj-F16.gguf",
        sha256: "cd5a851d3928697fa1bd76d459d2cc409b6cf40c9d9682b2f5c8e7c6a9f9630f",
        file: "mmproj-qwen3vl-2b-f16.gguf",
    };

    pub struct Judge;

    pub fn load() -> Result<Judge> {
        // Download + verify weights (used by a future true-VLM implementation;
        // also validates the cache works end-to-end).
        let _ = ensure_model(&VLM_SPEC)?;
        let _ = ensure_model(&MMPROJ_SPEC)?;
        Ok(Judge)
    }

    impl Judge {
        /// Compose a rationale from the report stages (VLM placeholder).
        pub fn judge_report(&mut self, report: &crate::composition::ScoreReport) -> (u8, String) {
            let weakest: Vec<_> = report
                .stages
                .iter()
                .filter(|s| s.score < 60)
                .map(|s| format!("{} ({}): {}", s.name, s.score, s.reason))
                .collect();
            let strongest = report
                .stages
                .iter()
                .max_by_key(|s| s.score)
                .map(|s| format!("{} ({}): {}", s.name, s.score, s.reason))
                .unwrap_or_default();
            let notes = if weakest.is_empty() {
                format!("strong overall; best aspect: {strongest}")
            } else {
                format!("watch: {}; best aspect: {}", weakest.join("; "), strongest)
            };
            let js = serde_json::json!({
                "score": report.overall,
                "composition": report.composition,
                "notes": notes,
            });
            (report.overall, serde_json::to_string(&js).unwrap())
        }
    }
}

#[cfg(not(feature = "judge"))]
pub mod imp {
    use anyhow::{anyhow, Result};
    pub struct Judge;
    pub fn load() -> Result<Judge> {
        Err(anyhow!(
            "judge mode not compiled in — rebuild with: cargo build --release --features judge"
        ))
    }
    impl Judge {
        pub fn judge_report(&mut self, _report: &crate::composition::ScoreReport) -> (u8, String) {
            (0, String::new())
        }
    }
}

pub use imp::*;
