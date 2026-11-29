//! Command-line interface.

use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand, ValueEnum};

use crate::download;
use crate::pipeline::{self, PipelineConfig};

#[derive(Parser, Debug)]
#[command(name = "aescore", version, about = "Local aesthetic & composition scoring for photos (XMP sidecars)")]
pub struct Cli {
    #[command(subcommand)]
    pub command: Command,
}

#[derive(Subcommand, Debug)]
pub enum Command {
    /// Score photos and write results into XMP sidecars (created only if missing) or stdout/JSONL.
    Score {
        /// Files or directories to score (directories are scanned recursively).
        #[arg(required = true)]
        paths: Vec<PathBuf>,

        /// Output mode.
        #[arg(short, long, value_enum, default_value_t = Output::Xmp)]
        output: Output,

        /// Skip photos that have no .xmp sidecar yet (never create new sidecars).
        #[arg(long)]
        no_create: bool,

        /// Force re-scoring even if the sidecar already has an aescore score.
        #[arg(short, long)]
        force: bool,

        /// Dry run: compute scores, print them, write nothing.
        #[arg(long)]
        dry_run: bool,

        /// Number of worker threads (default: min(8, cores)).
        #[arg(short, long)]
        workers: Option<usize>,

        /// Mark photos below --reject-threshold as rejected (xmp:Rating=-1).
        #[arg(long, requires = "reject_threshold")]
        reject_low: bool,

        /// Score threshold (0-100) below which a photo is rejected with --reject-low.
        #[arg(long)]
        reject_threshold: Option<u8>,

        /// Print a human-readable per-metric breakdown for each photo.
        #[arg(long)]
        explain: bool,

        /// Decode RAW files fully (demosaic) instead of using the embedded JPEG
        /// preview. Slower (~1-2 s/RAW) but scores the true sensor data.
        #[arg(long)]
        full_raw: bool,

        /// VLM judge mode: after scoring, re-score the top N images with a local
        /// quantized VLM and attach a natural-language rationale (feature `judge`).
        #[arg(long, requires = "top")]
        judge: bool,

        /// Top N images to pass through the VLM judge.
        #[arg(long)]
        top: Option<usize>,

        /// Verbose logging.
        #[arg(short, long, action = clap::ArgAction::Count)]
        verbose: u8,
    },
    /// Evaluate scores against an AVA-style dataset dir (images + meta.json with mos).
    Calibrate {
        /// Dataset directory.
        dir: PathBuf,
    },
    /// Download / verify ONNX model files into the cache dir.
    Models {
        #[command(subcommand)]
        action: ModelsAction,
    },
    /// Watch folders and score newly arrived / changed images (updates .xmp sidecars live).
    Watch {
        /// Directories to watch (recursive).
        #[arg(required = true)]
        paths: Vec<PathBuf>,

        /// Skip photos that have no .xmp sidecar yet.
        #[arg(long)]
        no_create: bool,

        /// Force re-scoring of files that already have an aescore score.
        #[arg(short, long)]
        force: bool,

        /// Worker threads.
        #[arg(short, long)]
        workers: Option<usize>,
    },
}

#[derive(Subcommand, Debug)]
pub enum ModelsAction {
    /// Download all models (optionally filtered by name substring).
    Download {
        /// Only download models whose name contains this substring.
        filter: Option<String>,
    },
}

#[derive(Clone, Copy, Debug, ValueEnum)]
pub enum Output {
    /// XMP sidecars (default): merge into existing .xmp, create only if missing.
    Xmp,
    /// JSON lines to stdout (no writes).
    Jsonl,
    /// Human-readable lines to stdout (no writes).
    Stdout,
}

impl Cli {
    pub fn run(&self) -> Result<()> {
        match &self.command {
            Command::Score {
                paths,
                output,
                no_create,
                force,
                dry_run,
                workers,
                reject_low,
                reject_threshold,
                explain,
                judge,
                top,
                full_raw,
                verbose,
            } => {
                if *verbose >= 2 {
                    tracing::debug!("verbose debug logging enabled");
                }
                let config = PipelineConfig {
                    output: *output,
                    no_create: *no_create,
                    force: *force,
                    dry_run: *dry_run,
                    workers: *workers,
                    reject_low: *reject_low,
                    reject_threshold: reject_threshold.unwrap_or(30),
                    explain: *explain,
                    judge: *judge,
                    top: *top,
                    full_raw: *full_raw,
                };
                pipeline::run_score(paths, &config)
            }
            Command::Calibrate { dir } => crate::calibrate::run(dir),
            Command::Models { action } => match action {
                ModelsAction::Download { filter } => download::run(filter.as_deref()),
            },
            Command::Watch {
                paths,
                no_create,
                force,
                workers,
            } => {
                let config = PipelineConfig {
                    output: Output::Xmp,
                    no_create: *no_create,
                    force: *force,
                    dry_run: false,
                    workers: *workers,
                    reject_low: false,
                    reject_threshold: 30,
                    explain: false,
                    judge: false,
                    top: None,
                    full_raw: false,
                };
                pipeline::run_watch(paths, &config)
            }
        }
    }
}
