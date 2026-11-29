//! aescore — local AI aesthetic & composition scoring for photos.
//!
//! Phase 1: deterministic technical-quality + composition heuristics, XMP-only output.

pub mod calibrate;
pub mod cli;
pub mod composition;
pub mod decode;
pub mod discover;
pub mod download;
pub mod extract;
pub mod judge;
pub mod models;
pub mod pipeline;
pub mod xmp;

use anyhow::Result;
use clap::Parser;
use cli::Cli;

#[allow(dead_code)]
fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "aescore=info".into()),
        )
        .init();

    let cli = Cli::parse();
    cli.run()
}
