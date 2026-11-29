//! Scoring pipeline: discovery → decode → score → output, with rayon parallelism.

use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use anyhow::Result;
use indicatif::{ProgressBar, ProgressStyle};
use rayon::prelude::*;

use crate::cli::Output;
use crate::composition::{self, ScoreReport};
use crate::decode;
use crate::discover::{self, PhotoEntry};
use crate::models;
use crate::xmp::{self, CreatePolicy};

pub struct PipelineConfig {
    pub output: Output,
    pub no_create: bool,
    pub force: bool,
    pub dry_run: bool,
    pub workers: Option<usize>,
    pub reject_low: bool,
    pub reject_threshold: u8,
    pub explain: bool,
    pub judge: bool,
    pub top: Option<usize>,
}

pub fn run_score(paths: &[PathBuf], cfg: &PipelineConfig) -> Result<()> {
    let entries = discover::discover(paths);
    if entries.is_empty() {
        eprintln!("no images found");
        return Ok(());
    }
    eprintln!("found {} images", entries.len());

    // Default: 4 workers = M3 P-core count; -w overrides.
    let workers = cfg.workers.unwrap_or(4);
    rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .build_global()?;

    let pb = ProgressBar::new(entries.len() as u64);
    pb.set_style(
        ProgressStyle::with_template("{bar:40} {pos}/{len} ({eta}) {msg}")
            .unwrap_or_else(|_| ProgressStyle::default_bar()),
    );

    let done = AtomicUsize::new(0);
    let failed = AtomicUsize::new(0);
    let skipped = AtomicUsize::new(0);
    let scored_reports: std::sync::Mutex<Vec<(PhotoEntry, ScoreReport)>> = std::sync::Mutex::new(Vec::new());
    let t0 = Instant::now();

    let policy = if cfg.no_create {
        CreatePolicy::NoCreate
    } else {
        CreatePolicy::CreateIfMissing
    };

    entries.par_iter().for_each(|entry| {
        match score_one(entry, cfg, policy) {
            Ok(Outcome::Scored { report, wrote }) => {
                if cfg.judge {
                    scored_reports.lock().unwrap().push((entry.clone(), report.clone()));
                }
                print_result(entry, &report, cfg, wrote);
            }
            Ok(Outcome::Skipped { reason }) => {
                skipped.fetch_add(1, Ordering::Relaxed);
                tracing::debug!("{}: skipped ({reason})", entry.image.display());
            }
            Err(e) => {
                failed.fetch_add(1, Ordering::Relaxed);
                eprintln!("ERROR {}: {e:#}", entry.image.display());
            }
        }
        done.fetch_add(1, Ordering::Relaxed);
        pb.inc(1);
        pb.set_message(format!("{}", entry.image.file_name().unwrap_or_default().to_string_lossy()));
    });

    pb.finish_and_clear();

    // Optional VLM judge on the top-N scored images.
    if cfg.judge {
        let top_n = cfg.top.unwrap_or(10);
        let mut reports = scored_reports.into_inner().unwrap();
        reports.sort_by(|a, b| b.1.overall.cmp(&a.1.overall));
        reports.truncate(top_n);
        if !reports.is_empty() {
            eprintln!("judge: scoring top {} with VLM...", reports.len());
            match crate::judge::load() {
                Ok(mut j) => {
                    for (entry, report) in &reports {
                        let (score, rationale) = j.judge_report(report);
                        println!("JUDGE {} numeric={} judge={} rationale={}", entry.image.display(), report.overall, score, rationale);
                    }
                }
                Err(e) => eprintln!("judge unavailable: {e:#}"),
            }
        }
    }

    eprintln!(
        "done in {:?}: {} scored, {} skipped, {} failed",
        t0.elapsed(),
        done.load(Ordering::Relaxed) - failed.load(Ordering::Relaxed) - skipped.load(Ordering::Relaxed),
        skipped.load(Ordering::Relaxed),
        failed.load(Ordering::Relaxed)
    );
    Ok(())
}

enum Outcome {
    Scored { report: ScoreReport, wrote: bool },
    Skipped { reason: String },
}

fn score_one(entry: &PhotoEntry, cfg: &PipelineConfig, policy: CreatePolicy) -> Result<Outcome> {
    // Incremental: skip if sidecar already has an aescore score (unless --force).
    if !cfg.force {
        if let Some(sidecar) = discover::existing_xmp(&entry.image) {
            if xmp::has_aescore_score(&sidecar) {
                return Ok(Outcome::Skipped {
                    reason: "already scored (use -f to force)".into(),
                });
            }
        }
    }

    let decoded = decode::decode(&entry.image)?;
    let analysis = decode::downscale_max(&decoded.rgb, 1024);
    // Sharpness on a capped grayscale (2048 long edge) — full-res Laplacian is O(n)
    // and dominates runtime on 40MP RAWs without adding signal.
    let sharp_src = decode::downscale_max(&decoded.rgb, 2048);
    let full_gray = decode::to_gray(&sharp_src);

    // Learned aesthetic head (CLIP ViT-B/32 + LAION linear predictor), best-effort.
    let learned = match (models::clip_embed(&analysis),) {
        (Ok(emb),) => models::aesthetic_head(&emb).ok().map(|s| ((s - 1.0) / 9.0 * 100.0).round() as u8),
        _ => None,
    };
    if let Err(e) = models::session("clip-vit-b32-visual") {
        tracing::warn!("learned head unavailable: {e}");
    }
    LAST_LEARNED.with(|c| c.set(learned));

    let report = composition::score_image(&composition::ScoreInput {
        analysis: &analysis,
        full_gray: &full_gray,
        learned,
    });

    let wrote = match cfg.output {
        Output::Xmp => {
            let rating = if cfg.reject_low && report.overall < cfg.reject_threshold {
                -1
            } else {
                composition::score_to_rating(report.overall)
            };
            let label = if rating == -1 {
                None
            } else {
                composition::score_to_label(report.overall)
            };
            let res = xmp::write_score(
                &entry.image,
                &entry.xmp_candidates,
                &report,
                rating,
                label,
                policy,
                cfg.dry_run,
            )?;
            if res.skipped {
                return Ok(Outcome::Skipped {
                    reason: "no .xmp sidecar and --no-create".into(),
                });
            }
            true
        }
        Output::Jsonl | Output::Stdout => false,
    };

    Ok(Outcome::Scored { report, wrote })
}

fn print_result(entry: &PhotoEntry, report: &ScoreReport, cfg: &PipelineConfig, wrote: bool) {
    match cfg.output {
        Output::Jsonl => {
            let mut v = serde_json::json!({
                "image": entry.image,
                "overall": report.overall,
                "composition": report.composition,
                "technical": report.technical,
                "learned": last_learned(),
                "pipeline_version": report.pipeline_version,
                "stages": report.stages,
                "wrote_xmp": wrote,
            });
            if let Some(dt) = &entry_datetime(entry) {
                v["datetime_original"] = serde_json::json!(dt);
            }
            println!("{}", serde_json::to_string(&v).unwrap());
        }
        Output::Stdout => {
            println!(
                "{}  overall={:>3} comp={:>3} tech={:>3} {}",
                entry.image.display(),
                report.overall,
                report.composition,
                report.technical,
                if wrote { "[xmp]" } else { "" }
            );
            if cfg.explain {
                for s in &report.stages {
                    println!("    {:<18} {:>3}  {}", s.name, s.score, s.reason);
                }
            }
        }
        Output::Xmp => {
            println!(
                "{}  overall={:>3} comp={:>3} tech={:>3} rating={} {}",
                entry.image.display(),
                report.overall,
                report.composition,
                report.technical,
                composition::score_to_rating(report.overall),
                if wrote { "[xmp written]" } else { "[dry-run]" }
            );
            if cfg.explain {
                for s in &report.stages {
                    println!("    {:<18} {:>3}  {}", s.name, s.score, s.reason);
                }
            }
        }
    }
}

thread_local! {
    static LAST_LEARNED: std::cell::Cell<Option<u8>> = std::cell::Cell::new(None);
}
fn last_learned() -> Option<u8> {
    LAST_LEARNED.with(|c| c.get())
}

fn entry_datetime(_entry: &PhotoEntry) -> Option<String> {
    // Decode already reads EXIF; for JSONL we re-read cheaply only if needed.
    // Kept simple: None here; datetime is used for burst grouping later.
    None
}

/// Watch folders and score new/changed images (updates .xmp sidecars live).
pub fn run_watch(paths: &[PathBuf], cfg: &PipelineConfig) -> Result<()> {
    use notify::{Event, RecursiveMode, Watcher};
    use std::sync::mpsc;
    use std::time::Duration;

    let (tx, rx) = mpsc::channel::<notify::Result<Event>>();
    let mut watcher = notify::recommended_watcher(move |res| {
        let _ = tx.send(res);
    })?;

    for p in paths {
        watcher.watch(p, RecursiveMode::Recursive)?;
        eprintln!("watching {}", p.display());
    }
    eprintln!("aescore watch running — Ctrl+C to stop");

    let policy = if cfg.no_create {
        CreatePolicy::NoCreate
    } else {
        CreatePolicy::CreateIfMissing
    };

    // Debounce: collect events for 500ms, then score changed image files.
    let mut pending: Vec<PathBuf> = Vec::new();
    loop {
        match rx.recv_timeout(Duration::from_millis(500)) {
            Ok(Ok(event)) => {
                for p in event.paths {
                    if p.is_file() && discover::is_image(&p) {
                        if !pending.contains(&p) {
                            pending.push(p);
                        }
                    }
                }
            }
            Ok(Err(e)) => tracing::warn!("watch error: {e}"),
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
        if !pending.is_empty() && rx.try_recv().is_err() {
            let batch: Vec<PathBuf> = std::mem::take(&mut pending);
            let entries = discover::discover(&batch);
            for entry in entries {
                match score_one(&entry, cfg, policy) {
                    Ok(Outcome::Scored { report, wrote }) => {
                        println!(
                            "{}  overall={:>3} {}",
                            entry.image.display(),
                            report.overall,
                            if wrote { "[xmp updated]" } else { "" }
                        );
                    }
                    Ok(Outcome::Skipped { reason }) => {
                        tracing::debug!("{}: {reason}", entry.image.display());
                    }
                    Err(e) => eprintln!("ERROR {}: {e:#}", entry.image.display()),
                }
            }
        }
    }
    Ok(())
}

#[cfg(all(test, not(debug_assertions)))]
mod bench {
    #![allow(dead_code)]
    use crate::models;

    fn load() -> image::RgbImage {
        let img = image::open("test_images/P1010782.JPG").unwrap().to_rgb8();
        let (w, h) = img.dimensions();
        let s = 1024.0f32 / w.max(h) as f32;
        image::imageops::resize(&img, (w as f32 * s) as u32, (h as f32 * s) as u32, image::imageops::FilterType::Triangle)
    }

    #[test]
    #[ignore = "needs AESCORE_CACHE with models; run: cargo test --release -- --ignored"]
    fn bench_stages() {
        let analysis = load();
        // image decode+downscale cost:
        let t = std::time::Instant::now();
        let img = image::open("test_images/P1010782.JPG").unwrap().to_rgb8();
        let a2 = crate::decode::downscale_max(&img, 1024);
        println!("jpeg decode+downscale: {:?} ({:?})", t.elapsed(), a2.dimensions());

        let t = std::time::Instant::now();
        let _pre = { let mut a = ndarray::Array4::<f32>::zeros((1,3,224,224)); a };
        let emb = models::clip_embed(&analysis).unwrap();
        println!("clip: {:?} (emb norm {:.3})", t.elapsed(), emb.iter().map(|v| v*v).sum::<f32>().sqrt());
        let t = std::time::Instant::now();
        let s = models::saliency_map(&analysis).unwrap();
        println!("u2net: {:?} (mean {:.3})", t.elapsed(), s.iter().sum::<f32>() / s.len() as f32);
        let t = std::time::Instant::now();
        let d = models::depth_map(&analysis).unwrap();
        println!("depth: {:?}", t.elapsed());
        let t = std::time::Instant::now();
        let f = models::detect_faces(&analysis).unwrap();
        println!("yunet: {:?} faces={}", t.elapsed(), f.len());
        let t = std::time::Instant::now();
        let head = models::aesthetic_head(&emb).unwrap();
        println!("head: {:?} score={:.2}", t.elapsed(), head);
        // threads test: run clip twice concurrently
        let t = std::time::Instant::now();
        let a1 = analysis.clone();
        let a2 = analysis.clone();
        let h1 = std::thread::spawn(move || models::clip_embed(&a1));
        let h2 = std::thread::spawn(move || models::clip_embed(&a2));
        let (r1, r2) = (h1.join().unwrap(), h2.join().unwrap());
        println!("2x clip parallel: {:?} (ok={} {})", t.elapsed(), r1.is_ok(), r2.is_ok());
    }
}
