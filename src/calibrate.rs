//! `aescore calibrate` — evaluate the scorer against a dataset with mean opinion
//! scores (AVA-style). Input: a directory of images + meta.json ([{image_id, mos}]).
//! Prints Spearman/Pearson of overall vs MOS and per-stage correlations.
//!
//! This is the dev/eval entry point (PLAN.md §8); the shipped weights are the
//! calibrated defaults in composition::mod.

use std::path::Path;

use anyhow::{Context, Result};

use crate::composition::{self, ScoreInput};
use crate::decode;
use crate::models;

pub fn run(dir: &Path) -> Result<()> {
    let meta_path = dir.join("meta.json");
    let meta: Vec<serde_json::Value> = serde_json::from_str(
        &std::fs::read_to_string(&meta_path).with_context(|| format!("read {}", meta_path.display()))?,
    )?;

    let mut mos: Vec<f64> = Vec::new();
    let mut overall: Vec<f64> = Vec::new();
    let mut learned_v: Vec<f64> = Vec::new();
    let mut stage_scores: std::collections::HashMap<String, Vec<f64>> = Default::default();

    for m in &meta {
        let id = m["image_id"].as_str().unwrap_or("");
        let mos_v = m["mos"].as_f64().unwrap_or(0.0);
        let img_path = dir.join(format!("{id}.jpg"));
        if !img_path.is_file() {
            continue;
        }
        let decoded = match decode::decode(&img_path) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("skip {id}: {e}");
                continue;
            }
        };
        let analysis = decode::downscale_max(&decoded.rgb, 1024);
        let sharp_src = decode::downscale_max(&decoded.rgb, 2048);
        let gray = decode::to_gray(&sharp_src);

        let learned = models::clip_embed(&analysis)
            .ok()
            .and_then(|e| models::aesthetic_head(&e).ok())
            .map(|s| ((s - 1.0) / 9.0 * 100.0).round() as u8);

        let sharp_var = composition::sharpness::laplacian_variance(&gray);
        let defects = composition::defects::detect(&analysis, &gray, sharp_var);
        let report = composition::score_image(&ScoreInput {
            analysis: &analysis,
            full_gray: &gray,
            learned,
            defects: Some(defects),
        });

        mos.push(mos_v);
        overall.push(report.overall as f64);
        learned_v.push(learned.unwrap_or(50) as f64);
        for s in &report.stages {
            stage_scores.entry(s.name.to_string()).or_default().push(s.score as f64);
        }
        if mos.len() % 50 == 0 {
            eprintln!("{} images...", mos.len());
        }
    }

    let n = mos.len();
    println!("n = {n}");
    println!(
        "overall  vs MOS: spearman {:.3}  pearson {:.3}",
        spearman(&mos, &overall),
        pearson(&mos, &overall)
    );
    println!(
        "learned  vs MOS: spearman {:.3}",
        spearman(&mos, &learned_v)
    );
    let mut stages: Vec<_> = stage_scores.into_iter().collect();
    stages.sort_by(|a, b| {
        let sa = spearman(&mos, &a.1);
        let sb = spearman(&mos, &b.1);
        sb.abs().total_cmp(&sa.abs()) // total_cmp handles NaN without panicking
    });
    for (name, vals) in &stages {
        let s = spearman(&mos, vals);
        println!("  {name:<18} spearman {}", if s.is_nan() { "nan".to_string() } else { format!("{s:.3}") });
    }
    Ok(())
}

fn pearson(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len() as f64;
    let ma = a.iter().sum::<f64>() / n;
    let mb = b.iter().sum::<f64>() / n;
    let cov = a.iter().zip(b).map(|(x, y)| (x - ma) * (y - mb)).sum::<f64>();
    let va = a.iter().map(|x| (x - ma).powi(2)).sum::<f64>();
    let vb = b.iter().map(|x| (x - mb).powi(2)).sum::<f64>();
    if va <= 0.0 || vb <= 0.0 {
        f64::NAN
    } else {
        cov / (va * vb).sqrt()
    }
}

fn spearman(a: &[f64], b: &[f64]) -> f64 {
    pearson(&ranks(a), &ranks(b))
}

fn ranks(v: &[f64]) -> Vec<f64> {
    let mut idx: Vec<usize> = (0..v.len()).collect();
    idx.sort_by(|&i, &j| v[i].partial_cmp(&v[j]).unwrap());
    let mut r = vec![0.0; v.len()];
    let mut i = 0;
    while i < idx.len() {
        let mut j = i;
        while j + 1 < idx.len() && v[idx[j + 1]] == v[idx[i]] {
            j += 1;
        }
        let rank = (i + j) as f64 / 2.0 + 1.0;
        for k in i..=j {
            r[idx[k]] = rank;
        }
        i = j + 1;
    }
    r
}
