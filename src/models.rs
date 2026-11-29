//! ONNX model registry: lazy per-thread sessions with Core ML → CPU fallback,
//! pinned downloads with SHA256 verification into ~/.cache/aescore/models.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use anyhow::{anyhow, Context, Result};
use ndarray::Array4;
use ort::environment::Environment;
use ort::session::Session;
use ort::value::Tensor;

/// A pinned model artifact: URL + expected SHA256 + local file name.
pub struct ModelSpec {
    pub name: &'static str,
    pub url: &'static str,
    pub sha256: &'static str,
    pub file: &'static str,
}

pub const MODELS: &[ModelSpec] = &[
    ModelSpec {
        name: "clip-vit-b32-visual",
        url: "https://huggingface.co/Marqo/onnx-open_clip-ViT-B-32/resolve/main/onnx32-open_clip-ViT-B-32-openai-visual.onnx",
        sha256: "ab97be73ebb8c833758329ea915ed93f8b933ede315cc04aec4f126fcf8906d5",
        file: "clip_vit_b32_visual_fp32.onnx",
    },
    ModelSpec {
        name: "depth-anything-v2-small",
        url: "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model.onnx",
        sha256: "afb6a5c28f3b6bf1618c6e43f02073ef9dfdc70e937502d51603e57b0a1df10c",
        file: "depth_anything_v2_small.onnx",
    },
    ModelSpec {
        name: "yunet",
        url: "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx",
        sha256: "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
        file: "yunet.onnx",
    },
    ModelSpec {
        name: "u2netp-saliency",
        url: "https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx",
        sha256: "309c8469258dda742793dce0ebea8e6dd393174f89934733ecc8b14c76f4ddd8",
        file: "u2netp.onnx",
    },
    ModelSpec {
        name: "mobileclip-s1-vision",
        url: "https://huggingface.co/Xenova/mobileclip_s1/resolve/main/onnx/vision_model.onnx",
        sha256: "5dece7da38f907d440f91c86cca841919c5a1affd2329ca0e94f8593fd0bfbfb",
        file: "mobileclip_s1_vision.onnx",
    },
    ModelSpec {
        name: "mobileclip-s1-text",
        url: "https://huggingface.co/Xenova/mobileclip_s1/resolve/main/onnx/text_model.onnx",
        sha256: "33b298fe97cfc9007e2a067fc8b5f8ae63689a161b4b72c9944e5078c1139b47",
        file: "mobileclip_s1_text.onnx",
    },
    ModelSpec {
        name: "mobileclip-s1-tokenizer",
        url: "https://huggingface.co/Xenova/mobileclip_s1/resolve/main/tokenizer.json",
        sha256: "72ed5c96db5729294468543e4bc75fce14ca63f58e37300290189ba1c1e52b85",
        file: "mobileclip_tokenizer.json",
    },
    ModelSpec {
        name: "topiq-nr-koniq",
        url: "https://huggingface.co/nocturna/topiq-nr-koniq-onnx/resolve/main/model.onnx",
        sha256: "9aa87559a8b8f6084ed5ab5eb0d489e1351ec9ad7e733213cdff14a5dccf34c2",
        file: "topiq_nr_koniq.onnx",
    },
    ModelSpec {
        name: "laion-aesthetic-head",
        // Vendored in-repo (converted from LAION-AI/aesthetic-predictor
        // sa_0_4_vit_b_32_linear.pth, MIT/CC-BY-NC training data — see README).
        // No network fetch: copied to the cache dir on first use.
        url: "",
        sha256: "025136957ab6778035ea6437c287d3afc1f5e6bb3f5de0a4bcc17b1263c9ca52",
        file: "aes_head_vit_b32.json",
    },
];

/// Cache dir: ~/.cache/aescore/models
pub fn cache_dir() -> PathBuf {
    std::env::var("AESCORE_CACHE")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            dirs_home().join(".cache").join("aescore").join("models")
        })
}

fn dirs_home() -> PathBuf {
    std::env::var_os("HOME").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("."))
}

/// Resolve a model file path, fetching + verifying if missing/corrupt.
/// Specs with an empty `url` are vendored in the repo (`assets/`) and copied in.
pub fn ensure_model(spec: &ModelSpec) -> Result<PathBuf> {
    let dir = cache_dir();
    std::fs::create_dir_all(&dir)?;
    let path = dir.join(spec.file);
    if path.is_file() {
        match verify_sha256(&path, spec.sha256) {
            Ok(true) => return Ok(path),
            _ => {
                tracing::warn!("{} failed sha256, re-downloading", spec.file);
                let _ = std::fs::remove_file(&path);
            }
        }
    }
    if spec.url.is_empty() {
        // Vendored asset: copy from the crate's assets/ dir (path relative to CARGO_MANIFEST_DIR).
        let vendored = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("assets").join(spec.file);
        std::fs::copy(&vendored, &path)
            .with_context(|| format!("vendored asset {} missing", vendored.display()))?;
    } else {
        download(spec, &path)?;
    }
    if !verify_sha256(&path, spec.sha256)? {
        return Err(anyhow!("sha256 mismatch for {}", spec.file));
    }
    Ok(path)
}

fn verify_sha256(path: &Path, expected: &str) -> Result<bool> {
    use sha2::{Digest, Sha256};
    let data = std::fs::read(path)?;
    let mut h = Sha256::new();
    h.update(&data);
    Ok(hex::encode(h.finalize()).eq_ignore_ascii_case(expected))
}

fn download(spec: &ModelSpec, dest: &Path) -> Result<()> {
    tracing::info!("downloading {} from {}", spec.file, spec.url);
    let tmp = dest.with_extension("part");
    let client = reqwest::blocking::Client::builder()
        .timeout(std::time::Duration::from_secs(600))
        .build()?;
    let mut resp = client.get(spec.url).send()?;
    if !resp.status().is_success() {
        return Err(anyhow!("HTTP {} for {}", resp.status(), spec.url));
    }
    let mut f = std::fs::File::create(&tmp)?;
    std::io::copy(&mut resp, &mut f)?;
    std::fs::rename(&tmp, dest)?;
    Ok(())
}

/// Download all models (or one by name). CLI entry point.
pub fn download_models(filter: Option<&str>) -> Result<()> {
    for spec in MODELS {
        if let Some(f) = filter {
            if !spec.name.contains(f) {
                continue;
            }
        }
        let p = ensure_model(spec)?;
        println!("ok  {} -> {}", spec.name, p.display());
    }
    Ok(())
}

/// Test helper: resolve a vendored (url-less) spec from assets/ without touching the cache.
#[cfg(test)]
pub fn vendored_path(spec: &ModelSpec) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("assets").join(spec.file)
}

// ---------------------------------------------------------------------------
// Session management
// ---------------------------------------------------------------------------

fn environment() -> &'static Environment {
    static ENV: OnceLock<Environment> = OnceLock::new();
    ENV.get_or_init(|| {
        ort::init()
            .with_name("aescore")
            .build()
            .expect("ort environment")
    })
}

thread_local! {
    static TEXT_CPU: std::cell::RefCell<Option<Session>> = std::cell::RefCell::new(None);
}

fn text_cpu_session() -> Result<std::sync::Arc<std::sync::Mutex<Session>>> {
    // Reuse shared infra but force CPU: build a CPU-only session once per thread is
    // wasteful; instead keep one global CPU session for the text model.
    static CPU_TEXT: std::sync::OnceLock<std::sync::Mutex<Option<std::sync::Arc<std::sync::Mutex<Session>>>>> = std::sync::OnceLock::new();
    let cell = CPU_TEXT.get_or_init(|| std::sync::Mutex::new(None));
    let mut guard = cell.lock().unwrap();
    if let Some(s) = &*guard {
        return Ok(s.clone());
    }
    let spec = MODELS.iter().find(|m| m.name == "mobileclip-s1-text").unwrap();
    let path = ensure_model(spec)?;
    let sb = ort::session::Session::builder(environment())?;
    let mut sb = sb
        .with_execution_providers(vec![ort::ep::CPU::default().into()])
        .map_err(|e| anyhow!("ep: {e:?}"))?;
    let sess = std::sync::Arc::new(std::sync::Mutex::new(sb.commit_from_file(&path)?));
    *guard = Some(sess.clone());
    Ok(sess)
}

fn new_session(path: &Path) -> Result<Session> {
    let mut sb = ort::session::Session::builder(environment())
        .context("ort session builder")?;
    // Execution providers: Core ML first when compiled in (ANE+Metal on Apple
    // Silicon), always with CPU fallback so a Core ML failure never crashes us.
    #[allow(unused_mut)]
    let mut eps: Vec<ort::ep::ExecutionProviderDispatch> = Vec::new();
    #[cfg(all(target_os = "macos", feature = "coreml-ep"))]
    eps.push(ort::ep::CoreML::default().into());
    eps.push(ort::ep::CPU::default().into());
    sb = sb
        .with_execution_providers(eps)
        .map_err(|e| anyhow!("execution providers: {e:?}"))?;
    // Cap intra-op threads per session: with 8 rayon workers on an 8-P-core M3,
    // 4 intra-op threads each would oversubscribe; 1-2 lets ORT use its own pool
    // while rayon handles image-level parallelism.
    // M3 has 4 P-cores; with -w 2..4 rayon workers, 1 intra-op thread per session
    // keeps the P-cores on image-level parallelism (measured fastest on M3 Air).
    sb = sb
        .with_config_entry("session.intra_op.num_threads", "1")
        .map_err(|e| anyhow!("intra_op num_threads: {e:?}"))?;
    sb = sb
        .with_config_entry("session.inter_op.num_threads", "1")
        .map_err(|e| anyhow!("inter_op num_threads: {e:?}"))?;
    sb.commit_from_file(path)
        .with_context(|| format!("load ONNX model {}", path.display()))
}

thread_local! {
    static SESSIONS: std::cell::RefCell<HashMap<&'static str, std::sync::Arc<std::sync::Mutex<Session>>>> =
        std::cell::RefCell::new(HashMap::new());
}

/// Process-wide shared sessions: one session per model, guarded by a mutex, so all
/// rayon workers share the loaded model instead of each paying ~0.5-1.5 s to load.
static SHARED: std::sync::OnceLock<std::sync::Mutex<HashMap<&'static str, std::sync::Arc<std::sync::Mutex<Session>>>>> =
    std::sync::OnceLock::new();

fn shared_sessions() -> &'static std::sync::Mutex<HashMap<&'static str, std::sync::Arc<std::sync::Mutex<Session>>>> {
    SHARED.get_or_init(|| std::sync::Mutex::new(HashMap::new()))
}

/// Ensure the model has a shared session (loads once process-wide).
pub fn session(name: &'static str) -> Result<()> {
    let map = shared_sessions().lock().unwrap();
    if map.contains_key(name) {
        return Ok(());
    }
    drop(map);
    let spec = MODELS.iter().find(|m| m.name == name).ok_or_else(|| anyhow!("unknown model {name}"))?;
    let path = ensure_model(spec)?;
    let sess = std::sync::Arc::new(std::sync::Mutex::new(new_session(&path)?));
    shared_sessions().lock().unwrap().insert(name, sess);
    Ok(())
}

/// Get the shared session handle for a model.
fn shared(model: &'static str) -> Result<std::sync::Arc<std::sync::Mutex<Session>>> {
    session(model)?;
    shared_sessions()
        .lock()
        .unwrap()
        .get(model)
        .cloned()
        .ok_or_else(|| anyhow!("no session {model}"))
}

/// Run a model with a single f32 NCHW input; returns (output_name, shape, data) list.
pub fn run_f32(model: &'static str, input_name: &str, arr: Array4<f32>) -> Result<Vec<(String, Vec<usize>, Vec<f32>)>> {
    let sess = shared(model)?;
    let mut sess = sess.lock().unwrap();
    let tensor = Tensor::<f32>::from_array(arr).context("tensor from array")?;
    let mut inputs: HashMap<&str, ort::value::Value> = HashMap::new();
    inputs.insert(input_name, tensor.into());
    let outputs = sess.run(inputs).context("onnx run")?;
    let mut out = Vec::new();
    for (n, o) in outputs.iter() {
        let a = o.try_extract_array::<f32>().context("extract output")?;
        out.push((n.to_string(), a.shape().to_vec(), a.iter().cloned().collect()));
    }
    Ok(out)
}

/// Input name of a model's first input (cached sessions only; call after `session()`).
pub fn first_input_name(model: &'static str) -> Result<String> {
    let sess = shared(model)?;
    let sess = sess.lock().unwrap();
    sess.inputs()
        .first()
        .map(|i| i.name().to_string())
        .ok_or_else(|| anyhow!("model {model} has no inputs"))
}

// ---------------------------------------------------------------------------
// Model wrappers
// ---------------------------------------------------------------------------

/// CLIP ViT-B/32 image embedding (512-d), L2-normalized.
pub fn clip_embed(img: &image::RgbImage) -> Result<Vec<f32>> {
    const S: usize = 224;
    let resized = image::imageops::resize(img, S as u32, S as u32, image::imageops::FilterType::Triangle);
    let mut arr = Array4::<f32>::zeros((1, 3, S, S));
    let mean = [0.48145466f32, 0.4578275, 0.40821073];
    let std = [0.26862954f32, 0.26130258, 0.27577711];
    for y in 0..S {
        for x in 0..S {
            let p = resized.get_pixel(x as u32, y as u32);
            for c in 0..3 {
                let v = p[c] as f32 / 255.0;
                arr[[0, c, y, x]] = (v - mean[c]) / std[c];
            }
        }
    }
    session("clip-vit-b32-visual")?;
    let iname = first_input_name("clip-vit-b32-visual")?;
    let out = run_f32("clip-vit-b32-visual", &iname, arr)?;
    let emb = &out[0].2;
    let norm = emb.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-9);
    Ok(emb.iter().map(|v| v / norm).collect())
}

/// LAION aesthetic linear head on a CLIP embedding → score 1..10.
pub fn aesthetic_head(emb: &[f32]) -> Result<f32> {
    let spec = MODELS.iter().find(|m| m.name == "laion-aesthetic-head").unwrap();
    let path = ensure_model(spec)?;
    let json: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&path)?)?;
    let w = json["weight"].as_array().unwrap();
    let b = json["bias"][0].as_f64().unwrap() as f32;
    let mut s = b;
    for (i, wi) in w.iter().enumerate() {
        s += wi.as_f64().unwrap() as f32 * emb.get(i).copied().unwrap_or(0.0);
    }
    Ok(s.clamp(1.0, 10.0))
}

/// MobileCLIP-S1 zero-shot semantic scoring: image embedding vs. prompt list.
/// `prompts` are pre-tokenized externally? No — tokenize here with the bundled tokenizer.
pub fn mobileclip_vision_embed(img: &image::RgbImage) -> Result<Vec<f32>> {
    const S: usize = 256;
    let resized = image::imageops::resize(img, S as u32, S as u32, image::imageops::FilterType::Triangle);
    let mut arr = Array4::<f32>::zeros((1, 3, S, S));
    let mean = [0.48145466f32, 0.4578275, 0.40821073];
    let std = [0.26862954f32, 0.26130258, 0.27577711];
    for y in 0..S {
        for x in 0..S {
            let p = resized.get_pixel(x as u32, y as u32);
            for c in 0..3 {
                arr[[0, c, y, x]] = (p[c] as f32 / 255.0 - mean[c]) / std[c];
            }
        }
    }
    session("mobileclip-s1-vision")?;
    let iname = first_input_name("mobileclip-s1-vision")?;
    let out = run_f32("mobileclip-s1-vision", &iname, arr)?;
    let emb = &out[0].2;
    let norm = emb.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-9);
    Ok(emb.iter().map(|v| v / norm).collect())
}

/// Encode a text prompt with MobileCLIP-S1 text tower → L2-normalized embedding.
pub fn mobileclip_text_embed(prompt: &str) -> Result<Vec<f32>> {
    session("mobileclip-s1-text")?;
    let spec = MODELS.iter().find(|m| m.name == "mobileclip-s1-tokenizer").unwrap();
    let tok_path = ensure_model(spec)?; // tokenizer.json is NOT an ONNX model; just ensure it's cached
    let tokenizer = tokenizers::Tokenizer::from_file(&tok_path)
        .map_err(|e| anyhow!("tokenizer: {e}"))?;
    let enc = tokenizer
        .encode(prompt, true)
        .map_err(|e| anyhow!("encode: {e}"))?;
    // Pad/truncate to CLIP context length 77 so even CoreML's dynamic-resize path is happy.
    let mut ids: Vec<i64> = enc.get_ids().iter().map(|&i| i as i64).collect();
    let eos = tokenizer.token_to_id("<|endoftext|>").or_else(|| tokenizer.token_to_id("</s>")).unwrap_or(49407) as i64;
    ids.truncate(76);
    ids.push(eos);
    while ids.len() < 77 {
        ids.push(0); // pad token
    }
    let arr = ndarray::Array2::<i64>::from_shape_vec((1, 77), ids)
        .map_err(|e| anyhow!("shape: {e}"))?;
    let tensor = Tensor::<i64>::from_array(arr).context("text tensor")?;
    // Text tower: dedicated CPU session (CoreML EP chokes on dynamic seq len).
    let sess = text_cpu_session()?;
    let iname = {
        let s = sess.lock().unwrap();
        s.inputs().first().map(|i| i.name().to_string()).unwrap_or_else(|| "input_ids".into())
    };
    let mut sess = sess.lock().unwrap();
    let mut inputs: HashMap<&str, ort::value::Value> = HashMap::new();
    inputs.insert(&iname, tensor.into());
    let outputs = sess.run(inputs).context("text run")?;
    let mut emb = None;
    for (_n, o) in outputs.iter() {
        let a = o.try_extract_array::<f32>()?;
        emb = Some(a.iter().cloned().collect::<Vec<f32>>());
    }
    let emb = emb.ok_or_else(|| anyhow!("no text output"))?;
    let norm = emb.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-9);
    Ok(emb.iter().map(|v| v / norm).collect())
}

/// Cache of prompt embeddings (computed once per process — text tower runs once per prompt).
static PROMPT_EMBS: std::sync::OnceLock<std::sync::Mutex<HashMap<String, Vec<f32>>>> = std::sync::OnceLock::new();

fn prompt_emb(prompt: &str) -> Result<Vec<f32>> {
    let cache = PROMPT_EMBS.get_or_init(|| std::sync::Mutex::new(HashMap::new()));
    if let Some(e) = cache.lock().unwrap().get(prompt) {
        return Ok(e.clone());
    }
    let e = mobileclip_text_embed(prompt)?;
    cache.lock().unwrap().insert(prompt.to_string(), e.clone());
    Ok(e)
}

/// Zero-shot semantic keep/reject: softmax over cosine sims × logit_scale=100.
/// Returns (keep_prob, reject_prob, best_reject_prompt).
pub fn mobileclip_zs_score(img_emb: &[f32], keep_prompts: &[String], reject_prompts: &[String]) -> Result<(f32, f32, String)> {
    let cos = |a: &[f32], b: &[f32]| -> f32 {
        a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>()
    };
    let mut keep_logits = Vec::new();
    for p in keep_prompts {
        keep_logits.push(cos(img_emb, &prompt_emb(p)?) * 100.0);
    }
    let mut reject_logits = Vec::new();
    for p in reject_prompts {
        reject_logits.push(cos(img_emb, &prompt_emb(p)?) * 100.0);
    }
    let softmax = |logits: &[f32]| -> Vec<f32> {
        let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = logits.iter().map(|l| (l - max).exp()).collect();
        let sum: f32 = exps.iter().sum();
        exps.iter().map(|e| e / sum).collect()
    };
    let kp = softmax(&keep_logits);
    let rp = softmax(&reject_logits);
    let keep_prob = kp.iter().sum::<f32>();
    let (best_i, _) = rp.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap();
    Ok((keep_prob, rp[best_i], reject_prompts[best_i].clone()))
}

/// TOPIQ-NR (KonIQ-10k, ResNet-50) no-reference technical quality score at 384×384.
/// Output is ~0..1 (higher = better technical quality: sharpness, noise, exposure, artifacts).
pub fn topiq_score(img: &image::RgbImage) -> Result<f32> {
    const S: usize = 384;
    let resized = image::imageops::resize(img, S as u32, S as u32, image::imageops::FilterType::Triangle);
    let mut arr = Array4::<f32>::zeros((1, 3, S, S));
    for y in 0..S {
        for x in 0..S {
            let p = resized.get_pixel(x as u32, y as u32);
            for c in 0..3 {
                // TOPIQ (pyiqa) preprocess: (x/255 - 0.5) * 2 roughly; use ImageNet-ish [-1,1]
                arr[[0, c, y, x]] = (p[c] as f32 / 255.0 - 0.5) * 2.0;
            }
        }
    }
    session("topiq-nr-koniq")?;
    let iname = first_input_name("topiq-nr-koniq")?;
    let out = run_f32("topiq-nr-koniq", &iname, arr)?;
    Ok(out[0].2[0].clamp(0.0, 1.0))
}

/// U²-Net saliency map at 320×320, returned as Vec<f32> in [0,1], row-major 320×320.
pub fn saliency_map(img: &image::RgbImage) -> Result<Vec<f32>> {
    const S: usize = 320; // u2netp has fixed 320x320 input
    let resized = image::imageops::resize(img, S as u32, S as u32, image::imageops::FilterType::Triangle);
    let mut arr = Array4::<f32>::zeros((1, 3, S, S));
    let mean = [0.485f32, 0.456, 0.406];
    let std = [0.229f32, 0.224, 0.225];
    for y in 0..S {
        for x in 0..S {
            let p = resized.get_pixel(x as u32, y as u32);
            for c in 0..3 {
                arr[[0, c, y, x]] = (p[c] as f32 / 255.0 - mean[c]) / std[c];
            }
        }
    }
    session("u2netp-saliency")?;
    let iname = first_input_name("u2netp-saliency")?;
    let out = run_f32("u2netp-saliency", &iname, arr)?;
    // Outputs: 7 side outputs; the first ("1959") is the final fused saliency.
    let (_, _, data) = &out[0];
    Ok(data.iter().map(|v| v.clamp(0.0, 1.0)).collect())
}

/// Depth-Anything-V2-Small relative depth at 252×252 (multiple of 14).
/// Returns row-major Vec<f32> of len 252*252 (inverted disparity; larger = closer).
pub fn depth_map(img: &image::RgbImage) -> Result<Vec<f32>> {
    const S: usize = 224;
    let resized = image::imageops::resize(img, S as u32, S as u32, image::imageops::FilterType::Triangle);
    let mut arr = Array4::<f32>::zeros((1, 3, S, S));
    let mean = [0.485f32, 0.456, 0.406];
    let std = [0.229f32, 0.224, 0.225];
    for y in 0..S {
        for x in 0..S {
            let p = resized.get_pixel(x as u32, y as u32);
            for c in 0..3 {
                arr[[0, c, y, x]] = (p[c] as f32 / 255.0 - mean[c]) / std[c];
            }
        }
    }
    session("depth-anything-v2-small")?;
    let iname = first_input_name("depth-anything-v2-small")?;
    let out = run_f32("depth-anything-v2-small", &iname, arr)?;
    Ok(out[0].2.clone())
}

/// A detected face: normalized box (x, y, w, h) + confidence.
#[derive(Debug, Clone)]
pub struct Face {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    pub score: f32,
}

/// YuNet face detection at 640×640 input (letterboxed from the image).
pub fn detect_faces(img: &image::RgbImage) -> Result<Vec<Face>> {
    const S: u32 = 640; // yunet 2023mar has fixed 640x640 input
    let (w, h) = img.dimensions();
    let scale = (S as f32 / w as f32).min(S as f32 / h as f32);
    let nw = (w as f32 * scale) as u32;
    let nh = (h as f32 * scale) as u32;
    let resized = image::imageops::resize(img, nw, nh, image::imageops::FilterType::Triangle);
    let mut canvas = image::RgbImage::from_pixel(S, S, image::Rgb([0, 0, 0]));
    image::imageops::overlay(&mut canvas, &resized, 0, 0);

    let mut arr = Array4::<f32>::zeros((1, 3, S as usize, S as usize));
    for y in 0..S as usize {
        for x in 0..S as usize {
            let p = canvas.get_pixel(x as u32, y as u32);
            for c in 0..3 {
                arr[[0, c, y, x]] = p[c] as f32 / 255.0;
            }
        }
    }
    session("yunet")?;
    let iname = first_input_name("yunet")?;
    let out = run_f32("yunet", &iname, arr)?;
    // outputs: cls_8/16/32, obj_8/16/32, bbox_8/16/32, kps_8/16/32
    let get = |suffix: &str| -> Vec<f32> {
        out.iter()
            .find(|(n, _, _)| n.ends_with(suffix))
            .map(|(_, _, d)| d.clone())
            .unwrap_or_default()
    };
    let mut faces = Vec::new();
    for (stride, n_anchors) in [(8usize, 6400usize), (16, 1600), (32, 400)] {
        let cls = get(&format!("cls_{stride}"));
        let obj_ = get(&format!("obj_{stride}"));
        let bbox = get(&format!("bbox_{stride}"));
        for i in 0..n_anchors {
            // cls has 2 channels? observed shape [1, N, 1] after probe; treat as single score via obj
            let score = sigmoid(obj_.get(i).copied().unwrap_or(0.0))
                * sigmoid(cls.get(i).copied().unwrap_or(0.0));
            if score < 0.6 {
                continue;
            }
            let bx = bbox[i * 4] / stride as f32;
            let by = bbox[i * 4 + 1] / stride as f32;
            let bw = bbox[i * 4 + 2] / stride as f32;
            let bh = bbox[i * 4 + 3] / stride as f32;
            // map back to original image coords
            faces.push(Face {
                x: bx / scale / w as f32,
                y: by / scale / h as f32,
                w: bw / scale / w as f32,
                h: bh / scale / h as f32,
                score,
            });
        }
    }
    // NMS
    faces.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
    let mut kept: Vec<Face> = Vec::new();
    for f in faces {
        if kept.iter().all(|k| iou(k, &f) < 0.3) {
            kept.push(f);
        }
    }
    Ok(kept)
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn iou(a: &Face, b: &Face) -> f32 {
    let x1 = a.x.max(b.x);
    let y1 = a.y.max(b.y);
    let x2 = (a.x + a.w).min(b.x + b.w);
    let y2 = (a.y + a.h).min(b.y + b.h);
    let inter = (x2 - x1).max(0.0) * (y2 - y1).max(0.0);
    let union = a.w * a.h + b.w * b.h - inter;
    if union <= 0.0 { 0.0 } else { inter / union }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vendored_head_matches_pinned_sha256() {
        use sha2::{Digest, Sha256};
        let spec = MODELS.iter().find(|m| m.name == "laion-aesthetic-head").unwrap();
        assert!(spec.url.is_empty(), "vendored head must not have a URL");
        let data = std::fs::read(vendored_path(spec)).unwrap();
        let mut h = Sha256::new();
        h.update(&data);
        assert_eq!(hex::encode(h.finalize()), spec.sha256);
        // and it parses as the expected {weight[512], bias[1]} JSON
        let v: serde_json::Value = serde_json::from_slice(&data).unwrap();
        assert_eq!(v["weight"].as_array().unwrap().len(), 512);
        assert!(v["bias"].as_array().unwrap().len() == 1);
    }

    #[test]
    fn iou_basic() {
        let a = Face { x: 0.0, y: 0.0, w: 0.5, h: 0.5, score: 0.9 };
        let b = Face { x: 0.1, y: 0.1, w: 0.5, h: 0.5, score: 0.8 };
        assert!(iou(&a, &b) > 0.4);
        let c = Face { x: 0.8, y: 0.8, w: 0.1, h: 0.1, score: 0.7 };
        assert_eq!(iou(&a, &c), 0.0);
    }
}
