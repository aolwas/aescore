//! File discovery: expand paths, find supported images, pair RAW+JPEG, resolve XMP sidecars.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use walkdir::WalkDir;

/// Image extensions we can decode (lowercase, without dot).
const IMAGE_EXTS: &[&str] = &[
    "jpg", "jpeg", "png", // decoded via `image`
    "rw2", "nef", "cr2", "cr3", "arw", "orf", "dng", "pef", "srw", "raf", "raw", "3fr", "mef",
    "mrw", "x3f", "erf", "kdc", "dcr", "bay", "iiq",
];

const RAW_EXTS: &[&str] = &[
    "rw2", "nef", "cr2", "cr3", "arw", "orf", "dng", "pef", "srw", "raf", "raw", "3fr", "mef",
    "mrw", "x3f", "erf", "kdc", "dcr", "bay", "iiq",
];

#[derive(Debug, Clone)]
pub struct PhotoEntry {
    /// The image file to score (RAW wins over JPEG in a pair).
    pub image: PathBuf,
    /// Candidate XMP sidecar paths, in resolution order: `IMG.ext.xmp`, `IMG.xmp`.
    pub xmp_candidates: Vec<PathBuf>,
    /// True if this file is part of a RAW+JPEG pair.
    #[allow(dead_code)]
    pub paired: bool,
}

pub fn is_image(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|e| IMAGE_EXTS.contains(&e.to_ascii_lowercase().as_str()))
        .unwrap_or(false)
}

pub fn is_raw(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|e| RAW_EXTS.contains(&e.to_ascii_lowercase().as_str()))
        .unwrap_or(false)
}

/// XMP sidecar candidates for an image, in resolution order.
///
/// RapidRAW's own convention (verified in upstream source: `resolve_xmp_path` and
/// `sync_metadata_to_xmp` in src-tauri/src/metadata/xmp.rs) is the **extension-stripped**
/// name: `IMG.RW2` → `IMG.xmp`. Lightroom/darktable/AfterShoot and LightCraft use
/// `IMG.RW2.xmp` / `IMG.JPG.xmp`. So we check the stripped name first (what RapidRAW
/// reads/writes), then the full-name form (what Lightroom & co. use).
pub fn xmp_candidates(image: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Some(stem) = image.file_stem().and_then(|s| s.to_str()) {
        let mut p = image.to_path_buf();
        p.set_file_name(format!("{stem}.xmp"));
        out.push(p);
    }
    if let Some(name) = image.file_name().and_then(|n| n.to_str()) {
        let mut p = image.to_path_buf();
        p.set_file_name(format!("{name}.xmp"));
        out.push(p);
    }
    out
}

/// Resolve the existing sidecar for an image, if any (first candidate that exists).
pub fn existing_xmp(image: &Path) -> Option<PathBuf> {
    xmp_candidates(image).into_iter().find(|p| p.is_file())
}

/// Expand CLI paths into a deduplicated, sorted list of photo entries.
/// RAW+JPEG pairs sharing (parent dir, stem) are grouped; the RAW file wins.
pub fn discover(paths: &[PathBuf]) -> Vec<PhotoEntry> {
    let mut files: Vec<PathBuf> = Vec::new();
    for p in paths {
        if p.is_dir() {
            for entry in WalkDir::new(p).follow_links(true).into_iter().filter_map(|e| e.ok()) {
                let path = entry.path();
                if entry.file_type().is_file() && is_image(path) {
                    files.push(path.to_path_buf());
                }
            }
        } else if p.is_file() && is_image(p) {
            files.push(p.clone());
        } else {
            tracing::warn!("skipping non-image path: {}", p.display());
        }
    }
    files.sort();
    files.dedup();

    // Group by (parent, stem) so RAW+JPEG pairs collapse to one entry (RAW wins).
    let mut groups: HashMap<(PathBuf, String), Vec<PathBuf>> = HashMap::new();
    for f in files {
        let parent = f.parent().map(|p| p.to_path_buf()).unwrap_or_default();
        let stem = f
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_string();
        groups.entry((parent, stem)).or_default().push(f);
    }

    let mut out = Vec::with_capacity(groups.len());
    for ((_, _), mut group) in groups {
        group.sort_by_key(|f| !is_raw(f)); // RAW first
        let paired = group.len() > 1;
        let image = group.remove(0);
        out.push(PhotoEntry {
            xmp_candidates: xmp_candidates(&image),
            image,
            paired,
        });
    }
    out.sort_by(|a, b| a.image.cmp(&b.image));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sidecar_candidates() {
        // RapidRAW convention (extension-stripped) first, Lightroom/LightCraft second.
        let c = xmp_candidates(Path::new("/photos/IMG_0001.RW2"));
        assert_eq!(c[0], PathBuf::from("/photos/IMG_0001.xmp"));
        assert_eq!(c[1], PathBuf::from("/photos/IMG_0001.RW2.xmp"));
    }

    #[test]
    fn raw_wins_in_pair() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("A.RW2"), b"x").unwrap();
        std::fs::write(dir.path().join("A.JPG"), b"x").unwrap();
        std::fs::write(dir.path().join("B.JPG"), b"x").unwrap();
        let entries = discover(&[dir.path().to_path_buf()]);
        assert_eq!(entries.len(), 2);
        let a = entries.iter().find(|e| e.image.file_stem().unwrap() == "A").unwrap();
        assert!(a.image.extension().unwrap() == "RW2");
        assert!(a.paired);
    }
}
