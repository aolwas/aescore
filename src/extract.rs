//! Embedded-preview extraction: get a usable JPEG out of a RAW file without
//! full demosaic (mmap + SOI/EOI scan; RAF has a fixed offset table entry).
//!
//! This is the same trick RapidRAW uses as its fallback ("shows the JPEG preview
//! embedded in the file"), and what makes high-throughput triage possible:
//! scanning 8 MB for markers + decoding a ~1–3 MP JPEG is ~50 ms vs ~1–2 s
//! for a full RAW demosaic.

use std::path::Path;

use anyhow::{Context, Result};
use image::RgbImage;

/// Extract the largest embedded JPEG preview from a RAW file.
/// Returns None if no sufficiently large JPEG is found (caller falls back to demosaic).
pub fn extract_preview(path: &Path) -> Result<Option<RgbImage>> {
    let data = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    // Scan only the first 8 MB for markers (previews live early in the file).
    let scan_len = data.len().min(8 * 1024 * 1024);
    let scan = &data[..scan_len];

    // Fast path: Fuji RAF stores the JPEG offset/length at bytes 84..92 (big-endian u32s).
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .unwrap_or_default();
    if ext == "raf" && data.len() >= 92 {
        let off = u32::from_be_bytes([data[84], data[85], data[86], data[87]]) as usize;
        let len = u32::from_be_bytes([data[88], data[89], data[90], data[91]]) as usize;
        if off > 0 && len > 50_000 && off + len <= data.len() && &data[off..off + 2] == [0xFF, 0xD8] {
            if let Ok(img) = decode_jpeg_slice(&data[off..off + len]) {
                return Ok(Some(img));
            }
        }
    }

    // Universal: find all SOI..EOI pairs in the scan window, keep the largest valid one.
    let mut best: Option<(usize, usize)> = None; // (start, end)
    let mut i = 0;
    while i + 4 < scan_len {
        if scan[i] == 0xFF && scan[i + 1] == 0xD8 && scan[i + 2] == 0xFF {
            // find matching EOI
            let mut j = i + 2;
            while j + 1 < scan_len {
                if scan[j] == 0xFF && scan[j + 1] == 0xD9 {
                    let len = j + 2 - i;
                    if len > 50_000 {
                        let better = match best {
                            Some((_, blen)) => len > blen,
                            None => true,
                        };
                        if better {
                            best = Some((i, j + 2));
                        }
                    }
                    i = j + 2;
                    break;
                }
                j += 1;
            }
            if j + 1 >= scan_len {
                break;
            }
        } else {
            i += 1;
        }
    }

    match best {
        Some((s, e)) => {
            let img = decode_jpeg_slice(&data[s..e])?;
            Ok(Some(img))
        }
        None => Ok(None),
    }
}

fn decode_jpeg_slice(slice: &[u8]) -> Result<RgbImage> {
    let img = image::load_from_memory(slice).context("decode embedded jpeg")?;
    Ok(img.to_rgb8())
}

/// Decode for scoring: embedded preview for RAW (unless `full_raw`), normal decode otherwise.
pub fn decode_for_scoring(path: &Path, full_raw: bool) -> Result<RgbImage> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .unwrap_or_default();
    let is_raw = matches!(
        ext.as_str(),
        "rw2" | "nef" | "cr2" | "cr3" | "arw" | "orf" | "dng" | "pef" | "srw" | "raf" | "raw"
            | "3fr" | "mef" | "mrw" | "x3f" | "erf" | "kdc" | "dcr" | "bay" | "iiq"
    );
    if is_raw && !full_raw {
        match extract_preview(path) {
            Ok(Some(img)) => return Ok(img),
            Ok(None) => {
                tracing::debug!("no embedded preview in {}, falling back to demosaic", path.display());
            }
            Err(e) => {
                tracing::debug!("preview extraction failed for {}: {e}, demosaic fallback", path.display());
            }
        }
    }
    crate::decode::decode(path).map(|d| d.rgb)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_embedded_jpeg_from_fake_container() {
        // Build a fake "RAW": junk header + real JPEG + junk footer.
        let dir = tempfile::tempdir().unwrap();
        let jpg_path = dir.path().join("real.jpg");
        let mut img = image::RgbImage::new(640, 640);
        let mut seed = 99u64;
        for y in 0..640u32 {
            for x in 0..640u32 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let v = ((seed >> 33) % 256) as u8;
                img.put_pixel(x, y, image::Rgb([v, (x * 4 % 256) as u8, (y * 4 % 256) as u8]));
            }
        }
        img.save(&jpg_path).unwrap();
        let jpg = std::fs::read(&jpg_path).unwrap();

        let fake = dir.path().join("FAKE.RW2");
        let mut data = vec![0u8; 4096];
        data.extend_from_slice(&jpg);
        data.extend_from_slice(&[0u8; 2048]);
        std::fs::write(&fake, &data).unwrap();

        let out = extract_preview(&fake).unwrap().expect("should find embedded jpeg");
        assert_eq!(out.dimensions(), (640, 640));
    }

    #[test]
    fn ignores_tiny_thumbnails() {
        let dir = tempfile::tempdir().unwrap();
        let small = dir.path().join("t.jpg");
        image::RgbImage::new(16, 16).save(&small).unwrap();
        let small_jpg = std::fs::read(&small).unwrap();
        let mut data = vec![0u8; 1024];
        data.extend_from_slice(&small_jpg); // < 50KB
        let fake = dir.path().join("FAKE2.RW2");
        std::fs::write(&fake, &data).unwrap();
        assert!(extract_preview(&fake).unwrap().is_none());
    }
}
