//! XMP sidecar handling.
//!
//! Policy (per PLAN.md §6):
//! - **Create only if missing**: if no `.xmp` exists for an image, create a valid xpacket.
//!   New files use the extension-stripped name (`IMG.RW2` → `IMG.xmp`), matching RapidRAW's
//!   own convention; existing sidecars of either form (`IMG.xmp`, `IMG.RW2.xmp`) are merged.
//! - If a sidecar exists, **merge**: update `xmp:Rating`, `xmp:Label`, `dc:subject` and add/replace
//!   the `aescore:*` block; all foreign `rdf:Description` blocks are preserved verbatim.
//! - `--no-create`: skip images without an existing sidecar.
//!
//! Implementation approach: treat the file as text and do surgical, namespace-aware edits
//! rather than a full XML rewrite, so foreign metadata is preserved byte-for-byte where untouched.

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{anyhow, Context, Result};

use crate::composition::{self, ScoreReport};

pub const AESCORE_NS: &str = "https://aescore.local/ns/1.0/"; // reserved namespace URI (not dereferenced)

/// What to do for an image without an existing sidecar.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CreatePolicy {
    /// Create the .xmp if missing (default).
    CreateIfMissing,
    /// Skip images with no existing .xmp (--no-create).
    NoCreate,
}

/// Result of writing a score to XMP.
#[derive(Debug)]
pub struct XmpWriteResult {
    #[allow(dead_code)]
    pub sidecar: PathBuf,
    #[allow(dead_code)]
    pub created: bool,
    pub skipped: bool,
}

/// Check whether a sidecar already contains an aescore score.
pub fn has_aescore_score(sidecar: &Path) -> bool {
    fs::read_to_string(sidecar)
        .map(|c| c.contains("aescore:OverallScore"))
        .unwrap_or(false)
}

/// Write (or merge) the score into the image's XMP sidecar.
pub fn write_score(
    image: &Path,
    candidates: &[PathBuf],
    report: &ScoreReport,
    rating: i8,
    label: Option<&str>,
    policy: CreatePolicy,
    dry_run: bool,
) -> Result<XmpWriteResult> {
    // Resolve existing sidecar (first candidate that exists).
    let existing = candidates.iter().find(|p| p.is_file()).cloned();

    let target = match &existing {
        Some(p) => p.clone(),
        None => match policy {
            CreatePolicy::CreateIfMissing => candidates
                .first()
                .cloned()
                .ok_or_else(|| anyhow!("no xmp candidate for {}", image.display()))?,
            CreatePolicy::NoCreate => {
                return Ok(XmpWriteResult {
                    sidecar: candidates.first().cloned().unwrap_or_else(|| image.to_path_buf()),
                    created: false,
                    skipped: true,
                });
            }
        },
    };

    let content = match &existing {
        Some(p) => fs::read_to_string(p).with_context(|| format!("read {}", p.display()))?,
        None => String::new(),
    };

    let new_content = merge_score(&content, report, rating, label);

    if dry_run {
        return Ok(XmpWriteResult {
            sidecar: target,
            created: existing.is_none(),
            skipped: false,
        });
    }

    // Atomic write: tmp + rename.
    let tmp = target.with_extension("xmp.tmp");
    fs::write(&tmp, &new_content).with_context(|| format!("write {}", tmp.display()))?;
    fs::rename(&tmp, &target).with_context(|| format!("rename to {}", target.display()))?;

    Ok(XmpWriteResult {
        sidecar: target,
        created: existing.is_none(),
        skipped: false,
    })
}

/// Merge a score into XMP text content. If content is empty, produce a fresh xpacket.
fn merge_score(content: &str, report: &ScoreReport, rating: i8, label: Option<&str>) -> String {
    if content.trim().is_empty() {
        return fresh_xpacket(report, rating, label);
    }
    let mut out = content.to_string();

    // Ensure the aescore namespace is declared somewhere in the document.
    if !out.contains(AESCORE_NS) {
        out = declare_namespace(&out, "aescore", AESCORE_NS);
    }

    out = set_simple_element(&out, "xmp", "Rating", &rating.to_string());
    out = match label {
        Some(l) => set_simple_element(&out, "xmp", "Label", l),
        None => remove_simple_element(&out, "xmp", "Label"),
    };
    out = set_dc_subject(&out, &subject_tags(report));
    out = set_aescore_block(&out, report);

    out
}

fn subject_tags(report: &ScoreReport) -> Vec<String> {
    let mut tags = vec!["aescore".to_string(), composition::score_bucket_tag(report.overall)];
    // Reason tags: one per weak stage (score < 50) to enable search-by-issue.
    for s in &report.stages {
        if s.score < 50 {
            tags.push(format!("aescore-issue-{}", s.name));
        }
    }
    // Defect tags: operator mistakes (searchable as aescore-defect-*).
    for d in &report.defects {
        tags.push(format!("aescore-defect-{}", d.name));
    }
    tags
}

/// Create a fresh, valid XMP packet with all needed namespaces.
fn fresh_xpacket(report: &ScoreReport, rating: i8, label: Option<&str>) -> String {
    let label_xml = match label {
        Some(l) => format!("   <xmp:Label>{}</xmp:Label>\n", escape(l)),
        None => String::new(),
    };
    let subject_items: String = subject_tags(report)
        .iter()
        .map(|t| format!("    <rdf:li>{}</rdf:li>\n", escape(t)))
        .collect();
    let breakdown = serde_json::to_string(report).unwrap_or_default();

    format!(
        "<?xpacket begin=\"\u{feff}\" id=\"W5M0MpCehiHzreSzNTczkc9d\"?>\n\
         <x:xmpmeta xmlns:x=\"adobe:ns:meta/\" x:xmptk=\"aescore\">\n\
         \x20<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">\n\
         \x20 <rdf:Description rdf:about=\"\"\n\
         \x20   xmlns:xmp=\"http://ns.adobe.com/xap/1.0/\"\n\
         \x20   xmlns:dc=\"http://purl.org/dc/elements/1.1/\"\n\
         \x20   xmlns:aescore=\"{ns}\">\n\
         \x20  <xmp:Rating>{rating}</xmp:Rating>\n\
         {label_xml}\
         \x20  <dc:subject>\n\
         \x20   <rdf:Bag>\n\
         {subject_items}\x20   </rdf:Bag>\n\
         \x20  </dc:subject>\n\
         \x20  <aescore:OverallScore>{overall}</aescore:OverallScore>\n\
         \x20  <aescore:CompositionScore>{comp}</aescore:CompositionScore>\n\
         \x20  <aescore:TechnicalScore>{tech}</aescore:TechnicalScore>\n\
         \x20  <aescore:PipelineVersion>{pv}</aescore:PipelineVersion>\n\
         \x20  <aescore:Defects>{defects}</aescore:Defects>\n\
         \x20  <aescore:Breakdown>{breakdown}</aescore:Breakdown>\n\
         \x20 </rdf:Description>\n\
         \x20</rdf:RDF>\n\
         </x:xmpmeta>\n\
         <?xpacket end=\"w\"?>\n",
        ns = AESCORE_NS,
        rating = rating,
        label_xml = label_xml,
        subject_items = subject_items,
        overall = report.overall,
        comp = report.composition,
        tech = report.technical,
        pv = report.pipeline_version,
        defects = escape(&serde_json::to_string(&report.defects).unwrap_or_default()),
        breakdown = escape(&breakdown),
    )
}

/// Declare an extra namespace on the first rdf:Description (or on x:xmpmeta if none).
fn declare_namespace(content: &str, prefix: &str, uri: &str) -> String {
    let decl = format!("\n    xmlns:{prefix}=\"{uri}\"");
    if let Some(pos) = content.find("<rdf:Description") {
        // Insert at the end of the opening tag of the first rdf:Description
        if let Some(end) = content[pos..].find('>') {
            let insert_at = pos + end;
            // Avoid duplicating into a self-closing tag
            let mut out = content.to_string();
            out.insert_str(insert_at, &decl);
            return out;
        }
    }
    if let Some(pos) = content.find("<x:xmpmeta") {
        if let Some(end) = content[pos..].find('>') {
            let mut out = content.to_string();
            out.insert_str(pos + end, &decl);
            return out;
        }
    }
    content.to_string()
}

/// Set (or add) a simple `<ns:Tag>value</ns:Tag>` element inside the first rdf:Description
/// that declares the namespace — or create a new rdf:Description block if none.
fn set_simple_element(content: &str, ns: &str, tag: &str, value: &str) -> String {
    let open = format!("<{ns}:{tag}>");
    let close = format!("</{ns}:{tag}>");
    let attr_open = format!("{ns}:{tag}=\"");

    let mut out = content.to_string();

    // Attribute form: xmp:Rating="..."
    if let Some(pos) = out.find(&attr_open) {
        if let Some(q1) = out[pos..].find('"') {
            if let Some(q2) = out[pos + q1 + 1..].find('"') {
                let start = pos + q1 + 1;
                let end = start + q2;
                out.replace_range(start..end, &escape_attr(value));
                return out;
            }
        }
    }
    // Element form: <xmp:Rating>...</xmp:Rating>
    if let Some(pos) = out.find(&open) {
        if let Some(cpos) = out[pos..].find(&close) {
            let start = pos + open.len();
            let end = pos + cpos; // cpos is relative to pos
            out.replace_range(start..end, &escape(value));
            return out;
        }
    }
    // Not present: insert into the first rdf:Description that declares xmlns:ns, else append a new block.
    insert_element(&out, ns, tag, &format!("<{ns}:{tag}>{}</{ns}:{tag}>", escape(value)))
}

fn remove_simple_element(content: &str, ns: &str, tag: &str) -> String {
    let open = format!("<{ns}:{tag}>");
    let close = format!("</{ns}:{tag}>");
    let mut out = content.to_string();
    while let Some(pos) = out.find(&open) {
        if let Some(cpos) = out[pos..].find(&close) {
            let end = pos + cpos + close.len();
            out.replace_range(pos..end, "");
        } else {
            break;
        }
    }
    // attribute form
    let attr_open = format!("{ns}:{tag}=\"");
    while let Some(pos) = out.find(&attr_open) {
        if let Some(q1) = out[pos..].find('"') {
            if let Some(q2) = out[pos + q1 + 1..].find('"') {
                let start = pos;
                let end = pos + q1 + 1 + q2 + 1;
                out.replace_range(start..end, "");
                out = out.replacen("  ", " ", 1);
            } else {
                break;
            }
        } else {
            break;
        }
    }
    out
}

/// Replace or insert the dc:subject rdf:Bag with our tags (merging with existing tags:
/// we keep foreign tags and add ours).
fn set_dc_subject(content: &str, tags: &[String]) -> String {
    let mut out = content.to_string();
    let subject_open = "<dc:subject>";
    if let Some(pos) = out.find(subject_open) {
        if let Some(close_rel) = out[pos..].find("</dc:subject>") {
            let bag_start = pos + subject_open.len();
            let bag_end = pos + close_rel;
            let block = &out[bag_start..bag_end];
            // Extract existing rdf:li items
            let mut items: Vec<String> = Vec::new();
            let mut rest = block;
            while let Some(li) = rest.find("<rdf:li>") {
                if let Some(le) = rest[li..].find("</rdf:li>") {
                    let start = li + "<rdf:li>".len();
                    items.push(rest[start..li + le].trim().to_string());
                    rest = &rest[li + le..];
                } else {
                    break;
                }
            }
            for t in tags {
                if !items.contains(t) {
                    items.push(t.clone());
                }
            }
            // Remove aescore-managed tags first to avoid duplicates on re-runs
            items.retain(|i| !i.starts_with("aescore"));
            for t in tags {
                if !items.contains(t) {
                    items.push(t.clone());
                }
            }
            let items_xml: String = items
                .iter()
                .map(|i| format!("    <rdf:li>{}</rdf:li>\n   ", escape(i)))
                .collect();
            let new_block = format!(
                "\n   <rdf:Bag>\n   {items_xml}</rdf:Bag>\n  "
            );
            out.replace_range(bag_start..bag_end, &new_block);
            return out;
        }
    }
    // No dc:subject: insert one
    let items_xml: String = tags
        .iter()
        .map(|t| format!("    <rdf:li>{}</rdf:li>\n   ", escape(t)))
        .collect();
    let block = format!(
        "<dc:subject>\n   <rdf:Bag>\n   {items_xml}</rdf:Bag>\n  </dc:subject>"
    );
    insert_element(&out, "dc", "subject", &block)
}

/// Replace or insert the aescore:* elements (one rdf:Description block managed by us).
fn set_aescore_block(content: &str, report: &ScoreReport) -> String {
    let breakdown = serde_json::to_string(report).unwrap_or_default();
    // Remove any existing aescore:* elements first (idempotent re-runs)...
    let mut out = content.to_string();
    for tag in [
        "OverallScore",
        "CompositionScore",
        "TechnicalScore",
        "PipelineVersion",
        "Defects",
        "Breakdown",
    ] {
        out = remove_simple_element(&out, "aescore", tag);
    }
    // ...then insert the fresh block.
    let defects_json = serde_json::to_string(&report.defects).unwrap_or_default();
    let block = format!(
        "<aescore:OverallScore>{}</aescore:OverallScore>\n  \
         <aescore:CompositionScore>{}</aescore:CompositionScore>\n  \
         <aescore:TechnicalScore>{}</aescore:TechnicalScore>\n  \
         <aescore:PipelineVersion>{}</aescore:PipelineVersion>\n  \
         <aescore:Defects>{}</aescore:Defects>\n  \
         <aescore:Breakdown>{}</aescore:Breakdown>",
        report.overall,
        report.composition,
        report.technical,
        report.pipeline_version,
        escape(&defects_json),
        escape(&breakdown)
    );
    insert_element(&out, "aescore", "OverallScore", &block)
}

/// Insert an element into the first rdf:Description declaring xmlns:{ns};
/// if none, append a new rdf:Description before </rdf:RDF>.
fn insert_element(content: &str, ns: &str, _tag: &str, element_xml: &str) -> String {
    let ns_decl = format!("xmlns:{ns}=");
    let mut out = content.to_string();

    // Find a rdf:Description whose opening tag declares this namespace.
    let mut search_from = 0;
    while let Some(pos) = out[search_from..].find("<rdf:Description") {
        let abs = search_from + pos;
        if let Some(end_rel) = out[abs..].find('>') {
            let end = abs + end_rel;
            let open_tag = &out[abs..end];
            if open_tag.contains(&ns_decl) && !open_tag.ends_with("/>") {
                // end is the index of '>' of the opening tag; insert after it
                out.insert_str(end + 1, &format!("\n  {element_xml}"));
                return out;
            }
            search_from = end;
        } else {
            break;
        }
    }

    // No suitable block: append a new rdf:Description before </rdf:RDF>
    let new_block = format!(
        " <rdf:Description rdf:about=\"\" xmlns:{ns}=\"{uri}\">\n  {element_xml}\n </rdf:Description>\n",
        ns = ns,
        uri = ns_uri(ns),
        element_xml = element_xml
    );
    if let Some(pos) = out.find("</rdf:RDF>") {
        out.insert_str(pos, &new_block);
    } else {
        // Malformed; append at end (shouldn't happen with valid xpacket)
        out.push_str(&new_block);
    }
    out
}

fn ns_uri(ns: &str) -> &'static str {
    match ns {
        "aescore" => AESCORE_NS,
        "xmp" => "http://ns.adobe.com/xap/1.0/",
        "dc" => "http://purl.org/dc/elements/1.1/",
        _ => "",
    }
}

fn escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

fn escape_attr(s: &str) -> String {
    escape(s)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::composition::StageOutput;

    fn sample_report() -> ScoreReport {
        ScoreReport {
            overall: 72,
            composition: 70,
            technical: 74,
            stages: vec![StageOutput {
                name: "exposure",
                score: 40,
                reason: "dark".into(),
            }],
            defects: vec![],
            pipeline_version: 1,
        }
    }

    #[test]
    fn creates_fresh_xpacket() {
        let out = merge_score("", &sample_report(), 4, Some("Green"));
        assert!(out.contains("<?xpacket"));
        assert!(out.contains("<xmp:Rating>4</xmp:Rating>"));
        assert!(out.contains("<xmp:Label>Green</xmp:Label>"));
        assert!(out.contains("aescore:OverallScore>72"));
        assert!(out.contains("<rdf:li>aescore</rdf:li>"));
        assert!(out.contains("<rdf:li>aescore-70-89</rdf:li>"));
        assert!(out.contains("aescore-issue-exposure"));
        assert!(out.contains("<?xpacket end=\"w\"?>"));
    }

    #[test]
    fn merges_into_existing_and_preserves_foreign() {
        let existing = r#"<?xpacket begin="﻿" id="W5M0MpCehiHzreSzNTczkc9d"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="LightCraft">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about=""
    xmlns:dc="http://purl.org/dc/elements/1.1/"
    xmlns:xmp="http://ns.adobe.com/xap/1.0/"
    xmlns:lc="http://ns.lightcraft.app/lc/1.0/">
   <xmp:CreatorTool>LightCraft</xmp:CreatorTool>
   <xmp:Rating>0</xmp:Rating>
   <lc:settings>{"keep":"me"}</lc:settings>
  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta>
<?xpacket end="w"?>
"#;
        let out = merge_score(existing, &sample_report(), 4, Some("Green"));
        assert!(out.contains("<xmp:CreatorTool>LightCraft</xmp:CreatorTool>"));
        assert!(out.contains("<lc:settings>{&quot;keep&quot;:&quot;me&quot;}</lc:settings>") || out.contains("<lc:settings>{\"keep\":\"me\"}</lc:settings>"));
        assert!(out.contains("<xmp:Rating>4</xmp:Rating>"));
        assert!(!out.contains("<xmp:Rating>0</xmp:Rating>"));
        assert!(out.contains("<xmp:Label>Green</xmp:Label>"));
        assert!(out.contains("aescore:OverallScore>72"));
        assert!(out.contains("xmlns:aescore="));
    }

    #[test]
    fn rerun_replaces_score_not_duplicates() {
        let once = merge_score("", &sample_report(), 4, Some("Green"));
        let twice = merge_score(&once, &sample_report(), 5, Some("Blue"));
        assert_eq!(twice.matches("<aescore:OverallScore>").count(), 1);
        assert_eq!(twice.matches("<xmp:Rating>").count(), 1);
        assert!(twice.contains("<xmp:Rating>5</xmp:Rating>"));
        assert!(twice.contains("<xmp:Label>Blue</xmp:Label>"));
        assert!(!twice.contains("<rdf:li>aescore</rdf:li>\n    <rdf:li>aescore</rdf:li>"));
    }
}
