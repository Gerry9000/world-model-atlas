#!/usr/bin/env -S cargo +nightly -Zscript
---cargo
[package]
edition = "2024"

[dependencies]
serde_json = "1.0.157"
---

// Purpose: Validate world-model-atlas README, media refs, Schema 0.0.2 catalog, and snapshot digest.
// Why not native: Enforces TOC anchors, zero HTML tables, 3-tier pillar/license schema, and snapshot parity.
// Non-goals: Network link crawling.
// LOC ceiling <= 250.
// Retire when: Promoted into a shared awesome-list Rust CLI.

use serde_json::Value;
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

const REQUIRED_FILES: &[&str] = &[
    "README.md", "LICENSE", "CONTRIBUTING.md", ".gitignore",
    "docs/curation-standards.md", "data/world-model-catalog.json", "data/world-models-v1.json",
];
const VALID_TIERS: &[&str] = &["J", "L", "G", "B", "C"];
const VALID_PILLARS: &[&str] = &[
    "core_jepa", "collapse_prevention", "embodied_control",
    "multimodal_vision_language", "code_world_models", "theory_and_eval",
];

#[derive(Debug, PartialEq, Eq)]
enum ValidationOutcome { Fatal(String), Complete(Vec<String>) }

fn github_slug(heading: &str) -> String {
    let mut slug = String::from("#");
    for ch in heading.to_lowercase().chars() {
        if ch.is_alphanumeric() || ch == '_' || ch.is_whitespace() || ch == '-' {
            slug.push(if ch == ' ' { '-' } else { ch });
        }
    }
    slug
}

fn heading_slugs(lines: &[&str]) -> BTreeSet<String> {
    lines.iter().filter(|l| l.starts_with('#')).map(|l| github_slug(l.trim_start_matches('#').trim())).collect()
}

fn toc_links(text: &str) -> Vec<(String, String)> {
    let (mut links, mut cursor) = (Vec::new(), 0);
    while let Some(rel) = text[cursor..].find('[') {
        let ls = cursor + rel + 1;
        let Some(cr) = text[ls..].find(']') else { break };
        let close = ls + cr;
        if close > ls && text[close + 1..].starts_with('(') {
            let a_start = close + 2;
            if let Some(er) = text[a_start..].find(')') {
                let anchor = &text[a_start..a_start + er];
                if anchor.starts_with('#') && anchor.len() > 1 {
                    links.push((text[ls..close].to_owned(), anchor.to_owned()));
                }
                cursor = a_start + er + 1;
                continue;
            }
        }
        cursor = ls;
    }
    links
}

fn media_references(text: &str) -> BTreeSet<String> {
    let (mut refs, mut cursor) = (BTreeSet::new(), 0);
    while let Some(rel) = text[cursor..].find("src=") {
        let start = cursor + rel + 4;
        let Some(q) = text[start..].chars().next() else { break };
        if q != '\'' && q != '"' { cursor = start; continue; }
        let vs = start + q.len_utf8();
        let Some((er, _)) = text[vs..].char_indices().find(|(_, c)| *c == '\'' || *c == '"') else { break };
        if let Some(name) = text[vs..vs + er].strip_prefix("media/").filter(|n| !n.is_empty()) {
            refs.insert(name.to_owned());
        }
        cursor = vs + er + 1;
    }
    refs
}

fn validate_catalog_and_snapshot(root: &Path, errors: &mut Vec<String>) {
    let Ok(raw) = fs::read_to_string(root.join("data/world-model-catalog.json")) else { return };
    let data: Value = match serde_json::from_str(&raw) {
        Ok(v) => v,
        Err(e) => { errors.push(format!("Invalid JSON in data/world-model-catalog.json: {e}")); return; }
    };
    if data.get("schema_version").and_then(Value::as_str) != Some("0.0.2") {
        errors.push("data/world-model-catalog.json must declare schema_version '0.0.2'".to_owned());
    }
    if data.get("verification_gates").and_then(Value::as_array).map_or(0, Vec::len) != 6 {
        errors.push("data/world-model-catalog.json must declare exactly 6 verification_gates".to_owned());
    }
    let Some(entries) = data.get("entries").and_then(Value::as_array) else {
        errors.push("data/world-model-catalog.json missing 'entries' array".to_owned());
        return;
    };
    if entries.is_empty() { errors.push("Catalog 'entries' array must not be empty".to_owned()); }
    let mut seen = BTreeSet::new();
    for (idx, item) in entries.iter().enumerate() {
        for field in ["id", "name", "tier", "status", "summary"] {
            if item.get(field).and_then(Value::as_str).unwrap_or("").is_empty() {
                errors.push(format!("Entry {idx} missing non-empty '{field}'"));
            }
        }
        let tier = item.get("tier").and_then(Value::as_str).unwrap_or("");
        if !VALID_TIERS.contains(&tier) { errors.push(format!("Entry {idx} invalid tier '{tier}'")); }
        let status = item.get("status").and_then(Value::as_str).unwrap_or("");
        match item.get("research_pillar") {
            Some(Value::String(p)) if VALID_PILLARS.contains(&p.as_str()) => {}
            Some(Value::Null) if status == "unverified" => {}
            _ => errors.push(format!("Entry {idx} has invalid research_pillar")),
        }
        if item.get("modalities").and_then(Value::as_array).map_or(true, Vec::is_empty) {
            errors.push(format!("Entry {idx} missing non-empty 'modalities' array"));
        }
        if !item.get("licenses").is_some_and(Value::is_object) {
            errors.push(format!("Entry {idx} missing 'licenses' object"));
        }
        if !item.get("open_weights").is_some_and(Value::is_boolean) {
            errors.push(format!("Entry {idx} missing boolean 'open_weights'"));
        }
        if let Some(id) = item.get("id").and_then(Value::as_str) {
            if !seen.insert(id.to_owned()) { errors.push(format!("Duplicate catalog entry id: '{id}'")); }
        }
    }
    if let Ok(snap_raw) = fs::read_to_string(root.join("data/world-models-v1.json")) {
        match serde_json::from_str::<Value>(&snap_raw) {
            Ok(snap) => {
                let expected = data.get("research_atlas_snapshot_sha256").and_then(Value::as_str);
                let actual = snap.get("snapshot_sha256").and_then(Value::as_str);
                if expected.is_none() || expected != actual {
                    errors.push(format!("Snapshot sha256 mismatch: catalog={expected:?} vs snapshot={actual:?}"));
                }
            }
            Err(e) => errors.push(format!("Invalid JSON in data/world-models-v1.json: {e}")),
        }
    }
}

fn validate_repository(root: &Path) -> ValidationOutcome {
    let mut errors = Vec::new();
    for required in REQUIRED_FILES {
        if !root.join(required).exists() { errors.push(format!("Missing required file: {required}")); }
    }
    let readme_path = root.join("README.md");
    if !readme_path.exists() { return ValidationOutcome::Fatal("FATAL: README.md not found!".to_owned()); }
    let readme_text = match fs::read_to_string(&readme_path) {
        Ok(s) => s.replace("\r\n", "\n"),
        Err(e) => return ValidationOutcome::Fatal(format!("FATAL: Unable to read README.md: {e}")),
    };
    let lines: Vec<&str> = readme_text.lines().collect();
    for (idx, line) in lines.iter().enumerate() {
        if line.contains('\u{2014}') || line.contains("&mdash;") {
            errors.push(format!("Line {}: Forbidden em dash found. Use '--' or '-'.", idx + 1));
        }
        if line.to_lowercase().contains("<table") {
            errors.push(format!("Line {}: Forbidden raw HTML <table> tag. Use Markdown pipe tables.", idx + 1));
        }
    }
    let slugs = heading_slugs(&lines);
    let toc_prefix: String = readme_text.chars().take(5000).collect();
    for (label, anchor) in toc_links(&toc_prefix) {
        if !slugs.contains(&anchor) { errors.push(format!("TOC link '{label}' references missing anchor '{anchor}'")); }
    }
    let media_dir = root.join("media");
    for reference in media_references(&readme_text) {
        if !media_dir.join(&reference).exists() { errors.push(format!("Missing media file: media/{reference}")); }
    }
    validate_catalog_and_snapshot(root, &mut errors);
    ValidationOutcome::Complete(errors)
}

fn repository_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR"))).to_path_buf()
}

fn main() -> ExitCode {
    match validate_repository(&repository_root()) {
        ValidationOutcome::Fatal(msg) => { println!("{msg}"); ExitCode::from(1) }
        ValidationOutcome::Complete(errs) if !errs.is_empty() => {
            println!("Quality Gate FAILED with {} error(s):", errs.len());
            for err in errs { println!("  - {err}"); }
            ExitCode::from(1)
        }
        ValidationOutcome::Complete(_) => {
            println!("Quality Gate PASSED: Zero em dashes, zero HTML tables, TOC anchors, media, Schema 0.0.2 catalog, and snapshot digest verified.");
            ExitCode::SUCCESS
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct TestRepo(PathBuf);
    impl TestRepo {
        fn new() -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let path = std::env::temp_dir().join(format!("wma-val-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
            fs::create_dir(&path).unwrap();
            for req in REQUIRED_FILES.iter().filter(|p| !p.starts_with("data/") && **p != "README.md") {
                let f = path.join(req);
                if let Some(p) = f.parent() { fs::create_dir_all(p).unwrap(); }
                fs::write(f, "fixture").unwrap();
            }
            fs::create_dir_all(path.join("data")).unwrap();
            fs::write(path.join("data/world-models-v1.json"), r#"{"snapshot_sha256":"abc123"}"#).unwrap();
            fs::write(
                path.join("data/world-model-catalog.json"),
                r#"{"schema_version":"0.0.2","research_atlas_snapshot_sha256":"abc123","verification_gates":[1,2,3,4,5,6],"entries":[{"id":"e1","name":"V-JEPA 2","tier":"J","research_pillar":"core_jepa","status":"verified","modalities":["video"],"open_weights":true,"licenses":{"arxiv_metadata":"CC0-1.0","code":"MIT","weights":"MIT"},"summary":"Video JEPA"}]}"#,
            ).unwrap();
            fs::create_dir_all(path.join("media")).unwrap();
            fs::write(path.join("media/demo.svg"), "<svg/>").unwrap();
            fs::write(path.join("README.md"), "# Overview\n\n- [Overview](#overview)\n\n<img src=\"media/demo.svg\">\n").unwrap();
            Self(path)
        }
    }
    impl Drop for TestRepo { fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); } }

    #[test]
    fn valid_repo_passes() {
        let r = TestRepo::new();
        assert_eq!(validate_repository(&r.0), ValidationOutcome::Complete(Vec::new()));
    }

    #[test]
    fn catches_em_dash_html_table_missing_anchor_media_and_schema_drift() {
        let r = TestRepo::new();
        fs::write(r.0.join("README.md"), "# Overview\n\u{2014}\n<table></table>\n[Bad](#nope)\n<img src='media/missing.svg'>\n").unwrap();
        fs::write(r.0.join("data/world-model-catalog.json"), r#"{"schema_version":"1.0.0","research_atlas_snapshot_sha256":"wrong","verification_gates":[],"entries":[{"id":"e1","name":"X","tier":"Z","research_pillar":"bad","status":"verified","summary":"s"}]}"#).unwrap();
        let ValidationOutcome::Complete(errs) = validate_repository(&r.0) else { panic!() };
        for needle in ["em dash", "<table>", "#nope", "media/missing.svg", "0.0.2", "6 verification_gates", "invalid tier", "invalid research_pillar", "Snapshot sha256 mismatch"] {
            assert!(errs.iter().any(|e| e.contains(needle)), "missing '{needle}' in {errs:?}");
        }
    }
}
