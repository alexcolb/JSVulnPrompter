
from __future__ import annotations
from pathlib import Path
import json
import shutil
from typing import List, Optional

STRIP_PREFIXES = ["webpack://", "webpack:///", "http://", "https://", "file://"]

def sanitize_source_path(src: str) -> str:
    """Normalize a source path from a sourcemap into a safe relative path."""
    s = (src or "").strip()
    for p in STRIP_PREFIXES:
        if s.startswith(p):
            s = s[len(p):]
    s = s.replace("\\", "/")
    if "?" in s:
        s = s.split("?", 1)[0]
    if "#" in s:
        s = s.split("#", 1)[0]
    parts = []
    for seg in s.split("/"):
        if not seg or seg == ".":
            continue
        if seg == "..":
            if parts:
                parts.pop()
            continue
        parts.append(seg)
    if not parts:
        return "source_0.js"
    return "/".join(parts)

def is_within(base: Path, target: Path) -> bool:
    """Return True iff target is inside base (after resolving)."""
    try:
        base = base.resolve()
        target = target.resolve()
        return str(target).startswith(str(base))
    except Exception:
        return False

def write_file_safe_with_src_prefix(root: Path, rel: str, content: str, src_prefix: str) -> Path:
    """
    Write content under root, prefixing basename with src_prefix and preventing path traversal.
    """
    rel_path = Path(rel)
    if "." not in rel_path.name:
        rel_path = rel_path.with_name(rel_path.name + ".js")
    base = rel_path.name
    new_name = base if base.startswith(src_prefix) else (src_prefix + base)
    dest = (root / rel_path.parent / new_name)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not is_within(root, dest):
        safe_name = ("_unsafe_" + (rel_path.parent / new_name).as_posix().replace("/", "_"))
        dest = root / safe_name
        dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(content, encoding="utf-8", errors="ignore")
    return dest

def extract_from_map_to_out(map_path: Path, out_root: Path, src_prefix: str) -> List[Path]:
    """Read a *.map file and write sourcesContent files under out_root."""
    out_files: List[Path] = []
    try:
        raw = map_path.read_text(encoding="utf-8", errors="ignore")
        data = json.loads(raw)
    except Exception:
        return out_files
    sources = data.get("sources") or []
    contents = data.get("sourcesContent") or []
    if not sources or not contents:
        return out_files
    for i, src in enumerate(sources):
        if i >= len(contents) or contents[i] is None:
            continue
        rel = sanitize_source_path(str(src))
        written = write_file_safe_with_src_prefix(out_root, rel, str(contents[i]), src_prefix)
        out_files.append(written)
    return out_files

def reconstruct_originals(maps_root: Path, out_root: Path, src_prefix: str, clean: bool=False, verbose: bool=False) -> int:
    """Recreate original sources from sourcemaps (if sourcesContent present)."""
    if clean and out_root.exists():
        shutil.rmtree(out_root, ignore_errors=True)
    out_root.mkdir(parents=True, exist_ok=True)
    total_sources = 0
    total_maps = 0
    for mp in maps_root.rglob("*.map"):
        total_maps += 1
        outs = extract_from_map_to_out(mp, out_root, src_prefix)
        total_sources += len(outs)
        if verbose and outs:
            try:
                rel = mp.relative_to(maps_root)
            except Exception:
                rel = mp.name
            print(f"[ok] {rel} -> {len(outs)} files")
    manifest = out_root / "_reconstructed_manifest.txt"
    with manifest.open("w", encoding="utf-8") as f:
        f.write(f"Reconstructed {total_sources} files from root {maps_root}\n")
        for p in out_root.rglob("*"):
            if p.is_file() and p.name != "_reconstructed_manifest.txt":
                f.write(str(p.resolve()) + "\n")
    if verbose:
        print(f"Reconstructed {total_sources} original files from {total_maps} sourcemaps into: {out_root.resolve()}")
        print(f"Manifest: {manifest.resolve()}")
    return total_sources
