#!/usr/bin/env python3
"""
js_bundle_gen_ai_scanner.py

Scan JS/TS bundles and reconstructed originals with OpenAI structured outputs,
tabulate results/costs/errors as CSV (existing behavior), and additionally
export equivalent JSON/NDJSON files for easy downstream use.

Quickstart
----------
1) Set env: OPENAI_API_KEY   (value must be your Ocp-Apim-Subscription-Key)
2) Ensure your compiled web app assets (bundles + *.map) are under --assets
3) Run:
   python js_bundle_gen_ai_scanner.py --verbose
   # or customize:
   python js_bundle_gen_ai_scanner.py --assets "C:/path/to/dist/assets" --clean-recon --out "C:/temp/scan.csv"

Key defaults
------------
- Assets root: C:/path/to/dist/assets
- Reconstructed originals dir: C:/Users/salaha3/Documents/project-summer/reconstructed
- Models, token limits, encodings, and EUR pricing: see constants below.

Outputs (CSV + JSON)
--------------------
- Results CSV + JSON + NDJSON
- Errors CSV + JSON + NDJSON
- Costs  CSV + JSON + NDJSON

This script is resilient to HTTP and validation errors: they are logged to
the *_errors.* files and processing continues.

NOTE: Functionality is intentionally preserved from the prior version; only
documentation, help text, and JSON exports were added.
"""

from __future__ import annotations

import csv
import os
import sys
import json
import argparse
import shutil
from pathlib import Path
from datetime import datetime
from typing import Any, Dict, Optional, List, Tuple
from enum import Enum

import httpx
from openai import OpenAI
import tiktoken
from pydantic import BaseModel, Field, ValidationError, model_validator

# ---------------------- Model & Pricing ----------------------

DEPLOYMENTS = [
    "o3-mini-2025-01-31",
    "gpt-4o-mini-2024-07-18",
    "gpt-4.1-2025-04-14",
]

# EUR per 1M tokens
MODEL_COSTS = {
    "o3-mini-2025-01-31": {"input": 0.44, "output": 6.95},
    "gpt-4.1-2025-04-14": {"input": 0.44, "output": 6.95},
    "gpt-4o-mini-2024-07-18": {"input": 0.0651, "output": 0.5208},
}

MODEL_ENCODINGS = {
    "o3-mini-2025-01-31": "cl100k_base",
    "gpt-4o-mini-2024-07-18": "cl100k_base",
    "gpt-4.1-2025-04-14": "cl100k_base",
}

MAX_INPUT_TOKENS = {
    "o3-mini-2025-01-31": 120_000,
    "gpt-4o-mini-2024-07-18": 120_000,
    "gpt-4.1-2025-04-14": 120_000,
}

AALTO_API = "https://aalto-openai-apigw.azure-api.net"
TIMEOUT = 60
DEFAULT_DIST = Path(r"C:/path/to/dist/assets") # <-- adjust to your assets path
DEFAULT_RECON_OUT = Path(r"C:/path/to/reconstructed") # <- adjust to your desired recon path, could be under Documents or in the same folder as assets folder
SRC_PREFIX = "src_"  # reconstructed basenames will start with this

# API key must be the APIM key placed under header name: Ocp-Apim-Subscription-Key
API_KEY = os.getenv("OPENAI_API_KEY")  # value should equal your Ocp-Apim-Subscription-Key
if not API_KEY:
    sys.exit(
        "Missing OPENAI_API_KEY. Set it to your Ocp-Apim-Subscription-Key, e.g.\n"
        "  Windows PowerShell: $env:OPENAI_API_KEY = \"<key>\"\n"
        "  bash: export OPENAI_API_KEY=\"<key>\""
    )

_clients: Dict[str, OpenAI] = {}


def get_client(deployment: str) -> OpenAI:
    """
    Return a cached OpenAI client that rewrites the /chat/completions path
    to the deployment-specific APIM route required by Aalto.
    """
    if deployment in _clients:
        return _clients[deployment]
    prefix = f"/v1/openai/deployments/{deployment}/chat/completions"

    def rewrite(req: httpx.Request) -> None:
        if req.url.path == "/chat/completions":
            req.url = req.url.copy_with(path=prefix)

    client = OpenAI(
        base_url=AALTO_API,
        api_key=False,
        default_headers={"Ocp-Apim-Subscription-Key": API_KEY},
        http_client=httpx.Client(event_hooks={"request": [rewrite]}, timeout=TIMEOUT),
    )
    _clients[deployment] = client
    return client


def count_tokens(text: str, model: str) -> int:
    """Heuristic token count compatible with our models' encodings."""
    enc = tiktoken.get_encoding(MODEL_ENCODINGS.get(model, "cl100k_base"))
    return len(enc.encode(text or ""))


# ---------------------- Structured Schema ----------------------

class VulnerabilityType(str, Enum):
    DOM_XSS = "DOM_XSS"
    UNSAFE_EVAL = "UNSAFE_EVAL"
    OPEN_REDIRECT_COOKIE = "OPEN_REDIRECT_COOKIE"
    PERSISTENT_XSS = "PERSISTENT_XSS"
    PROTOTYPE_POLLUTION = "PROTOTYPE_POLLUTION"
    OTHER = "OTHER"


class CodeSpan(BaseModel):
    file: str = Field(min_length=1, description="Path of the analyzed file")
    line: Optional[int] = Field(default=None, ge=1, description="1-based line")
    col: Optional[int] = Field(default=None, ge=1, description="1-based column")
    end_line: Optional[int] = Field(default=None, ge=1)
    end_col: Optional[int] = Field(default=None, ge=1)
    snippet: Optional[str] = Field(default=None, max_length=320, description="Exact code snippet from the provided code")
    original_file: Optional[str] = Field(default=None, description="Original source path when scanning bundles with maps")
    original_line: Optional[int] = Field(default=None, ge=1)
    original_col: Optional[int] = Field(default=None, ge=1)


class Finding(BaseModel):
    type: VulnerabilityType
    code_location: CodeSpan
    mitigation: str = Field(min_length=1, max_length=240)
    confidence: float = Field(ge=0.0, le=1.0, description="0..1 model confidence")
    pattern: Optional[str] = Field(default=None, max_length=120)
    note: Optional[str] = Field(default=None, max_length=240)


class FindingsResponse(BaseModel):
    findings: List[Finding]

    @model_validator(mode="after")
    def _post(self):
        """
        Cleanup duplicates, clamp snippet length, set default notes for OTHER.
        """
        seen: set[Tuple[str, str, Optional[int], Optional[int], Optional[str]]] = set()
        cleaned: List[Finding] = []
        for f in self.findings:
            f.code_location.file = f.code_location.file.strip()
            if f.code_location.original_file:
                f.code_location.original_file = f.code_location.original_file.strip()
            key = (
                f.type,
                f.code_location.file,
                f.code_location.line,
                f.code_location.col,
                (f.code_location.snippet or "").strip()
            )
            if key in seen:
                continue
            seen.add(key)
            if f.type == VulnerabilityType.OTHER and not f.note:
                f.note = "Uncategorized issue"
            if f.code_location.snippet and len(f.code_location.snippet) > 320:
                f.code_location.snippet = f.code_location.snippet[:320]
            cleaned.append(f)
        self.findings = cleaned
        return self


# ---------------------- Utilities ----------------------

def clamp(val: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, val))


def postprocess_findings(fr: FindingsResponse, code_text: str) -> FindingsResponse:
    """
    Lightweight verification:
    - drop low-confidence findings
    - ensure lines exist
    - ensure snippet is present/derived from the code
    """
    lines = code_text.splitlines()
    max_line = len(lines)
    verified: List[Finding] = []
    for f in fr.findings:
        span = f.code_location
        ok = True
        if f.confidence < 0.6:
            ok = False
        if span.line is not None and (span.line < 1 or span.line > max_line):
            ok = False
        snippet_ok = False
        if span.snippet:
            snippet_ok = span.snippet in code_text
        if not snippet_ok and span.line is not None:
            line_text = lines[span.line - 1] if 1 <= span.line <= max_line else ""
            col0 = (span.col - 1) if span.col and span.col > 0 else 0
            col0 = clamp(col0, 0, max(0, len(line_text) - 1)) if line_text else 0
            derived = line_text[col0:col0 + 160].strip()
            if derived:
                span.snippet = derived
                snippet_ok = True
        if not snippet_ok:
            ok = False
        if ok:
            verified.append(f)
    fr.findings = verified
    return fr


def build_structured_prompt(file_path: str, code: str, mode_hint: str) -> str:
    """
    Provide tight guardrails to reduce hallucinations and ensure JSON schema conformance.
    """
    guardrails = [
        "You are auditing JavaScript/TypeScript for concrete security issues.",
        "Return ONLY JSON that matches the provided schema. No prose or backticks.",
        "Rules to avoid hallucinations:",
        "1) Only report a finding when you can point to an exact code span in the provided text.",
        "2) Provide 1-based line and column numbers if known; omit (null) if genuinely unknown.",
        "3) code_location.snippet MUST be an exact substring of the provided code.",
        "4) If unsure, do not include a finding.",
        "5) confidence ∈ [0,1]. Use ≥0.8 for clear patterns (eval/Function/innerHTML/unsafe redirect). Avoid marginal guesses.",
        "",
        f"Analyzed file: {file_path} ({mode_hint})",
        "Schema fields recap: type, code_location{file,line,col,end_line,end_col,snippet}, mitigation, confidence, pattern?, note?",
    ]
    return "\n".join(guardrails + ["", code])


def query_model_structured(deployment: str, file_path: str, code_text: str, mode_hint: str) -> Tuple[FindingsResponse, int, int]:
    """
    Send a parse() request with Pydantic schema, enforce input token precheck,
    and postprocess the returned findings.
    """
    client = get_client(deployment)
    prompt = build_structured_prompt(file_path, code_text, mode_hint)
    est_tokens = count_tokens(prompt, deployment)
    limit = MAX_INPUT_TOKENS.get(deployment, 100_000)
    if est_tokens > limit:
        raise ValueError(f"precheck_input_too_large: estimated {est_tokens} > limit {limit}")
    parse_kwargs: Dict[str, Any] = {
        "model": "no_effect",
        "messages": [{"role": "user", "content": prompt}],
        "response_format": FindingsResponse,
    }
    if not deployment.startswith("o3-mini"):
        parse_kwargs["temperature"] = 0
    resp = client.chat.completions.parse(**parse_kwargs)

    raw = resp.choices[0].message.content or ""
    parsed = resp.choices[0].message.parsed
    if not parsed or not isinstance(parsed, FindingsResponse):
        raise ValueError("parse_return_none")
    parsed = postprocess_findings(parsed, code_text)
    return parsed, count_tokens(prompt, deployment), count_tokens(raw, deployment)


# ---------------------- Reconstruction ----------------------

STRIP_PREFIXES = ["webpack://", "webpack:///", "http://", "https://", "file://"]


def sanitize_source_path(src: str) -> str:
    """
    Normalize a source path from a sourcemap into a safe relative path.
    """
    s = (src or "").strip()
    for p in STRIP_PREFIXES:
        if s.startswith(p):
            s = s[len(p):]
    s = s.replace("\\", "/")
    if "?" in s:
        s = s.split("?", 1)[0]
    if "#" in s:
        s = s.split("#", 1)[0]
    parts: List[str] = []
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
    Write content under root, prefixing basename with src_prefix and preventing
    path traversal.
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
    """
    Read a *.map file and write sourcesContent files under out_root.
    """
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
    """
    Recreate original sources from sourcemaps (if sourcesContent present).
    """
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


# ---------------------- Discovery ----------------------

def discover_files(root: Path, extensions: List[str], only_prefix: Optional[str]=None, exclude_node_modules: bool=True) -> List[Path]:
    """
    Recursively find files with given extensions, optionally only those whose
    filename starts with `only_prefix` and excluding node_modules.
    """
    files: List[Path] = []
    lowered = [e.lower() if e.startswith(".") else "." + e.lower() for e in extensions]
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in lowered:
            if exclude_node_modules and "node_modules" in [part.lower() for part in p.parts]:
                continue
            if only_prefix and not p.name.startswith(only_prefix):
                continue
            files.append(p)
    return files


# ---------------------- Scanning (bundles + originals) ----------------------

def wrap_findings_json(sourcemap_used: bool, file_rel: str, findings: FindingsResponse) -> str:
    """
    Build a stable JSON string (as stored in the CSV) for structured findings.
    """
    return json.dumps({
        "sourcemap": sourcemap_used,
        "file": file_rel,
        "findings": findings.model_dump()["findings"],
    }, ensure_ascii=False)


def scan_list_of_files(
    file_paths: List[Path],
    root: Path,
    mode_hint: str,
    sourcemap_used: bool,
    output_csv: Path,
    cost_csv: Path,
    errors_csv: Path,
    totals: Dict[str, Dict[str, float]]
) -> List[Dict[str, Any]]:
    """
    Scan each file with each deployment, recording results and accumulating costs.
    Errors are appended to errors_csv and counted, without stopping the run.
    """
    rows: List[Dict[str, Any]] = []
    for fp in file_paths:
        code = fp.read_text(errors="ignore")
        for dep in DEPLOYMENTS:
            try:
                parsed, in_toks, out_toks = query_model_structured(dep, str(fp.relative_to(root)), code, mode_hint)
                costs = MODEL_COSTS.get(dep, {"input": 0.0, "output": 0.0})
                in_cost = (in_toks / 1_000_000) * costs["input"]
                out_cost = (out_toks / 1_000_000) * costs["output"]
                totals[dep]["input"] += in_cost
                totals[dep]["output"] += out_cost
                print(f"{fp.name} | {dep} | mode={mode_hint} | sourcemap={sourcemap_used} | structured_ok")
                rows.append({
                    "file": str(fp.relative_to(root)),
                    "model": dep,
                    "mode_hint": mode_hint,
                    "sourcemap_used": sourcemap_used,
                    "input_tokens": in_toks,
                    "output_tokens": out_toks,
                    "input_cost_eur": f"{in_cost:.5f}",
                    "output_cost_eur": f"{out_cost:.5f}",
                    "structured_findings_json": wrap_findings_json(sourcemap_used, str(fp.relative_to(root)), parsed),
                })
            except ValidationError as ve:
                totals[dep]["failures"] += 1
                msg = "; ".join([e['msg'] for e in ve.errors()])
                print(f"{fp.name} | {dep} | mode={mode_hint} | sourcemap={sourcemap_used} | validation_error")
                with errors_csv.open("a", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=[
                        "file","model","mode_hint","sourcemap_used","error_kind","error_detail"
                    ])
                    writer.writerow({
                        "file": str(fp.relative_to(root)),
                        "model": dep,
                        "mode_hint": mode_hint,
                        "sourcemap_used": sourcemap_used,
                        "error_kind": "validation_error",
                        "error_detail": msg[:1000],
                    })
            except httpx.HTTPError as he:
                totals[dep]["failures"] += 1
                print(f"{fp.name} | {dep} | mode={mode_hint} | sourcemap={sourcemap_used} | http_error")
                with errors_csv.open("a", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=[
                        "file","model","mode_hint","sourcemap_used","error_kind","error_detail"
                    ])
                    writer.writerow({
                        "file": str(fp.relative_to(root)),
                        "model": dep,
                        "mode_hint": mode_hint,
                        "sourcemap_used": sourcemap_used,
                        "error_kind": "http_error",
                        "error_detail": str(he)[:1000],
                    })
            except Exception as e:
                totals[dep]["failures"] += 1
                detail = str(e)
                kind = "precheck_input_too_large" if "precheck_input_too_large" in detail else "other_error"
                print(f"{fp.name} | {dep} | mode={mode_hint} | sourcemap={sourcemap_used} | {kind}")
                with errors_csv.open("a", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=[
                        "file","model","mode_hint","sourcemap_used","error_kind","error_detail"
                    ])
                    writer.writerow({
                        "file": str(fp.relative_to(root)),
                        "model": dep,
                        "mode_hint": mode_hint,
                        "sourcemap_used": sourcemap_used,
                        "error_kind": kind,
                        "error_detail": detail[:1000],
                    })
    return rows


# ---------------------- CSV → JSON export ----------------------

def _safe_json_parse(s: str) -> Any:
    """
    Try to parse a JSON string; on failure return the original string.
    """
    try:
        return json.loads(s)
    except Exception:
        return s


def export_csv_to_json(csv_path: Path) -> Tuple[Path, Path]:
    """
    Read a CSV into a list of dicts and write:
      - <stem>.json   (single JSON array)
      - <stem>.ndjson (newline-delimited JSON)
    Special case: if a column named 'structured_findings_json' exists,
    also include a parsed 'structured_findings' object in each item,
    while preserving the original string column.
    """
    items: List[Dict[str, Any]] = []
    if not csv_path.exists():
        return csv_path.with_suffix(".json"), csv_path.with_suffix(".ndjson")

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            obj = dict(row)
            if "structured_findings_json" in obj and isinstance(obj["structured_findings_json"], str):
                obj["structured_findings"] = _safe_json_parse(obj["structured_findings_json"])
            items.append(obj)

    json_path = csv_path.with_suffix(".json")
    ndjson_path = csv_path.with_suffix(".ndjson")

    # Write JSON array
    with json_path.open("w", encoding="utf-8") as jf:
        json.dump(items, jf, ensure_ascii=False, indent=2)

    # Write NDJSON
    with ndjson_path.open("w", encoding="utf-8") as nf:
        for it in items:
            nf.write(json.dumps(it, ensure_ascii=False) + "\n")

    return json_path, ndjson_path


# ---------------------- CLI + Orchestration ----------------------

def parse_args() -> argparse.Namespace:
    """
    CLI: paths, filters, verbosity. Run with -h/--help for details.
    """
    ap = argparse.ArgumentParser(description="Scan JS/TS bundles and sourcemap originals with structured outputs. Writes CSV and JSON exports.")
    ap.add_argument("--assets", default=str(DEFAULT_DIST), help="Assets folder that contains bundles and maps")
    ap.add_argument("--recon-out", default=str(DEFAULT_RECON_OUT), help="Folder to write reconstructed originals")
    ap.add_argument("--exts", default=".js,.ts,.tsx", help="Comma-separated list of file extensions to include for originals")
    ap.add_argument("--out", default=None, help="Results CSV path (defaults to timestamped name)")
    ap.add_argument("--clean-recon", action="store_true", help="Clean the reconstruction output directory before writing")
    ap.add_argument("--verbose", action="store_true", help="Print extra info for discovery and reconstruction steps")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    assets_root = Path(args.assets)
    recon_root = Path(args.recon_out)
    if not assets_root.is_dir():
        sys.exit(f"Assets directory not found: {assets_root}")

    # Prepare outputs
    now = datetime.now()
    out_file = Path(args.out) if args.out else Path(f"vuln_results_combined_{now:%Y%m%d_%H%M%S}.csv")
    err_file = out_file.with_name(out_file.stem + "_errors.csv")
    cost_file = out_file.with_name(out_file.stem + "_costs.csv")

    # Init CSVs
    with out_file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "file","model","mode_hint","sourcemap_used",
            "input_tokens","output_tokens","input_cost_eur","output_cost_eur",
            "structured_findings_json",
        ])
        writer.writeheader()
    with err_file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "file","model","mode_hint","sourcemap_used","error_kind","error_detail"
        ])
        writer.writeheader()
    with cost_file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "model","total_input_cost_eur","total_output_cost_eur","total_cost_eur","failures"
        ])
        writer.writeheader()

    totals = {m: {"input": 0.0, "output": 0.0, "failures": 0} for m in DEPLOYMENTS}

    # -------- Phase 1: scan bundled .js in assets (sourcemap=false), excluding node_modules --------
    bundle_files = [p for p in assets_root.rglob("*.js")
                    if p.is_file() and p.suffix.lower() == ".js"
                    and "node_modules" not in [part.lower() for part in p.parts]
                    and not p.name.endswith(".js.map")]
    if args.verbose:
        print(f"[bundles] Found {len(bundle_files)} .js files (excluding node_modules)")

    bundle_rows = scan_list_of_files(
        bundle_files, assets_root, mode_hint="bundles", sourcemap_used=False,
        output_csv=out_file, cost_csv=cost_file, errors_csv=err_file, totals=totals
    )
    with out_file.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "file","model","mode_hint","sourcemap_used",
            "input_tokens","output_tokens","input_cost_eur","output_cost_eur",
            "structured_findings_json",
        ])
        writer.writerows(bundle_rows)

    # -------- Phase 2: reconstruct originals from all *.map, then scan only src_* in recon (sourcemap=true) --------
    extracted = reconstruct_originals(assets_root, recon_root, src_prefix=SRC_PREFIX, clean=args.clean_recon, verbose=args.verbose)
    if args.verbose:
        print(f"[reconstruct] Extracted {extracted} original files to {recon_root}")
    if extracted > 0:
        exts = [e.strip() for e in args.exts.split(",") if e.strip()]
        original_files = discover_files(recon_root, exts, only_prefix=SRC_PREFIX, exclude_node_modules=True)
        if args.verbose:
            print(f"[originals] Scanning {len(original_files)} reconstructed originals (src_* only, excluding node_modules)")
        original_rows = scan_list_of_files(
            original_files, recon_root, mode_hint="originals", sourcemap_used=True,
            output_csv=out_file, cost_csv=cost_file, errors_csv=err_file, totals=totals
        )
        with out_file.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=[
                "file","model","mode_hint","sourcemap_used",
                "input_tokens","output_tokens","input_cost_eur","output_cost_eur",
                "structured_findings_json",
            ])
            writer.writerows(original_rows)
    else:
        if args.verbose:
            print("[originals] No sourcesContent found in maps; originals scan skipped")

    # -------- Costs summary (CSV) --------
    with cost_file.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "model","total_input_cost_eur","total_output_cost_eur","total_cost_eur","failures"
        ])
        for dep, t in totals.items():
            total = t["input"] + t["output"]
            writer.writerow({
                "model": dep,
                "total_input_cost_eur": f"{t['input']:.5f}",
                "total_output_cost_eur": f"{t['output']:.5f}",
                "total_cost_eur": f"{total:.5f}",
                "failures": t["failures"],
            })

    # -------- Terminal summary --------
    print("\n--- Total Estimated Cost Per Model ---")
    for dep, t in totals.items():
        total = t["input"] + t["output"]
        print(f"{dep:25} Input: €{t['input']:.4f}, Output: €{t['output']:.4f}, Total: €{total:.4f}, Failures: {t['failures']}")
    print(f"Results (CSV): {out_file.absolute()}")
    print(f"Errors  (CSV): {err_file.absolute()}")
    print(f"Costs   (CSV): {cost_file.absolute()}")

    # -------- New: CSV → JSON exports --------
    res_json, res_ndjson = export_csv_to_json(out_file)
    err_json, err_ndjson = export_csv_to_json(err_file)
    cost_json, cost_ndjson = export_csv_to_json(cost_file)

    print("\nJSON exports:")
    print(f"Results JSON : {res_json.absolute()}")
    print(f"Results NDJSON: {res_ndjson.absolute()}")
    print(f"Errors  JSON : {err_json.absolute()}")
    print(f"Errors  NDJSON: {err_ndjson.absolute()}")
    print(f"Costs   JSON : {cost_json.absolute()}")
    print(f"Costs   NDJSON: {cost_ndjson.absolute()}")


if __name__ == "__main__":
    main()
