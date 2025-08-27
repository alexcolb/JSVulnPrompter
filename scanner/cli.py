
from __future__ import annotations

import argparse
import os
from pathlib import Path
from datetime import datetime
from typing import Any, Dict, List, Optional
from pydantic import ValidationError

from .core import (
    DEFAULT_DEPLOYMENTS,
    query_model_structured,
)
from .reconstruct import reconstruct_originals
from .exporter import write_csv, write_json_array, write_ndjson

RESULT_FIELDS = [
    "file","model","mode_hint","sourcemap_used",
    "input_tokens","output_tokens","structured_findings_json",
]
ERROR_FIELDS = [
    "file","model","mode_hint","sourcemap_used","error_kind","error_detail"
]
SUMMARY_FIELDS = [
    "model","total_input_tokens","total_output_tokens","failures"
]

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Scan JS/TS bundles OR sourcemap originals with structured outputs. Select output format(s)."
    )
    ap.add_argument("--api-base", default=os.getenv("OPENAI_API_BASE"), help="API base URL (e.g. https://.../v1). Can be set via OPENAI_API_BASE")
    ap.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY"), help="Subscription key; can be set via OPENAI_API_KEY")
    ap.add_argument("--http-timeout", type=int, default=60, help="HTTP API request timeout in seconds")

    # Inputs
    ap.add_argument("--mode", choices=["bundles","originals"], default="bundles", help="Scan compiled bundles OR reconstructed originals")
    ap.add_argument("--assets", default=str(Path.cwd()), help="Assets root (bundles + *.map)")
    ap.add_argument("--recon-out", default=str(Path.cwd() / ".reconstructed"), help="Folder to write reconstructed originals")
    ap.add_argument("--src-prefix", default="src_", help="Prefix for reconstructed files")
    ap.add_argument("--exts", default=".js,.ts,.tsx", help="Extensions to include when scanning originals")
    ap.add_argument("--glob", default="**/*.js", help="Glob for bundle scanning (ignored for originals mode)")
    ap.add_argument("--include-node-modules", action="store_true", help="Include files under node_modules")

    # Models / behavior
    ap.add_argument("--deployments", default=",".join(DEFAULT_DEPLOYMENTS), help="Comma-separated deployments to use")
    ap.add_argument("--temperature", type=float, default=None, help="Temperature for non-tool models (set None to omit)")
    ap.add_argument("--max-input-tokens", type=int, default=120000, help="Input token soft limit to avoid overflows")
    ap.add_argument("--no-postprocess", action="store_true", help="Disable additional postprocessing filter")

    # Outputs
    ap.add_argument("--out", default=None, help="Base output filename (without extension). Defaults to timestamped stem")
    ap.add_argument("-o","--format", choices=["csv","json","ndjson"], action="append", default=["csv"],
                    help="Output format(s). Can be repeated. Default: csv")
    ap.add_argument("--verbose", action="store_true", help="Verbose logging")
    return ap.parse_args()


def discover_bundles(root: Path, pattern: str, include_node_modules: bool) -> List[Path]:
    files: List[Path] = []
    for p in root.glob(pattern):
        if p.is_file():
            if not include_node_modules and "node_modules" in [part.lower() for part in p.parts]:
                continue
            files.append(p)
    return files


def discover_originals(root: Path, exts: List[str], only_prefix: Optional[str], include_node_modules: bool) -> List[Path]:
    files: List[Path] = []
    lowered = [e.lower() if e.startswith('.') else '.' + e.lower() for e in exts]
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in lowered:
            if only_prefix and not p.name.startswith(only_prefix):
                continue
            if not include_node_modules and "node_modules" in [part.lower() for part in p.parts]:
                continue
            files.append(p)
    return files

def _effective_temperature(deployment: str, user_temp: Optional[float]) -> Optional[float]:
    """
    Some deployments (e.g., o3-* reasoning models) don't support 'temperature'.
    If user provided a temperature, omit it for those models.
    """
    if user_temp is None:
        return None
    if deployment.startswith("o3-"):
        return None
    return user_temp


def main() -> None:
    args = parse_args()

    if not args.api_base:
        raise SystemExit("Missing --api-base (or set OPENAI_API_BASE)")
    if not args.api_key:
        raise SystemExit("Missing --api-key (or set OPENAI_API_KEY)")

    assets_root = Path(args.assets)
    recon_root = Path(args.recon_out)
    if not assets_root.is_dir():
        raise SystemExit(f"Assets directory not found: {assets_root}")

    # Outputs
    stem = Path(args.out).with_suffix('').name if args.out else f"vuln_results_{datetime.now():%Y%m%d_%H%M%S}"
    results_paths = {fmt: Path(f"{stem}.{fmt}") for fmt in args.format}
    errors_paths = {fmt: Path(f"{stem}_errors.{fmt}") for fmt in args.format}
    summary_paths = {fmt: Path(f"{stem}_summary.{fmt}") for fmt in args.format}

    deployments = [d.strip() for d in args.deployments.split(",") if d.strip()]
    enable_post = not args.no_postprocess

    # ---- Discover files depending on mode ----
    if args.mode == "bundles":
        bundle_files = discover_bundles(assets_root, args.glob, args.include_node_modules)
        if args.verbose:
            print(f"[bundles] Found {len(bundle_files)} files via glob '{args.glob}' (include_node_modules={args.include_node_modules})")
        file_tuples = [(assets_root, f) for f in bundle_files]
        sourcemap_used = False
        mode_hint = "bundles"
    else:
        # originals: reconstruct first, then scan only src_* with provided exts
        if args.verbose:
            print("[originals] reconstructing from sourcemaps...")
        from .reconstruct import reconstruct_originals  # local import
        extracted = reconstruct_originals(assets_root, recon_root, src_prefix=args.src_prefix, clean=True, verbose=args.verbose)
        if args.verbose:
            print(f"[originals] Extracted {extracted} files to {recon_root}")
        exts = [e.strip() for e in args.exts.split(",") if e.strip()]
        originals = discover_originals(recon_root, exts, only_prefix=args.src_prefix, include_node_modules=args.include_node_modules)
        if args.verbose:
            print(f"[originals] Scanning {len(originals)} files (prefix='{args.src_prefix}', exts={exts})")
        file_tuples = [(recon_root, f) for f in originals]
        sourcemap_used = True
        mode_hint = "originals"

    # ---- Scan ----
    result_rows: List[Dict[str, Any]] = []
    error_rows: List[Dict[str, Any]] = []
    summary: Dict[str, Dict[str, int]] = {d: {"total_input_tokens": 0, "total_output_tokens": 0, "failures": 0} for d in deployments}

    for root, fp in file_tuples:
        code = fp.read_text(errors="ignore")
        rel = str(fp.relative_to(root))
        for dep in deployments:
            try:
                temp = _effective_temperature(dep, args.temperature)
                parsed, in_toks, out_toks = query_model_structured(
                    api_base=args.api_base,
                    api_key=args.api_key,
                    deployment=dep,
                    file_path=rel,
                    code_text=code,
                    mode_hint=mode_hint,
                    temperature=temp,
                    max_input_tokens=args.max_input_tokens,
                    enable_postprocess=enable_post
                )
                summary[dep]["total_input_tokens"] += in_toks
                summary[dep]["total_output_tokens"] += out_toks

                result_rows.append({
                    "file": rel,
                    "model": dep,
                    "mode_hint": mode_hint,
                    "sourcemap_used": sourcemap_used,
                    "input_tokens": in_toks,
                    "output_tokens": out_toks,
                    "structured_findings_json": parsed.model_dump_json(),
                })
                if args.verbose:
                    print(f"{fp.name} | {dep} | {mode_hint} | map={sourcemap_used} | ok")
            except ValidationError as ve:
                summary[dep]["failures"] += 1
                msg = "; ".join([e['msg'] for e in ve.errors()])
                error_rows.append({
                    "file": rel,
                    "model": dep,
                    "mode_hint": mode_hint,
                    "sourcemap_used": sourcemap_used,
                    "error_kind": "validation_error",
                    "error_detail": msg[:1000],
                })
                if args.verbose:
                    print(f"{fp.name} | {dep} | validation_error")
            except Exception as e:
                summary[dep]["failures"] += 1
                detail = str(e)
                kind = "precheck_input_too_large" if "precheck_input_too_large" in detail else "other_error"
                error_rows.append({
                    "file": rel,
                    "model": dep,
                    "mode_hint": mode_hint,
                    "sourcemap_used": sourcemap_used,
                    "error_kind": kind,
                    "error_detail": detail[:1000],
                })
                if args.verbose:
                    print(f"{fp.name} | {dep} | {kind}")

    # ---- Write outputs in requested formats ----
    for fmt in args.format:
        # results
        if fmt == "csv":
            write_csv(results_paths[fmt], RESULT_FIELDS, result_rows)
        elif fmt == "json":
            from json import loads
            # also add parsed 'structured_findings' for convenience
            enriched = []
            for r in result_rows:
                obj = dict(r)
                try:
                    obj["structured_findings"] = loads(obj["structured_findings_json"])
                except Exception:
                    obj["structured_findings"] = obj["structured_findings_json"]
                enriched.append(obj)
            write_json_array(results_paths[fmt], enriched)
        elif fmt == "ndjson":
            from json import dumps, loads
            enriched = []
            for r in result_rows:
                obj = dict(r)
                try:
                    obj["structured_findings"] = loads(obj["structured_findings_json"])
                except Exception:
                    obj["structured_findings"] = obj["structured_findings_json"]
                enriched.append(obj)
            write_ndjson(results_paths[fmt], enriched)

        # errors
        if fmt == "csv":
            write_csv(errors_paths[fmt], ERROR_FIELDS, error_rows)
        elif fmt == "json":
            write_json_array(errors_paths[fmt], error_rows)
        elif fmt == "ndjson":
            write_ndjson(errors_paths[fmt], error_rows)

        # summary
        summ_rows = [dict(model=k, **v) for k, v in summary.items()]
        if fmt == "csv":
            write_csv(summary_paths[fmt], SUMMARY_FIELDS, summ_rows)
        elif fmt == "json":
            write_json_array(summary_paths[fmt], summ_rows)
        elif fmt == "ndjson":
            write_ndjson(summary_paths[fmt], summ_rows)

    # ---- Terminal summary ----
    print("\n--- Token Summary Per Model ---")
    for dep, t in summary.items():
        print(f"{dep:25} In: {t['total_input_tokens']}, Out: {t['total_output_tokens']}, Failures: {t['failures']}")
    for label, paths in (("Results", results_paths), ("Errors", errors_paths), ("Summary", summary_paths)):
        sel = ", ".join([f"{k}:{v}" for k,v in paths.items()])
        print(f"{label}: {sel}")
