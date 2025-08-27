
from __future__ import annotations
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple
import csv, json

def write_csv(path: Path, fieldnames: List[str], rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

def write_json_array(path: Path, items: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as jf:
        json.dump(items, jf, ensure_ascii=False, indent=2)

def write_ndjson(path: Path, items: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as nf:
        for it in items:
            nf.write(json.dumps(it, ensure_ascii=False) + "\n")
