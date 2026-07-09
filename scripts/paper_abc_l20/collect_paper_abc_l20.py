#!/usr/bin/env python3
import csv
import json
import re
from pathlib import Path


ROOT = Path("/home/panziyu/GeoPTv2/GeoPT")
OUT_DIR = ROOT / "analysis" / "paper_abc_l20"
STATUS_PATH = OUT_DIR / "status.json"
CSV_PATH = OUT_DIR / "paper_abc_l20_metrics.csv"
MD_PATH = OUT_DIR / "paper_abc_l20_summary.md"

PATTERNS = {
    "rel_err": re.compile(r"^test rel_err:(.+)$"),
    "mse": re.compile(r"^test mse:(.+)$"),
    "mae": re.compile(r"^test mae:(.+)$"),
}

PAPER_REL = {
    ("aircraft", "a"): 0.110,
    ("aircraft", "b"): 0.199,
    ("aircraft", "c"): 0.118,
    ("nasa", "a"): 0.100,
    ("nasa", "b"): 0.099,
    ("nasa", "c"): 0.112,
    ("dtchull", "a"): 0.181,
    ("dtchull", "b"): 0.190,
    ("dtchull", "c"): 0.211,
    ("crash", "a"): 0.198,
    ("crash", "b"): 0.225,
    ("crash", "c"): 0.193,
}


def parse_float(raw):
    text = raw.strip()
    try:
        return float(text)
    except ValueError:
        return None


def parse_blocks(log_path):
    blocks = []
    current = {}
    if not log_path.exists():
        return blocks
    for line in log_path.read_text(errors="ignore").splitlines():
        for key, pattern in PATTERNS.items():
            match = pattern.match(line.strip())
            if not match:
                continue
            value = parse_float(match.group(1))
            current[key] = value
            if key == "mae":
                blocks.append(current)
                current = {}
            break
    return blocks


def main():
    if Path.cwd() != ROOT:
        raise SystemExit(f"Must run from {ROOT}, got {Path.cwd()}")
    status = json.loads(STATUS_PATH.read_text())
    rows = []
    for job in status["jobs"]:
        blocks = parse_blocks(Path(job["log"]))
        sampled = blocks[-2] if len(blocks) >= 2 else {}
        full = blocks[-1] if blocks else {}
        rows.append(
            {
                "dataset": job["dataset"],
                "label": job["label"],
                "method": job["method"],
                "state": job["state"],
                "pid": job.get("pid", ""),
                "gpu": job.get("gpu", ""),
                "save_name": job["save_name"],
                "source_script": job["source_script"],
                "paper_rel_l2": PAPER_REL.get((job["dataset"], job["label"]), ""),
                "sampled_rel_err": sampled.get("rel_err", ""),
                "sampled_mse": sampled.get("mse", ""),
                "sampled_mae": sampled.get("mae", ""),
                "full_rel_err": full.get("rel_err", ""),
                "full_mse": full.get("mse", ""),
                "full_mae": full.get("mae", ""),
                "log": job["log"],
                "note": job.get("note", ""),
            }
        )

    with CSV_PATH.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Paper a/b/c L20 Metrics",
        "",
        f"- Output directory: `{OUT_DIR}`",
        f"- Status: `{STATUS_PATH}`",
        f"- CSV: `{CSV_PATH}`",
        "",
        "| Dataset | Label | Method | State | Full Rel Err | Full MAE | Full MSE | Paper Rel L2 | Save name |",
        "|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            "| {dataset} | {label} | {method} | {state} | {full_rel_err} | {full_mae} | {full_mse} | {paper_rel_l2} | `{save_name}` |".format(
                **row
            )
        )
    MD_PATH.write_text("\n".join(lines) + "\n")
    print(f"Wrote {CSV_PATH}")
    print(f"Wrote {MD_PATH}")


if __name__ == "__main__":
    main()
