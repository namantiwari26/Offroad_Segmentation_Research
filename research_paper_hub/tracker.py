"""
Automatic Research Paper & Evidence Hub Tracker.

Appends timestamped benchmark, evaluation, export, quantization, training, and
figure-generation events to `research_paper_hub/metrics_log.jsonl`, refreshes
`research_paper_hub/latest_summary.json`, and updates the auto-synced sections
of `research_paper_hub/PROJECT_FACTS.md` and `research_paper_hub/CLAUDE_HANDOFF.md`.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
from datetime import datetime
from pathlib import Path
from typing import Any


HUB_DIR = Path(__file__).resolve().parent
REPO_ROOT = HUB_DIR.parent
METRICS_LOG_PATH = HUB_DIR / "metrics_log.jsonl"
LATEST_SUMMARY_PATH = HUB_DIR / "latest_summary.json"
PROJECT_FACTS_PATH = HUB_DIR / "PROJECT_FACTS.md"
CLAUDE_HANDOFF_PATH = HUB_DIR / "CLAUDE_HANDOFF.md"
FIGURES_DIR = HUB_DIR / "figures"

AUTO_START = "<!-- AUTO-TRACKER:START -->"
AUTO_END = "<!-- AUTO-TRACKER:END -->"


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _human_size(num_bytes: int) -> str:
    mb = num_bytes / (1024 * 1024)
    if mb >= 1.0:
        return f"{mb:.2f} MB ({num_bytes:,} B)"
    kb = num_bytes / 1024
    return f"{kb:.2f} KB ({num_bytes:,} B)"


def collect_artifact_inventory() -> dict[str, Any]:
    """Inspect current model weights, dataset file counts, and figures on disk."""
    weights_dir = REPO_ROOT / "backend" / "weights"
    weights: list[dict[str, Any]] = []
    if weights_dir.exists():
        for p in sorted(weights_dir.iterdir()):
            if p.is_file():
                st = p.stat()
                weights.append(
                    {
                        "name": p.name,
                        "rel_path": p.relative_to(REPO_ROOT).as_posix(),
                        "bytes": st.st_size,
                        "mb": round(st.st_size / (1024 * 1024), 4),
                        "mtime_iso": datetime.fromtimestamp(st.st_mtime)
                        .astimezone()
                        .isoformat(timespec="seconds"),
                    }
                )

    dataset_counts: dict[str, int] = {}
    ds_root = REPO_ROOT / "dataset" / "Offroad_Segmentation_Training_Dataset"
    for split in ("train", "val"):
        for sub in ("Color_Images", "Segmentation"):
            folder = ds_root / split / sub
            dataset_counts[f"{split}_{sub}"] = (
                sum(1 for entry in os.scandir(folder) if entry.is_file())
                if folder.exists()
                else 0
            )

    figures: list[dict[str, Any]] = []
    if FIGURES_DIR.exists():
        for p in sorted(FIGURES_DIR.iterdir()):
            if p.is_file() and p.suffix.lower() in {".png", ".svg", ".pdf"}:
                st = p.stat()
                figures.append(
                    {
                        "name": p.name,
                        "rel_path": p.relative_to(REPO_ROOT).as_posix(),
                        "bytes": st.st_size,
                        "mtime_iso": datetime.fromtimestamp(st.st_mtime)
                        .astimezone()
                        .isoformat(timespec="seconds"),
                    }
                )

    return {
        "weights": weights,
        "dataset_counts": dataset_counts,
        "figures": figures,
    }


def read_all_events() -> list[dict[str, Any]]:
    if not METRICS_LOG_PATH.exists():
        return []
    events: list[dict[str, Any]] = []
    with METRICS_LOG_PATH.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return events


def rebuild_summary() -> dict[str, Any]:
    """Aggregate `metrics_log.jsonl` and live workspace artifacts into `latest_summary.json`."""
    events = read_all_events()
    latest_by_type: dict[str, Any] = {}
    for ev in events:
        etype = ev.get("event_type", "unknown")
        latest_by_type[etype] = ev

    summary = {
        "updated_at": _now_iso(),
        "host": {
            "os": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
        },
        "total_logged_events": len(events),
        "latest_by_type": latest_by_type,
        "workspace_inventory": collect_artifact_inventory(),
    }

    HUB_DIR.mkdir(parents=True, exist_ok=True)
    with LATEST_SUMMARY_PATH.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return summary


def _replace_auto_block(file_path: Path, block_body: str) -> None:
    if not file_path.exists():
        return
    text = file_path.read_text(encoding="utf-8")
    replacement = f"{AUTO_START}\n{block_body.rstrip()}\n{AUTO_END}"
    if AUTO_START in text and AUTO_END in text:
        pre, rest = text.split(AUTO_START, 1)
        _, post = rest.split(AUTO_END, 1)
        updated = pre + replacement + post
    else:
        updated = text.rstrip() + "\n\n" + replacement + "\n"
    file_path.write_text(updated, encoding="utf-8")


def _format_auto_markdown(summary: dict[str, Any]) -> str:
    inv = summary.get("workspace_inventory", {})
    weights = inv.get("weights", [])
    ds_counts = inv.get("dataset_counts", {})
    figures = inv.get("figures", [])
    latest = summary.get("latest_by_type", {})

    lines = [
        f"_Last auto-synced: `{summary.get('updated_at', 'unknown')}` | Total logged events: `{summary.get('total_logged_events', 0)}`_",
        "",
        "### Auto-Synced Model Artifacts (`backend/weights/`)",
        "| Artifact | Size | Last Modified |",
        "| :--- | :--- | :--- |",
    ]
    if weights:
        for w in weights:
            lines.append(f"| `{w['rel_path']}` | {_human_size(w['bytes'])} | `{w['mtime_iso']}` |")
    else:
        lines.append("| _(none found)_ | - | - |")

    lines.extend(
        [
            "",
            "### Auto-Synced Dataset Split Counts",
            f"- `train/Color_Images`: **{ds_counts.get('train_Color_Images', 0)}** | `train/Segmentation`: **{ds_counts.get('train_Segmentation', 0)}**",
            f"- `val/Color_Images`: **{ds_counts.get('val_Color_Images', 0)}** | `val/Segmentation`: **{ds_counts.get('val_Segmentation', 0)}**",
            "",
            "### Auto-Synced Latest Logged Runs (by `event_type`)",
        ]
    )

    if latest:
        for etype, ev in sorted(latest.items()):
            ts = ev.get("timestamp", "unknown")
            src = ev.get("source_script", "unknown")
            metrics_json = json.dumps(ev.get("metrics", {}), ensure_ascii=False)
            if len(metrics_json) > 260:
                metrics_json = metrics_json[:257] + "..."
            lines.append(f"- **`{etype}`** (`{ts}`, via `{src}`): `{metrics_json}`")
    else:
        lines.append("- _(No events logged yet.)_")

    lines.extend(
        [
            "",
            "### Auto-Synced Generated Figures (`research_paper_hub/figures/`)",
        ]
    )
    if figures:
        for fig in figures:
            lines.append(f"- `{fig['rel_path']}` ({_human_size(fig['bytes'])}, `{fig['mtime_iso']}`)")
    else:
        lines.append("- _(No figures generated yet.)_")

    return "\n".join(lines)


def sync_markdown_docs(summary: dict[str, Any] | None = None) -> None:
    if summary is None:
        summary = rebuild_summary()
    block = _format_auto_markdown(summary)
    _replace_auto_block(PROJECT_FACTS_PATH, block)
    _replace_auto_block(CLAUDE_HANDOFF_PATH, block)


def record_event(
    event_type: str,
    metrics: dict[str, Any],
    config: dict[str, Any] | None = None,
    notes: str = "",
    source_script: str = "",
) -> dict[str, Any]:
    """Append an event to `metrics_log.jsonl` and update summary + Markdown docs."""
    HUB_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    event = {
        "timestamp": _now_iso(),
        "event_type": event_type,
        "source_script": source_script,
        "config": config or {},
        "metrics": metrics,
        "notes": notes,
    }

    with METRICS_LOG_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(event, ensure_ascii=False) + "\n")

    summary = rebuild_summary()
    sync_markdown_docs(summary)
    return event


def main() -> None:
    parser = argparse.ArgumentParser(description="Refresh research_paper_hub summaries.")
    parser.add_argument("--refresh", action="store_true", help="Rebuild latest_summary.json and sync Markdown blocks.")
    args = parser.parse_args()
    if args.refresh:
        summary = rebuild_summary()
        sync_markdown_docs(summary)
        print(f"Refreshed {LATEST_SUMMARY_PATH} ({summary['total_logged_events']} logged events).")


if __name__ == "__main__":
    main()
