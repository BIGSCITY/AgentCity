"""Read the public parts of local experiment records for the dashboard."""

from __future__ import annotations

import os
import re
from pathlib import Path

from agents.modern_runtime import read_object


def outputs(home: Path, run: dict) -> dict[str, Path]:
    paths = {
        "run.json": home / "run.json",
        "candidate.patch": home / "candidate.patch",
        "publication-preview.json": home / "publication-preview.json",
    }
    work = Path((run.get("validation") or {}).get("directory") or home / "validation")
    for stage in ("registration", "smoke", "benchmark"):
        paths[f"{stage}.log"] = work / f"{stage}.log"
    benchmark = run["stages"].get("benchmark", {}).get("result", {})
    names = {
        "metrics_json": "metrics.json", "metrics_csv": "metrics.csv",
        "resolved_config": "resolved_config.json", "runtime_info": "runtime_info.json",
        "predictions": "predictions.npz", "search_report": "search.json",
    }
    for key, name in names.items():
        if value := benchmark.get("artifacts", {}).get(key):
            paths[name] = Path(value)
    return {
        name: path.resolve() for name, path in paths.items()
        if path.is_file() and path.resolve().is_relative_to(home.resolve())
    }


def summaries(root: Path) -> list[dict]:
    runs = []
    for home in root.iterdir() if root.is_dir() else ():
        if not re.fullmatch(r"[0-9a-f]{32}", home.name) or not (home / "run.json").is_file() or home.is_symlink():
            continue
        entry = read_object(home / "run.json")
        runs.append({
            "run_id": home.name, "model": entry["model"], "task": entry["task"],
            "paper_title": entry.get("paper_title"), "created_at": entry["created_at"], "status": entry["status"],
            "stages": {name: stage["status"] for name, stage in entry["stages"].items()},
            "artifacts": list(outputs(home, entry)), "publication": entry.get("publication"),
        })
    return sorted(runs, key=lambda run: run["created_at"], reverse=True)


def redact(text: str) -> str:
    for key in ("AGENTCITY_LLM_API_KEY", "AGENTCITY_GITHUB_TOKEN", "AGENTCITY_WEB_TOKEN",
                "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "SERPER_API_KEY"):
        if value := os.getenv(key):
            text = text.replace(value, "[redacted]")
    return re.sub(r"(?i)(bearer\s+)[a-z0-9_.-]{12,}", r"\1[redacted]", text)
