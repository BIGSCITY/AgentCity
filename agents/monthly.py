"""Monthly discovery, followed by serial candidate preparation and evaluation."""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import requests

from agents.literature.discovery import discover, download_pdf, pdf_excerpt, repository_links
from agents.model_service import ModelService
from agents.modern_runtime import read_object, write_object


def _identify(service: ModelService, paper: dict, text: str, links: list[str]) -> dict:
    result = service.request_json(
        "Identify the model implemented by this paper, not an experimental baseline. "
        "Return a JSON object with model_name, task, and repo_url. "
        "Use an available LibCity task: traffic_state_pred, traj_loc_pred, eta, road_representation, or map_matching. "
        "Choose only an official implementation URL explicitly present in the supplied links; use null if uncertain.",
        json.dumps({
            "title": paper["title"], "abstract": paper.get("abstract"),
            "disclosed_repositories": links, "paper_excerpt": text,
        }, ensure_ascii=False),
        max_tokens=3000,
    )
    if result.get("repo_url") not in links or not result.get("model_name") or not result.get("task"):
        return {}
    return {field: result[field] for field in ("repo_url", "model_name", "task")}


def run_monthly(args, execute, run_lock) -> dict:
    base = args.output_dir.resolve() / "literature"
    service = ModelService.configured(args.llm_model, args.timeout)
    config = read_object(args.sources)
    results = []
    ready = []
    with run_lock(base):
        ledger = base / "catalog.json"
        state, errors = discover(config, ledger)
        for identifier, paper in state["papers"].items():
            if paper.get("status") == "evaluated":
                record = args.output_dir.resolve() / paper["run_id"] / "run.json"
                if record.is_file() and not isinstance(read_object(record).get("publication"), dict):
                    ready.append(str(record))
                continue
            if len(results) >= args.limit or (paper.get("status") == "patch_ready" and not args.validate):
                continue
            try:
                pdf = None
                if paper.get("pdf_url"):
                    pdf = download_pdf(
                        paper["pdf_url"], base / (uuid.uuid5(uuid.NAMESPACE_URL, identifier).hex + ".pdf"),
                    )
                if not all(paper.get(field) for field in ("repo_url", "model_name", "task")):
                    text = pdf_excerpt(pdf) if pdf else ""
                    links = list(dict.fromkeys(paper.get("repository_links", []) + repository_links(text)))
                    if not links:
                        continue
                    paper.update(_identify(service, paper, text, links))
                if not paper.get("repo_url"):
                    continue
                if config.get("dataset") and not paper.get("dataset"):
                    paper["dataset"] = config["dataset"]
                candidate = base / (uuid.uuid5(uuid.NAMESPACE_URL, identifier).hex + ".json")
                write_object(candidate, paper)
                local_args = vars(args).copy()
                local_args.update(paper=candidate, paper_pdf=pdf, model=None, task=None)
                run = execute(type(args)(**local_args))
                report = read_object(run)
                paper.update(status=report["status"], run_id=report["run_id"])
                paper.pop("error", None)
                results.append({"paper_id": identifier, "run": str(run), "status": report["status"]})
                if report["status"] == "evaluated":
                    ready.append(str(run))
            except (OSError, ValueError, RuntimeError, KeyError, requests.RequestException) as exc:
                paper.update(status="failed", error=str(exc))
                results.append({"paper_id": identifier, "status": "failed"})
            finally:
                write_object(ledger, state)
    return {"runs": results, "ready": ready, "sources_failed": errors}
