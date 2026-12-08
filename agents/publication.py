"""Prepare and publish a validated candidate without executing its code."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
from pathlib import Path
from urllib.parse import quote

import requests

from agents.modern_runtime import git, read_object, write_object


def release_plan(record: Path, repository: str, base: str) -> dict:
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repository) or not base:
        raise ValueError("Specify the receiving OWNER/REPOSITORY and its target branch.")
    run = read_object(record)
    stages = run["stages"]
    if (run["status"] != "evaluated"
            or any(stages[name]["status"] != "passed" for name in ("patch", "registration", "benchmark"))
            or stages["smoke"]["status"] not in {"passed", "not_applicable"}):
        raise ValueError("The candidate needs a completed formal evaluation.")
    validation = run["validation"]
    license_id, data_version = run.get("source_license"), validation.get("data_version")
    if not license_id or not data_version:
        raise ValueError("Record the source license and data version before publication.")
    home = record.resolve().parent
    candidate = home / "libcity"
    saved = (home / "candidate.patch").read_bytes()
    diff = git("diff", "--binary", "--no-ext-diff", "--no-textconv", "HEAD", "--", cwd=candidate)
    if saved != diff or hashlib.sha256(diff).hexdigest() != stages["patch"]["sha256"]:
        raise ValueError("The candidate files no longer match the patch used for evaluation.")
    benchmark = stages["benchmark"]["result"]
    info = read_object(Path(benchmark["artifacts"]["runtime_info"]))
    config = read_object(Path(benchmark["artifacts"]["resolved_config"]))
    data = config["data"]
    for key in ("data_dir", "cache_dir"):
        data.pop(key, None)
    config["runtime"].pop("output_dir", None)
    model = run["model"]
    identity = hashlib.sha256(f"{run['paper_id']}:{model}:{run['task']}".encode()).hexdigest()[:10]
    branch = f"agentcity/{model.lower()}-{identity}"
    original = run.get("paper_url") or run["paper_id"]
    source = run["source_url"].removesuffix(".git")
    source_revision = stages["checkout"]["source_commit"]
    metrics = json.dumps(benchmark["metrics"], indent=2, ensure_ascii=False)
    split = info.get("split", {})
    split_summary = {key: split[key] for key in ("train", "valid", "val", "test", "train_end", "val_end", "semantics")
                     if key in split and not isinstance(split[key], dict)}
    if not split_summary:
        split_summary = data.get("split", {})
    body = (
        f"## Candidate\n\n- Paper: {run.get('paper_title') or original} ({original})\n"
        f"- Implementation: {source}/tree/{source_revision} ({license_id})\n"
        f"- LibCity base commit: {run['libcity_commit']}\n"
        f"- Dataset: {data.get('dataset', 'unspecified')} — {data_version}\n"
        f"- Split: {json.dumps(split_summary, ensure_ascii=False)}\n"
        f"- Seed: {config['runtime']['seed']}\n"
        f"- Run ID: {run['run_id']}\n\n"
        "## LibCity evaluation\n\n"
        "These metrics use the recorded LibCity data and configuration; they are not necessarily "
        "directly comparable to the original paper.\n\n"
        f"~~~json\n{metrics}\n~~~\n\n"
        "<details><summary>Effective configuration</summary>\n\n"
        f"~~~json\n{json.dumps(config, ensure_ascii=False, indent=2)}\n~~~\n\n</details>\n"
    )
    return {
        "repository": repository, "base": base, "base_commit": run["libcity_commit"], "head": branch,
        "title": f"Add {model} for {run['task']}",
        "body": body, "draft": True,
    }


class GitHub:
    def __init__(self, token: str, repository: str):
        self.token = token
        self.repository = repository

    def request(self, method: str, path: str, *, payload=None, params=None, missing=False):
        try:
            response = requests.request(
                method, f"https://api.github.com/repos/{self.repository}/{path}",
                headers={
                    "Authorization": f"Bearer {self.token}",
                    "Accept": "application/vnd.github+json",
                    "X-GitHub-Api-Version": "2022-11-28",
                },
                json=payload, params=params, timeout=(20, 60), allow_redirects=False,
            )
        except requests.RequestException as exc:
            raise RuntimeError(f"GitHub request failed ({type(exc).__name__}).") from None
        if missing and response.status_code == 404:
            return None
        if not response.ok:
            raise RuntimeError(f"GitHub rejected {method} {path}: HTTP {response.status_code}.")
        return response.json()


def publish(record: Path, repository: str, base: str, *, preview: bool = False) -> dict:
    plan = release_plan(record, repository, base)
    if preview:
        write_object(record.parent / "publication-preview.json", plan)
        return plan
    token = os.getenv("AGENTCITY_GITHUB_TOKEN", "").strip()
    if not token:
        raise ValueError("Set AGENTCITY_GITHUB_TOKEN only in the independent publishing process.")
    api = GitHub(token, repository)
    base_ref = api.request("GET", f"git/ref/heads/{quote(base, safe='/')}")
    if base_ref["object"]["sha"] != plan["base_commit"]:
        raise ValueError("The target branch moved or does not match the evaluated LibCity revision.")
    branch = plan["head"]
    owner = repository.split("/", 1)[0]
    prs = api.request("GET", "pulls", params={"state": "all", "head": f"{owner}:{branch}", "base": base})
    existing = prs[0] if prs else None
    if existing and existing["state"] != "open":
        return _record_pr(record, existing)

    candidate = record.resolve().parent / "libcity"
    filenames = git(
        "diff", "--name-only", "--no-renames", "-z", "HEAD", "--", cwd=candidate,
    ).decode("utf-8").split("\0")
    tree_items = []
    for name in filter(None, filenames):
        path = candidate / name
        sha = None
        if path.exists():
            if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(candidate):
                raise ValueError(f"Only regular candidate files can be submitted: {name}")
            sha = api.request("POST", "git/blobs", payload={
                "content": base64.b64encode(path.read_bytes()).decode(), "encoding": "base64",
            })["sha"]
        tree_items.append({"path": name, "mode": "100644", "type": "blob", "sha": sha})
    base_tree = api.request("GET", f"git/commits/{plan['base_commit']}")["tree"]["sha"]
    tree = api.request("POST", "git/trees", payload={"base_tree": base_tree, "tree": tree_items})["sha"]
    remote = api.request("GET", f"git/ref/heads/{quote(branch, safe='/')}", missing=True)
    parent = remote["object"]["sha"] if remote else plan["base_commit"]
    if remote and not existing:
        old = api.request("GET", f"git/commits/{parent}")
        if not old["message"].startswith("AgentCity: "):
            raise ValueError("The next candidate branch name is already occupied.")
    current_tree = api.request("GET", f"git/commits/{parent}")["tree"]["sha"] if remote else None
    if tree != current_tree:
        sha = api.request("POST", "git/commits", payload={
            "message": f"AgentCity: {plan['title']}", "tree": tree, "parents": [parent],
        })["sha"]
        if remote:
            api.request("PATCH", f"git/refs/heads/{quote(branch, safe='/')}", payload={"sha": sha, "force": False})
        else:
            api.request("POST", "git/refs", payload={"ref": f"refs/heads/{branch}", "sha": sha})

    if existing:
        pr = api.request("PATCH", f"pulls/{existing['number']}", payload={"title": plan["title"], "body": plan["body"]})
    else:
        pr = api.request("POST", "pulls", payload={
            key: plan[key] for key in ("base", "head", "title", "body", "draft")
        })
    return _record_pr(record, pr)


def _record_pr(record: Path, pr: dict) -> dict:
    publication = {key: pr[key] for key in ("number", "html_url", "state", "draft")}
    run = read_object(record)
    run["publication"] = publication
    write_object(record, run)
    return publication
