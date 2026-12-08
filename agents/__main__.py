"""Serial, non-publishing Paper → LibCity candidate workflow."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import subprocess
import sys
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

from agents.migration.modern import adapt_candidate, write_patch
from agents.migration.utils import build_paper_signature
from agents.modern_runtime import (
    AGENTCITY_ROOT, LibCitySettings, ValidationEnvironment, checkout, public_repository,
    read_object, write_object,
)


STAGES = ("checkout", "patch", "registration", "smoke", "benchmark")


@contextmanager
def run_lock(output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / ".candidate.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Another candidate is running in {output_dir}.") from exc
        # File closure releases the OS lock, including after a crash.
        yield


def select_paper(path: Path, selected_model: str | None) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if isinstance(payload, dict):
        return payload
    if not isinstance(payload, list) or not all(isinstance(item, dict) for item in payload):
        raise ValueError("The paper file must contain a JSON record or an array of records.")
    choices = payload
    if selected_model:
        choices = [item for item in payload if str(item.get("model_name", "")).casefold() == selected_model.casefold()]
    if len(choices) != 1:
        raise ValueError("Select exactly one catalog record with --model, or supply a single paper object.")
    return choices[0]


class RunRecord:
    def __init__(self, root: Path, fields: dict):
        self.path = root / "run.json"
        self.data = {
            "schema_version": 1,
            "run_id": root.name,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "status": "in_progress",
            "publication": "not_enabled",
            "stages": {name: {"status": "pending"} for name in STAGES},
            **fields,
        }
        self.save()

    def save(self) -> None:
        write_object(self.path, self.data)

    @contextmanager
    def stage(self, name: str):
        entry = self.data["stages"][name]
        entry["status"] = "running"
        self.save()
        try:
            yield entry
        except BaseException as exc:
            entry.update(status="failed", error_type=type(exc).__name__, error=str(exc))
            self.data["status"] = "failed"
            raise
        else:
            entry["status"] = "passed"
        finally:
            self.save()


def arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper", type=Path, required=True, help="One paper JSON record or a catalog JSON file")
    parser.add_argument("--model", help="Select a model when --paper contains a catalog")
    parser.add_argument("--task", help="Modern LibCity task name; defaults to the record or traffic_state_pred")
    parser.add_argument("--paper-pdf", type=Path, help="Optional local PDF that the migration agent may read")
    parser.add_argument("--source-ref", help="Paper source tag or commit; the resolved commit is always recorded")
    parser.add_argument("--libcity-root", type=Path, default=os.getenv("AGENTCITY_LIBCITY_ROOT"))
    parser.add_argument("--libcity-ref", default=os.getenv("AGENTCITY_LIBCITY_REF", "HEAD"))
    parser.add_argument("--libcity-python", default=os.getenv("AGENTCITY_LIBCITY_PYTHON", "python"),
                        help="Python executable in the validation image")
    parser.add_argument("--output-dir", type=Path,
                        default=os.getenv("AGENTCITY_OUTPUT_DIR", str(AGENTCITY_ROOT / "data" / "candidates")))
    parser.add_argument("--data-dir", type=Path, default=os.getenv("AGENTCITY_DATA_DIR"))
    parser.add_argument("--runner-image", default=os.getenv("AGENTCITY_RUNNER_IMAGE"),
                        help="Trusted Linux Docker image with the modern LibCity dependencies")
    parser.add_argument("--validate", action="store_true",
                        help="Opt into registration, one-epoch validation-only smoke, and benchmark in Docker")
    parser.add_argument("--gpu-device", help="Optional Docker GPU device index or UUID, with --validate")
    parser.add_argument("--space", type=Path, help="Optional run_search() JSON space, with --validate")
    parser.add_argument("--max-trials", type=int, default=10)
    parser.add_argument("--timeout", type=int, default=3600, help="Per-stage timeout in seconds")
    args = parser.parse_args(argv)
    if args.libcity_root is None:
        parser.error("Set --libcity-root or AGENTCITY_LIBCITY_ROOT to an external LibCity Git checkout.")
    if args.space is not None and not args.validate:
        parser.error("--space requires --validate.")
    if args.gpu_device is not None and (
        not args.validate or not re.fullmatch(r"[0-9]+|GPU-[0-9a-fA-F-]+", args.gpu_device)
    ):
        parser.error("--gpu-device requires --validate and one GPU index or UUID.")
    if args.validate and (not args.runner_image or args.data_dir is None):
        parser.error("--validate needs --runner-image and --data-dir (or their environment settings).")
    if args.runner_image and args.runner_image.startswith("-"):
        parser.error("Invalid validation image.")
    if not args.libcity_python or args.libcity_python.startswith("-"):
        parser.error("Invalid validation Python executable.")
    if args.timeout < 1 or args.max_trials < 1:
        parser.error("--timeout and --max-trials must be positive.")
    return args


def execute(args: argparse.Namespace) -> Path:
    paper = select_paper(args.paper, args.model)
    model = str(paper.get("model_name") or args.model or "")
    task = str(args.task or paper.get("task") or paper.get("task_type") or "traffic_state_pred")
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", model):
        raise ValueError("The paper needs a valid model_name.")
    if not re.fullmatch(r"[a-z][a-z0-9_]*", task):
        raise ValueError("Supply a modern LibCity task slug with --task.")
    repository = public_repository(str(paper.get("repo_url") or paper.get("github") or paper.get("repository_url") or ""))
    pdf = args.paper_pdf.resolve(strict=True) if args.paper_pdf else None
    if pdf and (not pdf.is_file() or pdf.suffix.lower() != ".pdf"):
        raise ValueError("--paper-pdf must point to a local PDF file.")
    settings = LibCitySettings(
        root=args.libcity_root.resolve(strict=True),
        revision=args.libcity_ref,
        output_dir=args.output_dir.resolve(),
        data_dir=args.data_dir.resolve(strict=True) if args.validate else None,
        python=args.libcity_python,
        timeout=args.timeout,
    )
    if settings.data_dir is not None and not settings.data_dir.is_dir():
        raise ValueError("--data-dir must be a directory.")
    if settings.data_dir is not None and (
        settings.output_dir.is_relative_to(settings.data_dir) or settings.data_dir == settings.root
    ):
        raise ValueError("Keep the validation dataset directory separate from code and run outputs.")
    commit = settings.commit()
    space = read_object(args.space) if args.space else None

    with run_lock(settings.output_dir):
        home = settings.output_dir / uuid.uuid4().hex
        home.mkdir()
        reported = paper.get("metrics")
        report = RunRecord(home, {
            "paper_id": paper.get("doi") or paper.get("arxiv_id") or build_paper_signature(paper),
            "paper_title": paper.get("title"),
            "reported_metrics": reported if isinstance(reported, dict) else {},
            "reported_metrics_notes": reported if isinstance(reported, str) else None,
            "paper_datasets": paper.get("datasets"),
            "model": model, "task": task, "libcity_commit": commit,
            "libcity_root": str(settings.root),
            "source_url": repository,
            "validation": {
                "data_dir": str(settings.data_dir), "image": args.runner_image, "python": settings.python,
                "gpu_device": args.gpu_device, "search_space": space, "max_trials": args.max_trials,
            } if args.validate else None,
        })
        print(f"Run record: {report.path}", flush=True)
        candidate, source = home / "libcity", home / "paper"

        with report.stage("checkout") as entry:
            checkout(str(settings.root), commit, candidate, timeout=settings.timeout)
            if not (candidate / "libcity/pipeline/experiment.py").is_file():
                raise ValueError("The selected LibCity commit does not have the modern experiment interface.")
            source_ref = str(args.source_ref or paper.get("repo_commit") or paper.get("commit") or "HEAD")
            entry["source_commit"] = checkout(repository, source_ref, source, timeout=settings.timeout)

        config = candidate / "examples" / "configs" / f"{model.lower()}.json"
        with report.stage("patch") as entry:
            asyncio.run(asyncio.wait_for(
                adapt_candidate(candidate, source, paper, model=model, task=task, config=config, pdf=pdf),
                timeout=settings.timeout,
            ))
            patch = home / "candidate.patch"
            files = write_patch(candidate, config, patch, model=model, task=task)
            entry.update(path=str(patch), files=files, config=str(config))

        if args.validate:
            validation = ValidationEnvironment(
                image=args.runner_image, work=home / "validation", candidate=candidate,
                settings=settings, run_id=home.name, gpu_device=args.gpu_device,
            )
            for stage in ("registration", "smoke", "benchmark"):
                with report.stage(stage) as entry:
                    entry["result"] = validation.run(
                        stage, model=model, task=task, config=config, space=space, max_trials=args.max_trials,
                    )
        report.data["status"] = "evaluated" if args.validate else "patch_ready"
        report.save()
    return report.path


def main(argv: list[str] | None = None) -> int:
    load_dotenv(AGENTCITY_ROOT / ".env")
    try:
        execute(arguments(argv))
    except KeyboardInterrupt:
        return 130
    except (ValueError, OSError, RuntimeError, TypeError, subprocess.SubprocessError) as exc:
        print(f"AgentCity: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
