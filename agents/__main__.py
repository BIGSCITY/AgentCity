"""Prepare and evaluate LibCity candidates from the literature."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import subprocess
import sys
import uuid
from contextlib import contextmanager
from datetime import date, datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

from agents.migration.modern import adapt_candidate, write_patch
from agents.migration.proposal import adapt_with_model
from agents.migration.utils import build_paper_signature
from agents.model_service import ModelService
from agents.modern_runtime import (
    AGENTCITY_ROOT, LibCitySettings, ValidationEnvironment, checkout, git, public_repository,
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

    @classmethod
    def open(cls, path: Path):
        record = cls.__new__(cls)
        record.path = path.resolve(strict=True)
        record.data = read_object(record.path)
        return record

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
            entry.pop("error", None)
            entry.pop("error_type", None)
            entry["status"] = "passed"
        finally:
            self.save()


def add_candidate_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--paper", type=Path, help="One paper JSON record or a catalog JSON file")
    parser.add_argument("--model", help="Select a model when --paper contains a catalog")
    parser.add_argument("--task", help="Modern LibCity task name; defaults to the record or traffic_state_pred")
    parser.add_argument("--paper-pdf", type=Path, help="Optional local PDF that the migration agent may read")
    parser.add_argument("--source-ref", help="Paper source tag or commit; the resolved commit is always recorded")
    parser.add_argument("--source-root", type=Path, help="Use an existing checkout of the paper repository")
    parser.add_argument("--llm-model", default=os.getenv("AGENTCITY_LLM_MODEL"),
                        help="OpenAI-compatible model name (for example glm-5.4); defaults to the Claude workflow when not set")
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
                        help="Opt into model registration, a short training run, and formal evaluation")
    parser.add_argument("--validate-run", type=Path, help="Evaluate the exact patch in an existing run.json")
    parser.add_argument("--local-python", type=Path,
                        help="Validate reviewed code locally with this interpreter instead of Docker")
    parser.add_argument("--gpu-device", help="Optional Docker GPU device index or UUID, with --validate")
    parser.add_argument("--device", help="LibCity device override, such as cpu or cuda")
    parser.add_argument("--benchmark-epochs", type=int, help="Override training epochs for the formal evaluation")
    parser.add_argument("--data-version", help="Dataset revision or checksum for the experiment record")
    parser.add_argument("--space", type=Path, help="Optional run_search() JSON space, with --validate")
    parser.add_argument("--max-trials", type=int, default=10)
    parser.add_argument("--timeout", type=int, default=3600, help="Per-stage timeout in seconds")


def arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_candidate_arguments(parser)
    args = parser.parse_args(argv)
    check_candidate_arguments(parser, args)
    return args


def check_candidate_arguments(parser, args, *, needs_paper=True) -> None:
    if args.validate_run and args.paper:
        parser.error("Choose --paper or --validate-run.")
    if not args.validate_run and needs_paper and args.paper is None:
        parser.error("Supply --paper or --validate-run.")
    if not args.validate_run and args.libcity_root is None:
        parser.error("Set --libcity-root or AGENTCITY_LIBCITY_ROOT to an external LibCity Git checkout.")
    args.validate = args.validate or args.validate_run is not None
    if args.space is not None and not args.validate:
        parser.error("--space requires --validate.")
    if args.gpu_device is not None and (
        not args.validate or args.local_python or not re.fullmatch(r"[0-9]+|GPU-[0-9a-fA-F-]+", args.gpu_device)
    ):
        parser.error("--gpu-device requires --validate and one GPU index or UUID.")
    if args.validate and (not (args.runner_image or args.local_python) or args.data_dir is None):
        parser.error("Validation needs --data-dir and either --runner-image or --local-python.")
    if args.runner_image and args.runner_image.startswith("-"):
        parser.error("Invalid validation image.")
    if not args.libcity_python or args.libcity_python.startswith("-"):
        parser.error("Invalid validation Python executable.")
    if args.timeout < 1 or args.max_trials < 1:
        parser.error("--timeout and --max-trials must be positive.")
    if args.benchmark_epochs is not None and args.benchmark_epochs < 1:
        parser.error("--benchmark-epochs must be positive.")


def execute(args: argparse.Namespace) -> Path:
    if args.validate_run:
        return evaluate_existing(args)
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
    settings = configured_paths(args)
    commit = settings.commit()
    with run_lock(settings.output_dir):
        return prepare_candidate(args, settings, commit, paper, model, task, repository, pdf)


def configured_paths(args, *, record: RunRecord | None = None) -> LibCitySettings:
    settings = LibCitySettings(
        root=(Path(record.data["libcity_root"]) if record else args.libcity_root).resolve(strict=True),
        revision=record.data["libcity_commit"] if record else args.libcity_ref,
        output_dir=record.path.parent.parent if record else args.output_dir.resolve(),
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
    return settings


def prepare_candidate(args, settings, commit, paper, model, task, repository, pdf) -> Path:
    home = settings.output_dir / uuid.uuid4().hex
    home.mkdir()
    reported = paper.get("metrics")
    report = RunRecord(home, {
        "paper_id": paper.get("doi") or paper.get("arxiv_id") or build_paper_signature(paper),
        "paper_title": paper.get("title"),
        "paper_url": paper.get("paper_url") or paper.get("abs_url"),
        "source_license": paper.get("source_license"),
        "reported_metrics": reported if isinstance(reported, dict) else {},
        "reported_metrics_notes": reported if isinstance(reported, str) else None,
        "paper_datasets": paper.get("datasets"),
        "model": model, "task": task, "libcity_commit": commit,
        "libcity_root": str(settings.root),
        "source_url": repository,
        "llm_model": args.llm_model,
    })
    print(f"Run record: {report.path}", flush=True)
    candidate, source = home / "libcity", home / "paper"

    with report.stage("checkout") as entry:
        checkout(str(settings.root), commit, candidate, timeout=settings.timeout)
        if not (candidate / "libcity/pipeline/experiment.py").is_file():
            raise ValueError("The selected LibCity commit does not have the modern experiment interface.")
        source_ref = str(args.source_ref or paper.get("repo_commit") or paper.get("commit") or "HEAD")
        source_checkout = str(args.source_root.resolve(strict=True)) if args.source_root else repository
        entry["source_commit"] = checkout(source_checkout, source_ref, source, timeout=settings.timeout)
        if not report.data["source_license"]:
            from agents.literature.discovery import source_license
            report.data["source_license"] = source_license(source)

    config = candidate / "examples" / "configs" / f"{model.lower()}.json"
    with report.stage("patch") as entry:
        if args.llm_model:
            from agents.literature.discovery import pdf_excerpt
            service = ModelService.configured(args.llm_model, settings.timeout)
            adapt_with_model(
                service, candidate, source, paper, model=model, task=task, config=config,
                pdf_text=pdf_excerpt(pdf) if pdf else "",
            )
        else:
            asyncio.run(asyncio.wait_for(
                adapt_candidate(candidate, source, paper, model=model, task=task, config=config, pdf=pdf),
                timeout=settings.timeout,
            ))
        patch = home / "candidate.patch"
        files = write_patch(candidate, config, patch, model=model, task=task)
        entry.update(path=str(patch), files=files, config=str(config), sha256=hashlib.sha256(patch.read_bytes()).hexdigest())

    if args.validate:
        evaluate(args, settings, report)
    else:
        report.data["status"] = "patch_ready"
        report.save()
    return report.path


def evaluate_existing(args) -> Path:
    report = RunRecord.open(args.validate_run)
    settings = configured_paths(args, record=report)
    with run_lock(settings.output_dir):
        evaluate(args, settings, report)
    return report.path


def evaluate(args, settings: LibCitySettings, report: RunRecord) -> None:
    home = report.path.parent
    candidate = home / "libcity"
    patch = report.data["stages"]["patch"]
    current = git("diff", "--binary", "--no-ext-diff", "--no-textconv", "HEAD", "--", cwd=candidate)
    if (patch["status"] != "passed" or hashlib.sha256(current).hexdigest() != patch.get("sha256")
            or git("rev-parse", "HEAD", cwd=candidate).decode().strip() != report.data["libcity_commit"]):
        raise ValueError("The candidate checkout no longer matches its recorded patch and base revision.")
    space = read_object(args.space) if args.space else None
    python = args.local_python.resolve(strict=True) if args.local_python else None
    work = home / "validation" / uuid.uuid4().hex[:12]
    report.data["validation"] = {
        "data_dir": str(settings.data_dir), "data_version": args.data_version, "image": args.runner_image,
        "python": str(python) if python else settings.python, "gpu_device": args.gpu_device,
        "search_space": space, "max_trials": args.max_trials, "directory": str(work),
    }
    report.data["status"] = "in_progress"
    for stage in ("registration", "smoke", "benchmark"):
        report.data["stages"][stage] = {"status": "pending"}
    validation = ValidationEnvironment(
        image=args.runner_image, work=work, candidate=candidate, settings=settings,
        run_id=f"{home.name}-{work.name}", gpu_device=args.gpu_device, local_python=python,
    )
    for stage in ("registration", "smoke", "benchmark"):
        if stage == "smoke" and not report.data["stages"]["registration"]["result"]["supports_short_training"]:
            report.data["stages"]["smoke"]["status"] = "not_applicable"
            report.save()
            continue
        with report.stage(stage) as entry:
            entry["result"] = validation.run(
                stage, model=report.data["model"], task=report.data["task"], config=Path(patch["config"]),
                space=space, max_trials=args.max_trials, device=args.device, benchmark_epochs=args.benchmark_epochs,
            )
    report.data["status"] = "evaluated"
    report.save()


def maintenance_command(argv: list[str]) -> int:
    command, *options = argv
    parser = argparse.ArgumentParser(prog=f"python -m agents {command}")
    if command == "publish":
        from agents.publication import publish

        selection = parser.add_mutually_exclusive_group(required=True)
        selection.add_argument("--run", type=Path)
        selection.add_argument("--summary", type=Path, help="Use the evaluated runs in a monthly summary")
        parser.add_argument("--repository", required=True, help="GitHub OWNER/REPOSITORY")
        parser.add_argument("--base", required=True, help="Receiving LibCity branch")
        parser.add_argument("--preview", action="store_true", help="Save the proposed Draft PR locally")
        args = parser.parse_args(options)
        if args.run:
            result = publish(args.run, args.repository, args.base, preview=args.preview)
        else:
            result = {"items": [
                publish(Path(run), args.repository, args.base, preview=args.preview)
                for run in read_object(args.summary)["ready"]
            ]}
    elif command == "discover":
        from agents.literature.discovery import discover

        parser.add_argument("--sources", type=Path, required=True)
        parser.add_argument("--state", type=Path, required=True)
        parser.add_argument("--through", type=date.fromisoformat, help="End date when backfilling a historical interval")
        args = parser.parse_args(options)
        with run_lock(args.state.parent):
            state, errors = discover(read_object(args.sources), args.state, through=args.through)
        result = {"papers": len(state["papers"]), "sources_failed": errors}
    else:
        from agents.monthly import run_monthly

        add_candidate_arguments(parser)
        parser.add_argument("--sources", type=Path, required=True)
        parser.add_argument("--limit", type=int, default=1, help="Maximum candidates per scheduled run")
        parser.add_argument("--summary", type=Path, help="Write a summary for the independent publisher")
        args = parser.parse_args(options)
        check_candidate_arguments(parser, args, needs_paper=False)
        if not args.llm_model or args.limit < 1 or args.local_python or args.validate_run:
            parser.error("Monthly research needs an LLM, a positive limit, and Docker when validation is enabled.")
        result = run_monthly(args, execute, run_lock)
        if args.summary:
            args.summary.parent.mkdir(parents=True, exist_ok=True)
            write_object(args.summary, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return int(bool(result.get("sources_failed")))


def main(argv: list[str] | None = None) -> int:
    load_dotenv(AGENTCITY_ROOT / ".env")
    argv = sys.argv[1:] if argv is None else argv
    try:
        if argv and argv[0] in {"discover", "monthly", "publish"}:
            return maintenance_command(argv)
        execute(arguments(argv))
    except KeyboardInterrupt:
        return 130
    except (ValueError, OSError, RuntimeError, TypeError, KeyError, subprocess.SubprocessError) as exc:
        print(f"AgentCity: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
