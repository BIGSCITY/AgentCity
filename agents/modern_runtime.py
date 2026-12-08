"""Configuration, provenance, and subprocess boundary for the external LibCity."""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit


AGENTCITY_ROOT = Path(__file__).resolve().parents[1]
LEGACY_RUNTIME_MESSAGE = (
    "AgentCity no longer runs experiments in its embedded LibCity. "
    "Use python -m agents --help for the external LibCity workflow."
)


@dataclass(frozen=True)
class LibCitySettings:
    root: Path
    revision: str
    output_dir: Path
    data_dir: Path | None
    python: str
    timeout: int

    def commit(self) -> str:
        if self.root == AGENTCITY_ROOT or self.root.is_relative_to(AGENTCITY_ROOT / "Bigscity-LibCity"):
            raise ValueError("Select a separate checkout of modern LibCity.")
        if self.output_dir.is_relative_to(self.root):
            raise ValueError("Run artifacts must be stored outside the LibCity checkout.")
        root = Path(git("rev-parse", "--show-toplevel", cwd=self.root).decode("utf-8").strip()).resolve()
        if root != self.root:
            raise ValueError("The LibCity path must be the root of its Git checkout.")
        return git(
            "rev-parse", "--verify", "--end-of-options", f"{self.revision}^{{commit}}",
            cwd=self.root,
        ).decode().strip()


def git(*args: str, cwd: Path, timeout: int = 120) -> bytes:
    # Ignore inherited repository selectors and credential helpers. Paper sources
    # are fetched without GitHub write credentials, hooks, or submodules.
    env = {
        key: value for key, value in os.environ.items()
        if not key.upper().startswith(("GIT_", "GH_", "GITHUB_", "AGENTCITY_GITHUB_", "AGENTCITY_LLM_", "ANTHROPIC_"))
    }
    env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1", GIT_TERMINAL_PROMPT="0")
    result = subprocess.run(
        ["git", *args], cwd=cwd, env=env, capture_output=True, timeout=timeout,
    )
    if result.returncode:
        detail = result.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"Git {args[0]} exited with {result.returncode}: {detail}")
    return result.stdout


def checkout(source: str, revision: str, destination: Path, *, timeout: int) -> str:
    git(
        "clone", "--no-checkout", "--no-hardlinks", "--no-recurse-submodules",
        "--template=", "--", source, str(destination), cwd=destination.parent, timeout=timeout,
    )
    commit = git(
        "rev-parse", "--verify", "--end-of-options", f"{revision}^{{commit}}", cwd=destination,
    ).decode().strip()
    git("checkout", "--detach", commit, cwd=destination, timeout=timeout)
    return commit


def public_repository(value: str) -> str:
    url = urlsplit(value)
    if (url.scheme != "https" or not url.hostname or not url.path.strip("/")
            or url.username or url.password or url.query or url.fragment):
        raise ValueError("The paper needs a public HTTPS Git repository URL without credentials.")
    return value


def read_object(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} must contain a JSON object.")
    return value


def write_object(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n",
    )
    temporary.replace(path)


def _metric_number(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


@dataclass(frozen=True)
class ValidationEnvironment:
    """Run a stage in Docker, or with an explicitly selected local interpreter."""

    image: str | None
    work: Path
    candidate: Path
    settings: LibCitySettings
    run_id: str
    gpu_device: str | None
    local_python: Path | None = None

    def run(
        self, stage: str, *, model: str, task: str, config: Path,
        space: dict | None = None, max_trials: int = 10, device: str | None = None,
        benchmark_epochs: int | None = None,
    ) -> dict:
        if self.settings.data_dir is None:
            raise ValueError("Validation needs a read-only dataset directory.")
        self.work.mkdir(parents=True, exist_ok=True)
        request_path = self.work / f"{stage}-request.json"
        result_path = self.work / f"{stage}.json"
        request = {
            "stage": stage, "model": model, "task": task,
            "config": config.relative_to(self.candidate).as_posix(),
            "space": space, "max_trials": max_trials, "device": device,
            "benchmark_epochs": benchmark_epochs,
        }
        if self.local_python:
            request.update(candidate=str(self.candidate), work=str(self.work), data_dir=str(self.settings.data_dir))
        write_object(request_path, request)
        log_path = self.work / f"{stage}.log"
        if self.local_python:
            self._run_local(request_path, result_path, log_path)
        else:
            self._run_docker(stage, request_path, result_path, log_path)
        return self._read_result(stage, model, task, result_path)

    def _run_local(self, request: Path, result: Path, log_path: Path) -> None:
        home = self.work / "home"
        home.mkdir(exist_ok=True)
        # The candidate is reviewed before this mode is chosen. Do not inherit
        # API keys, GitHub credentials, or the interactive user's profile paths.
        env = {
            key: value for key, value in os.environ.items()
            if key.upper() in {"PATH", "SYSTEMROOT", "WINDIR", "COMSPEC", "LD_LIBRARY_PATH", "CUDA_PATH"}
        }
        env.update({key: str(home) for key in ("HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "TEMP", "TMP")})
        env.update(USERNAME="agentcity", LOGNAME="agentcity", TORCHINDUCTOR_CACHE_DIR=str(home / "torch-cache"))
        exe = str(self.local_python)
        worker = Path(__file__).with_name("experiment_worker.py")
        with log_path.open("w", encoding="utf-8") as log:
            result_process = subprocess.run(
                [exe, "-I", "-B", str(worker), str(request), str(result)],
                cwd=self.candidate, env=env, stdout=log, stderr=subprocess.STDOUT,
                timeout=self.settings.timeout,
            )
        if result_process.returncode:
            raise RuntimeError(f"Local validation exited with {result_process.returncode}; see {log_path}")

    def _run_docker(self, stage: str, request_path: Path, result_path: Path, log_path: Path) -> None:
        if not self.image or not shutil.which("docker"):
            raise RuntimeError("Docker validation needs Docker and a local image.")
        name = f"agentcity-{self.run_id}-{stage}"
        command = [
            "docker", "run", "--rm", "--name", name, "--pull", "never", "--network", "none",
            "--read-only", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "--pids-limit", "128", "--cpus", "4", "--memory", "8g",
            "--tmpfs", "/tmp:rw,nosuid,size=1g",
            "--workdir", "/candidate",
            "--mount", f"type=bind,src={self.candidate},dst=/candidate,readonly",
            "--mount", f"type=bind,src={self.settings.data_dir},dst=/data,readonly",
            "--mount", f"type=bind,src={self.work},dst=/work",
            "--mount", f"type=bind,src={Path(__file__).with_name('experiment_worker.py')},dst=/worker.py,readonly",
            "--env", "HOME=/tmp", "--entrypoint", self.settings.python,
        ]
        if hasattr(os, "getuid"):
            command.extend(["--user", f"{os.getuid()}:{os.getgid()}"])
        if self.gpu_device is not None:
            command.extend(["--gpus", f"device={self.gpu_device}"])
        command.extend([
            self.image, "-I", "-B", "/worker.py",
            f"/work/{request_path.name}", f"/work/{result_path.name}",
        ])
        try:
            with log_path.open("w", encoding="utf-8") as log:
                subprocess.run(
                    command, check=True, timeout=self.settings.timeout, stdout=log,
                    stderr=subprocess.STDOUT,
                )
        except (KeyboardInterrupt, subprocess.TimeoutExpired):
            try:
                subprocess.run(
                    ["docker", "rm", "-f", name], stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL, timeout=15, check=False,
                )
            except (OSError, subprocess.TimeoutExpired):
                # Preserve the original failure in run.json. The container name
                # is deterministic so an operator can clean it up if needed.
                pass
            raise
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"{stage} exited with {exc.returncode}; see {log_path}") from exc

    def _read_result(self, stage: str, model: str, task: str, result_path: Path) -> dict:
        if not result_path.is_file() or not result_path.resolve().is_relative_to(self.work):
            raise ValueError(f"{stage} did not write its structured result.")
        result = read_object(result_path)
        if result.get("stage") != stage or result.get("model") != model or result.get("task") != task:
            raise ValueError(f"{stage} returned a result for a different candidate.")
        if stage == "registration":
            if not isinstance(result.get("factory"), str) or not result["factory"]:
                raise ValueError("The LibCity factory was not resolved.")
            return result
        return self._experiment_result(stage, result)

    def _experiment_result(self, stage: str, result: dict) -> dict:
        metrics = result.get("metrics")
        if not isinstance(metrics, dict) or not metrics or not all(map(_metric_number, metrics.values())):
            raise ValueError(f"{stage} did not produce finite metrics.")
        artifacts = result.get("artifacts")
        required = {"resolved_config", "runtime_info"}
        if stage == "smoke":
            required.add("best")
            if "validation_score" not in metrics:
                raise ValueError("The smoke run did not produce a validation score.")
        else:
            required.add("metrics_json")
            if not (metrics.keys() - {"validation_score", "best_validation"}):
                raise ValueError("The benchmark did not produce test metrics.")
        if not isinstance(artifacts, dict) or not required.issubset(artifacts):
            raise ValueError(f"{stage} is missing required LibCity artifacts.")
        for key, raw_path in artifacts.items():
            if not isinstance(raw_path, str):
                raise ValueError(f"Unexpected artifact path: {key}")
            if self.local_python:
                artifact = Path(raw_path).resolve()
            elif raw_path.startswith("/work/"):
                artifact = (self.work / raw_path.removeprefix("/work/")).resolve()
            else:
                raise ValueError(f"Unexpected artifact path: {key}")
            if not artifact.is_relative_to(self.work) or not artifact.is_file() or not artifact.stat().st_size:
                raise ValueError(f"Missing, empty, or out-of-scope artifact: {key}")
            artifacts[key] = str(artifact)
        return result
