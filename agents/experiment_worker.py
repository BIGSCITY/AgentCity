"""Run one external LibCity phase and return structured results, not stdout."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def run(request: dict) -> dict:
    candidate = Path(request.get("candidate", "/candidate")).resolve()
    work = Path(request.get("work", "/work"))
    config = (candidate / request["config"]).resolve()
    if not config.is_relative_to(candidate):
        raise ValueError("Config escapes the candidate checkout.")
    sys.path.insert(0, str(candidate))

    from libcity.config.runtime import load_config
    from libcity.model.runtime_registry import model_spec, resolve

    stage, model, task = (request[key] for key in ("stage", "model", "task"))
    result = {"stage": stage, "model": model, "task": task}
    overrides = {
        "data": {"data_dir": request.get("data_dir", "/data"), "cache_dir": str(work / "cache")},
        "runtime": {"output_dir": str(work / "experiments"), "exp_id": stage, "tensorboard": False},
        "evaluation": {"save_predictions": False},
    }
    if request.get("device"):
        overrides["runtime"]["device"] = request["device"]
    if request.get("benchmark_epochs"):
        overrides["training"] = {"epochs": request["benchmark_epochs"]}
    if stage == "smoke":
        overrides["training"] = {"epochs": 1}
    resolved = load_config(config, overrides)
    if resolved["model"]["name"] != model or resolved["runtime"]["task"] != task:
        raise ValueError("The candidate config does not select the expected model and task.")
    spec = model_spec(model)
    if stage == "registration":
        if not callable(resolve(spec.factory)):
            raise TypeError("The LibCity factory is not callable.")
        result["factory"] = spec.factory
        result["supports_short_training"] = spec.kind == "neural" and spec.supports_validation
        return result

    from libcity.pipeline.experiment import run_experiment

    if stage == "smoke":
        if not spec.supports_validation or spec.kind != "neural":
            raise ValueError("This smoke path requires a trainable model with validation support.")
        experiment = run_experiment("train", config=resolved, evaluate_test=False)
    elif stage == "benchmark" and request["space"] is not None:
        from libcity.pipeline.runtime_tuning import run_search

        experiment = run_search(config=resolved, space=request["space"], max_trials=request["max_trials"])
    elif stage == "benchmark":
        mode = "evaluate" if spec.kind == "direct" else "train"
        experiment = run_experiment(mode, config=resolved)
    else:
        raise ValueError(f"Unsupported experiment stage: {stage}")
    result.update(
        metrics=experiment.metrics,
        artifacts={key: str(path) for key, path in experiment.artifacts.items()},
    )
    return result


def main() -> None:
    request, output = map(Path, sys.argv[1:])
    payload = run(json.loads(request.read_text(encoding="utf-8")))
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(output)


if __name__ == "__main__":
    main()
