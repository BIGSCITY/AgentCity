# AgentCity

AgentCity discovers research papers and prepares candidate models for a separate, modern LibCity checkout. The first modernization workflow takes **one existing paper record**, creates a candidate patch, and records validation stages. It does not publish pull requests or schedule runs.

## Install

Use Python 3.11+ and Git in the AgentCity checkout:

~~~powershell
python -m pip install -r requirements.txt
~~~

Provide Claude credentials through the process environment or a local, untracked .env. Use ANTHROPIC_API_KEY and, when required, ANTHROPIC_BASE_URL. The optional web literature search adapter uses SERPER_API_KEY; without it the search agent can use WebSearch. Keep credentials out of the paper catalog, repository and run artifacts.

## Generate one candidate patch

Supply a paper JSON object with model_name and repo_url, or a catalog array plus --model. The deployed legacy repo_url, github, and repository_url field names are accepted. For example:

~~~powershell
python -m agents --paper test_flow.json --model STSSDL --libcity-root "D:\LibCity 2.0\LibCity-modernization" --libcity-ref e76d309
~~~

Use --task if the paper does not declare the current LibCity task slug; the default is traffic_state_pred. Use --source-ref to pin a paper tag or commit explicitly; otherwise an existing repo_commit/commit field or the paper repository HEAD is resolved to a commit and recorded. An explicitly supplied local --paper-pdf can also be read by the adapter.

The command clones the selected LibCity commit into a per-run directory. It does not change the base checkout or use the historical embedded Bigscity-LibCity. The migration agent may read the reference code and edit only the candidate's model, data/executor helpers and runtime/example configs; it does not execute code. The default run writes candidate.patch and run.json under data/candidates/<run_id> and leaves model registration, smoke and benchmark pending. A directory lock prevents overlapping runs using the same output root.

Environment defaults: AGENTCITY_LIBCITY_ROOT, AGENTCITY_LIBCITY_REF, AGENTCITY_LIBCITY_PYTHON, AGENTCITY_OUTPUT_DIR, AGENTCITY_DATA_DIR and AGENTCITY_RUNNER_IMAGE. CLI flags override them; when using manual and scheduled entry points later, give both the same output root.

## Optional validation for a later acceptance run

Only add --validate when ready to execute candidate code. Supply --data-dir and --runner-image (or the corresponding environment defaults). The image must be a trusted, locally provisioned Linux Docker image with Python and the dependencies of the chosen modern LibCity commit, without publishing credentials. The host's Python does not run the model. --libcity-python identifies the Python executable **inside** the image. Use --gpu-device to pass a device from a GPU-enabled Docker host; the candidate config still controls which device LibCity uses.

Validation checks the model registration, runs a one-epoch smoke using **validation only**, then performs the benchmark through LibCity's Python API. Supply --space with a JSON object of dotted config keys and candidate values to use LibCity's validation-selected tuning; --max-trials sets its budget. Only the best trial reaches the test set. The worker does not install paper dependencies, has no network, and gets a read-only candidate and dataset plus a separate writable artifact directory. This first path expects a model that supports training and validation.

Logs and LibCity artifacts are saved under the run's validation directory. A zero exit code alone is not success: actual structured metrics and required files are checked, and downstream stages stay pending if a stage fails. There is no publishing command in this round.

## Legacy entry points

The existing FastAPI dashboard can still be used for local literature work. The old migration/tuning endpoints and batch entry points no longer launch the embedded runtime; use python -m agents instead. The embedded tree and historical benchmark outputs are kept as reference material, not as a training fallback.

## Publication

This work accompanies the following paper received in the *Frontiers of Computer Science* special column “Code & Data in Earth Science”:

**[LibCity2025: Recent Advances and Unified Evaluation for Urban Traffic Prediction](https://doi.org/10.1007/s11704-026-60579-w)**, *Frontiers of Computer Science*, 2026.
