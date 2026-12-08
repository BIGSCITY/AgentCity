# AgentCity

AgentCity discovers papers, prepares model adaptations, and evaluates them against a separate modern LibCity checkout. It records each experiment, exposes the results to the dashboard, and can prepare a Draft PR for a verified candidate. It does not merge changes or modify the LibCity base checkout.

## Installation and model service

Use Python 3.11+ and Git in the AgentCity checkout:

~~~powershell
python -m pip install -r requirements.txt
~~~

Set `AGENTCITY_LLM_BASE_URL` to an OpenAI-compatible HTTPS base URL (include `/v1` when the provider uses it), `AGENTCITY_LLM_API_KEY` to the key, and `AGENTCITY_LLM_MODEL` to the provider's model name (for example, `glm-5.4`). Set them in the process environment or an untracked `.env`. The service receives paper information and source excerpts, not datasets or experiment outputs. Use a provider authorized to receive the code being adapted.

The single-paper command also supports the prior Claude adapter when no `--llm-model` or `AGENTCITY_LLM_MODEL` is set. That adapter uses `ANTHROPIC_API_KEY` and, when required, `ANTHROPIC_BASE_URL`. Optional legacy dashboard searches may use `SERPER_API_KEY`. Do not put keys in the paper catalog or commit them.

## Reproduce the local DLinear example

1. From AgentCity, use the paper record checked into this repository and specify a modern LibCity revision. This creates a candidate patch and `run.json` in `data/candidates/<run_id>/`; by default it does not train or publish.

   ~~~powershell
   python -m agents --paper examples/dlinear-paper.json --libcity-root ../LibCity-modernization --libcity-ref e76d309 --llm-model glm-5.4
   ~~~

2. Review the generated patch, then evaluate the same candidate. The dataset directory should contain a `METR_LA/` subdirectory and its atomic files. The local option is for reviewed code and does not provide operating-system isolation; use Docker for candidates not reviewed by a person.

   ~~~powershell
   python -m agents --validate-run <run.json> --data-dir <dataset-directory> --data-version <version-or-checksum> --local-python <LibCity-python.exe> --device cuda --space examples/dlinear-search.json --max-trials 2 --benchmark-epochs 3
   ~~~

   For Docker, replace `--local-python` with `--runner-image <image>`. Use a trusted, locally prepared Linux image containing the dependencies of the selected LibCity revision. Docker mounts only the candidate, the read-only dataset and the experiment directory; it does not provide network access or publishing credentials. `--libcity-python` selects the interpreter inside the image. `--gpu-device` can pass a specific GPU. If neither `--validate-run` nor `--validate` is used, no candidate code is executed.

3. Create and inspect a **local** Draft PR preview without sending anything to GitHub:

   ~~~powershell
   python -m agents publish --run <run.json> --repository <owner/repo> --base <LibCity-branch> --preview
   ~~~

The local acceptance run used GLM-5.4 for the DLinear adaptation and full METR-LA with LibCity `e76d309`. It completed registration, one short training run, two validation-only trials (three epochs each, learning rates 0.001 and 0.003), and a single test evaluation of the selected trial. Test results were MAE 5.7747 / RMSE 8.6090 at the first horizon and MAE 5.2895 / RMSE 8.9219 at the second horizon. This is a LibCity integration benchmark, not a reproduction of the original paper's reported experiment.

All stages are recorded separately. A patch or an exit code alone does not imply a successful experiment. Methods that evaluate without training have no short training stage. For methods supporting validation, `--space` uses LibCity to choose parameters from validation results and evaluates the selected configuration on the test set.

## Incremental paper discovery

~~~bash
python -m agents discover --sources examples/paper-sources.json --state data/literature/catalog.json
~~~

The source file defines journal and proceedings queries using Crossref and a supplemental arXiv query. Each source saves its own last successful date. The overlapping search window recovers late entries, and DOI and arXiv identifiers link versions. When a source fails, its last successful date stays unchanged. Paper records without confirmed code remain in the catalog for subsequent checks. Public PDFs can be saved locally to help locate links named in the paper.

## Monthly execution and publication

Run the same command manually or on a dedicated server. Set `AGENTCITY_LIBCITY_ROOT`, `AGENTCITY_LIBCITY_REF`, `AGENTCITY_OUTPUT_DIR`, `AGENTCITY_DATA_DIR`, `AGENTCITY_RUNNER_IMAGE`, and the model-service settings. Use a persistent output directory outside the LibCity checkout so that reading and writing progress do not depend on the current checkout. A file lock prevents overlapping candidate runs in that directory.

~~~bash
python -m agents monthly --sources examples/paper-sources.json --validate --data-version DATA_VERSION --limit 2 --summary /srv/agentcity/results/monthly.json
~~~

The command saves evaluated runs in the summary for an independent publishing process. Failed candidates are recorded and are not eligible. A prepared candidate can be revisited later when validation is enabled. The existing paper catalog can also be used directly with `--paper` and `--model`.

Before live publishing, configure the receiving LibCity repository and branch. The branch must match the evaluated base revision; evaluate again if it moves. Only the trusted publisher receives a GitHub App installation token in `AGENTCITY_GITHUB_TOKEN`. Use the following command without `--preview` only when authorized to create or update Draft PRs:

~~~bash
python -m agents publish --summary /srv/agentcity/results/monthly.json --repository OWNER/REPOSITORY --base BRANCH --preview
~~~

A candidate gets a stable branch, so a retry updates its existing Draft PR rather than opening another. The PR includes the paper, source revision and license, LibCity revision, dataset and split, seed, configuration and metrics. Failed or unevaluated runs do not reach publication.

Choose **one** scheduler: your server's monthly job, or [the included GitHub Actions workflow](.github/workflows/monthly-research.yml). For GitHub Actions, provide one dedicated Linux runner with the `agentcity` label (and Docker) and a persistent results directory accessible to both jobs. The workflow is disabled unless `AGENTCITY_MONTHLY_ENABLED` is `true`. It requires the default branch to contain the workflow for scheduled runs. Publishing is separately disabled unless `AGENTCITY_PUBLISH_ENABLED` is `true`; configure the GitHub App in the dedicated publishing environment. [GitHub schedule rules](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#schedule).

## Dashboard and experiment results

~~~bash
uvicorn server:app --host 127.0.0.1 --port 8000
~~~

For the single-user dashboard, set `AGENTCITY_OUTPUT_DIR` to the same directory as the CLI. The experiment panel lists each run and downloads its metrics, configuration, patch, and redacted logs. The migration-plan download remains separate. Set `AGENTCITY_WEB_TOKEN` to require a token on the API, and enter the token in the dashboard. Public or multi-user hosting should use its own access controls; the dashboard is not a multi-user authorization service.

Historical scripts and the embedded LibCity remain reference material. The retired migration and tuning controls do not launch them. Use `python -m agents` for modern experiments.

## Publication

This work accompanies the following paper received in the *Frontiers of Computer Science* special column “Code & Data in Earth Science”:

**[LibCity2025: Recent Advances and Unified Evaluation for Urban Traffic Prediction](https://doi.org/10.1007/s11704-026-60579-w)**, *Frontiers of Computer Science*, 2026.
