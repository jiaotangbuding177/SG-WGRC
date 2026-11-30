# SG-WGRC

SG-WGRC builds reusable agent skills from past user–agent sessions. This repository contains a research implementation of the three modules in the manuscript and a small Chinese-language dataset.

| Module | Implementation |
| --- | --- |
| Workflow organization | `pipeline/build.py` recovers distinct tasks and links follow-up turns to the work they modify. It groups tasks by goal and main operations. M1 summarizes each group as ordered steps with inputs, outputs and references to the source turns. |
| Candidate skill construction | M2 returns an entry for every supporting session and workflow step. Observed entries cite turns and retain operations, resources, corrections and tool results. Missing entries give the reason. Only observed records feed cross-session generalization. M3 receives the executor's tool and dependency inventory and writes `SKILL.md` plus the files referenced at its steps. The build orchestrator then tests those resources on source materials and attaches the observations to that version. |
| Candidate skill validation | After source checks pass, `sgwgrc.py` selects matching evolution tasks. `pipeline/actor.py` runs paired tasks in fresh OpenClaw workspaces. `pipeline/validate.py` examines reuse, delivery and measured cost. Trace-grounded repairs are checked against original and triggering materials, then tried again on affected tasks. |

Admission requires successful skill-assisted delivery on all selected tasks, observed reuse, working resources, and strictly lower **aggregate** input-plus-output tokens **and** model calls. Each arm uses the same request, input files, agent, model, image and budget. Calls are requests forwarded to the configured model endpoint, including retries and helper calls seen there. Missing usage or evidence leaves the review pending. Construction, diagnostic and review costs are recorded separately from the paired business executions.

The appendix prompts are implemented as `M1`, `M2` and `M3` in [build.py](pipeline/build.py). M1 returns the goal and ordered, evidence-linked steps of a group. M2 returns one observed or missing record for each step in each session. M3 packages the metadata, workflow and step-bound resources. The orchestrator supplies the observed resource checks by exercising the resulting files with the native actor. The executable prompts add JSON contracts so the following stage can validate each response.

## Dataset

Each UTF-8 JSONL file has one record per line. Inline `inputs` map relative filenames to their text contents. Each file can be read independently using Python's standard `json` module.

| File | How it is used |
| --- | --- |
| [data/sessions.jsonl](data/sessions.jsonl) | Historical session excerpts for workflow organization and construction. Each turn has its original position, role and text. |
| [data/heldout.jsonl](data/heldout.jsonl) | Separate evolution sources used for candidate trials. Each record supplies one request, its inputs and the expected output filenames. |
| [data/test.jsonl](data/test.jsonl) | Three frozen test requests with their ten original text attachments. T0082 asks for an offline lesson and exercise, T0144 for a training timetable and calendar, and T0151 for a procurement quotation. These records are reserved for downstream evaluation. |
| [data/rubrics.jsonl](data/rubrics.jsonl) | The original, frozen judge-only criteria for the three test tasks, with 11, 12 and 12 items respectively. Scoring uses this file after execution. Task workspaces receive the request and its inputs. |

The sample includes **4 construction sessions (34 messages), 6 independent evolution trial tasks and 3 formal test tasks**. The construction examples cover interactive teaching pages and the two contract-review cases in the manuscript appendix: the supplier's revision of clause 6.4 and the client's revision of a two-site exclusivity clause. The trial pool has four teaching tasks and two further contract tasks. The ten evolution sources have distinct source-component IDs.

Historical turns are excerpts. Names and local paths were removed or replaced. The four contract inputs in the construction and trial files are paragraph excerpts from archived **reconstructed DOCX** materials. Their source hashes and paragraph positions are recorded in the data. The trial requests add output filenames for the sample release. The three formal test cases include ten original attachments embedded as UTF-8 strings with source line endings and byte-order marks preserved.

## Run from a fresh checkout

The repository includes the OpenClaw adapter and its request meter. The executor also needs a running local Docker Engine, an OpenClaw image and a provider for model inference. Use Python 3.11 or later on the host.

### Check the code and sample without a model

```sh
python sgwgrc.py inspect
python sgwgrc.py list-skills --examples
python -B examples/replay.py
python -B -m unittest discover -s tests -v
```

The example library contains the contract-clause candidate built and revised with two construction sessions. Its registered snapshot includes the actual `SKILL.md`, the paragraph locator, the decision template and their hashes. Its paired native cost measurements are pending. It is available for demonstration on new requests. Formal runs use admitted skills. [Example package](examples/skills/wf-001) · [Example provenance](examples/skills/registry.json)

The offline replay feeds nine archived Codex answers to the current builder, verifies the initial and revised files against the original hashes, and executes the regenerated locator on the two source excerpts and the revision-triggering excerpt. The expected matches are paragraphs 4, 2 and 3. Use `python -B examples/replay.py --output ../contract-replay` to retain the generated packages and check outputs. The archive covers construction and revision. Admission still requires separately measured OpenClaw trials. [Replay records](examples/contract_replay.json)

### Connect OpenClaw and the model

1. Import the original laboratory archive or build the compatible public image from the pinned OpenClaw commit. The following commands use the public tag. For the imported original, substitute `sgwgrc/openclaw:2026.9.5-frozen`. [Image setup, version and archive hashes](openclaw/README.md)
2. Set `SGWGRC_MODEL_CONFIG` to the absolute path of a private JSON file outside this checkout. Both the builder and the executor can use this profile. Fill in the provider's actual limits. The fields below illustrate the format.

```json
{
  "model": "ecnu-max",
  "base_url": "https://chat.ecnu.edu.cn/open/api/v1",
  "api_key": "YOUR_PRIVATE_API_KEY",
  "max_tokens": 8192,
  "context_window": 65536,
  "context_tokens": 65536
}
```

In PowerShell, set `$env:SGWGRC_MODEL_CONFIG = 'C:\private\model.json'`. On Linux use `export SGWGRC_MODEL_CONFIG=/private/model.json`. The optional `SGWGRC_MODEL`, `SGWGRC_BASE_URL` and `SGWGRC_API_KEY` override the builder profile. Set `SGWGRC_JSON_MODE=0` if the builder endpoint requires ordinary JSON instructions. The host relay uses port 18759. Run one execution at a time on each host.

```sh
python sgwgrc.py doctor --image sgwgrc/openclaw:2026.9.5-compatible
```

`available: true` confirms that the runtime, image, tools probe and local configuration are ready. The first model dispatch checks the provider connection. If the probe fails, `diagnostics` separates Docker access, image availability, model profile and container tools. On Windows, a running Docker Desktop window and `docker=permission_denied` can coexist. Run `docker version --format "{{.Server.Version}}"` in the same terminal that will launch SG-WGRC to test its access to the engine.

### Build, validate, publish and use skills

Run the three method stages and then compare direct execution with the admitted library on a frozen task. The same image, actor model, input files, deliverable requirements and limits apply to both arms.

```sh
python sgwgrc.py pipeline --work ../sgwgrc-runs --image sgwgrc/openclaw:2026.9.5-compatible --task-id T0082 --arm both
```

To work stage by stage or reuse an existing run:

```sh
python sgwgrc.py build --work ../sgwgrc-runs --image sgwgrc/openclaw:2026.9.5-compatible
python sgwgrc.py validate --work ../sgwgrc-runs --image sgwgrc/openclaw:2026.9.5-compatible
python sgwgrc.py list-skills --work ../sgwgrc-runs
python sgwgrc.py run --work ../sgwgrc-runs --image sgwgrc/openclaw:2026.9.5-compatible --task-id T0082 --arm both
```

Build writes the workflow groups, full M2 evidence matrix, candidate packages and source-material checks. Recurrence requires execution evidence from at least two historical sessions. Groups with insufficient evidence are recorded for later review. Validation compares direct and skill-assisted runs on matching evolution tasks. A measured cost overrun triggers a paired diagnosis, with the triggering task and observed results supplied to revision. The latest completed validation points to its own frozen library, including an empty library when it admitted no candidates. The one-command experiment uses precisely that snapshot. Each admitted package carries its decision and file hashes. You can explicitly select the deployment library accumulated across runs with `--library ../sgwgrc-runs/library`.

### Use a skill on a new task

The repository includes a new illustrative task with two versions of a contract clause and a requested reply. This command lets native OpenClaw discover the bundled candidate and use its resources. The output records the arm as `demonstration`. The program rejects demonstration packages on formal test tasks.

```sh
python sgwgrc.py run --examples --task-json examples/request.json --arm skill --image sgwgrc/openclaw:2026.9.5-compatible
```

To use your admitted library, substitute `--library /path/to/library` for `--examples`, or use `--work ../sgwgrc-runs` to select the latest validation there. A new task JSON contains `id`, `prompt`, `inputs` and `deliverables`. The native actor receives the required output filenames even when the prompt omits them. For text, use a literal UTF-8 string. For original DOCX, PDF and other binary files, map the input name to `{"file":"attachments/source.docx","sha256":"<64 hex characters>"}`. File references resolve relative to the task JSON or dataset directory. Both arms receive identical verified bytes. Run `Get-FileHash -Algorithm SHA256` in PowerShell or `sha256sum` on Linux to obtain the digest. [Example request](examples/request.json)

### Reuse historical retained skills

If you have the original WRD release with its 12 Git LFS volumes, the importer reads those volumes and copies only the named skill packages. It verifies the pinned release manifest, every volume digest and the package's entries in the original 29-skill, 154-file catalog before registering the selected files. The output directory must be new. [Frozen WRD release](https://github.com/jiaotangbuding177/WRD_dataset/tree/3a9ac4550430c50da301fd019528d96ee8ac5512) · [Importer](pipeline/import_retained.py)

```sh
python -m pipeline.import_retained --release /path/to/WRD_dataset --output ../historical-library --skill teaching-html-demo
python sgwgrc.py list-skills --library ../historical-library
python sgwgrc.py run --library ../historical-library --task-id T0082 --arm both --image sgwgrc/openclaw:2026.9.5-compatible
```

### Read the run evidence

Each downstream run freezes the verified packages, mounts them under `/workspace/skills/` and lets OpenClaw select skills through its native catalog. Reuse requires a full skill read and evidence of subsequent adoption in the same session. Opening a template alone does not establish adoption. The relay counts the catalog in the first request whenever OpenClaw includes it, even if no skill is subsequently read. Execution receipts preserve known costs before post-execution review. Each receipt links to delivered files and their reader checks. `results.json` aggregates delivery, calls and tokens per arm with coverage. [Library and downstream runner](pipeline/library.py) · [Native actor and evidence review](pipeline/actor.py)

For item-level quality on a frozen test task, append `--score` to either `run` or `pipeline`. The judge reads anonymized deliverables against the same frozen criteria across arms. Quality is computed separately from delivery success. Judge calls are recorded separately from execution costs. [Rubrics](data/rubrics.jsonl) · [Scorer](pipeline/score.py)

Visual and interactive criteria require inspection of the artifact. The scorer consumes inspections bound to the actual delivered bytes. Where the necessary reader is available, the offline reader container can render documents, inspect a browser or import a calendar. Additional independent observations can be supplied to `run --score --observations FILE` or to the standalone scorer. A required item without sufficient evidence leaves the dimension and overall Q unresolved. For a rubric that explicitly compares two files, a confirmed missing side earns zero on that comparison and the original item weight remains in place.

The default judge receives text. If your quality judge accepts images, set `SGWGRC_JUDGE_VISION=1` to send the captured pages and browser screenshots to that judge. An image that the judge never received cannot substantiate a visual rating. Reader and judge work takes place after the business episode and is recorded separately from its model usage.

```sh
python -m pipeline.score --run /path/to/execution/test-RUN --rubrics data/rubrics.jsonl --observations /path/to/observations.json
```

## Provenance

The implementation adapts the historical screen, make, prepare, actor and review stages to the manuscript's workflow organization, candidate construction and validation modules. The data files form a public subset of the evaluation sources. [Historical method code](https://github.com/jiaotangbuding177/WRD_dataset/tree/d8817cdfec80930d1cd4cc780288b1dce913d185/full_evolution/20261109/historical_pipeline) · [Evolution archive](https://github.com/jiaotangbuding177/WRD_dataset/tree/f05fcf4aa83e6b3ffc51b37577db55819c9a305c/full_evolution/20261109) · [Frozen test registry (access-controlled)](https://github.com/jiaotangbuding177/skillsloop-eval750-q-handoff/tree/36dbc8b8f00a2f4293e6f22648f5d2bd1797c5e2/DATA)
