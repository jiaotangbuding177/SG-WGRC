# SG-WGRC

SG-WGRC builds reusable agent skills from past user–agent sessions. This repository contains a research implementation of the three modules in the manuscript and a small Chinese-language dataset.

| Module | Implementation |
| --- | --- |
| Workflow organization | `pipeline/build.py` recovers distinct tasks and links follow-up turns to the work they modify. It groups tasks by goal and main operations. M1 summarizes each group as ordered steps with inputs, outputs and references to the source turns. |
| Candidate skill construction | M2 returns an entry for every supporting session and workflow step. Observed entries cite turns and retain operations, resources, corrections and tool results. Missing entries give the reason. Only observed records feed cross-session generalization. M3 receives the executor's tool and dependency inventory and writes `SKILL.md` plus the files referenced at its steps. The build orchestrator then tests those resources on source materials and attaches the observations to that version. |
| Candidate skill validation | After source checks pass, `sgwgrc.py` selects matching evolution tasks. `pipeline/actor.py` runs paired tasks in fresh OpenClaw workspaces. `pipeline/validate.py` examines reuse, delivery and measured cost. Trace-grounded repairs are checked against original and triggering materials, then tried again on affected tasks. |

Admission requires successful skill-assisted delivery on all selected tasks, observed reuse, working resources, and strictly lower **aggregate** input-plus-output tokens **and** model calls. Each arm uses the same request, input files, agent, model, image and budget. Calls are requests forwarded to the configured model endpoint, including retries and helper calls seen there. Missing usage or evidence leaves the review pending. Construction, diagnostic and review costs are recorded separately from the paired business executions.

## Dataset

Each UTF-8 JSONL file has one record per line. Inline `inputs` map relative filenames to their text contents. The three files can be read independently using Python's standard `json` module.

| File | How it is used |
| --- | --- |
| [data/sessions.jsonl](data/sessions.jsonl) | Historical session excerpts for workflow organization and construction. Each turn has its original position, role and text. |
| [data/heldout.jsonl](data/heldout.jsonl) | Separate evolution sources used for candidate trials. Each record supplies one request, its inputs and the expected output filenames. |
| [data/test.jsonl](data/test.jsonl) | Three frozen test requests with their ten original text attachments. T0082 asks for an offline lesson and exercise, T0144 for a training timetable and calendar, and T0151 for a procurement quotation. These records are reserved for downstream evaluation. |

The sample includes **4 construction sessions (34 messages), 6 independent evolution trial tasks and 3 formal test tasks**. The construction examples cover interactive teaching pages and the two contract-review cases in the manuscript appendix: the supplier's revision of clause 6.4 and the client's revision of a two-site exclusivity clause. The trial pool has four teaching tasks and two further contract tasks. The ten evolution sources have distinct source-component IDs.

Historical turns are excerpts. Names and local paths were removed or replaced. The four contract inputs in the construction and trial files are paragraph excerpts from archived **reconstructed DOCX** materials. Their source hashes and paragraph positions are recorded in the data. The trial requests add output filenames for the sample release. The three formal test cases include ten original attachments embedded as UTF-8 strings with source line endings and byte-order marks preserved.

## Run

Use Python 3.11 or later. To verify the dataset structure and the split identifiers locally:

```sh
python sgwgrc.py inspect
```

For skill construction, configure an OpenAI-compatible chat completions endpoint. Set `SGWGRC_MODEL` to the builder model ID, `SGWGRC_BASE_URL` to the API base (for example, a URL ending in `/v1`), and `SGWGRC_API_KEY` to the credential when required. Endpoints without a response-format parameter can use `SGWGRC_JSON_MODE=0`.

```sh
python sgwgrc.py build --work ../sgwgrc-runs
```

The work directory holds the source hash, workflow groups, turn evidence, builder requests, candidate packages and step-level construction records. In each construction record, `alignment` contains the full M2 matrix and `resource_check` contains the observed outcome, evidence paths, and a binding to the exact package, materials, budget and executor. Build checks candidates before trial selection, including candidates with no matching trial. If the executor is unavailable, its inventory and checks record that condition. Run build again after configuring the executor to complete pending checks. A passed result can be reused for the same binding.

### Paired validation

Validation uses the original Docker-based OpenClaw executor and a model usage relay. It requires a running Docker engine, the corresponding OpenClaw tools image loaded locally, and the pinned runtime files. The historical image tag is `skillloop-openclaw-eval:2026.9.5-tools-v5-final-20261008`. The image is a separate lab dependency. To retrieve the runtime:

```sh
git clone --filter=blob:none --sparse --single-branch --branch codex/wrd58-thin-pipeline https://github.com/jiaotangbuding177/WRD_dataset.git ../wrd-runtime
git -C ../wrd-runtime sparse-checkout set full_evolution/20261109/execution/local
git -C ../wrd-runtime switch --detach d8817cdfec80930d1cd4cc780288b1dce913d185
```

Set `SGWGRC_RUNTIME` to the absolute path of `full_evolution/20261109/execution/local/runtime` in that checkout. Its sibling `lib/` and `DESIGN_PINS.json` are used by the usage relay. Set `SGWGRC_MODEL_CONFIG` to a **private file outside this repository** with the actor endpoint and its actual model limits. Example structure:

```json
{
  "model": "your-actor-model",
  "base_url": "https://your-provider.example/v1",
  "api_key": "your-actor-key",
  "max_tokens": 8192,
  "context_window": 65536,
  "context_tokens": 65536
}
```

```sh
python sgwgrc.py validate --work ../sgwgrc-runs --image skillloop-openclaw-eval:2026.9.5-tools-v5-final-20261008
```

The run directory contains both arms' observed artifacts, usage and decision records. Admitted packages appear under `library/`. Run one validation process per host with the default relay port 18759. The builder endpoint also performs post-execution evidence review. Inspecting delivery files, tools and model receipts is necessary when comparing a new run to reported experimental results.

## Provenance

The implementation adapts the historical screen, make, prepare, actor and review stages to the manuscript's workflow organization, candidate construction and validation modules. The data files form a public subset of the evaluation sources. [Historical method code](https://github.com/jiaotangbuding177/WRD_dataset/tree/d8817cdfec80930d1cd4cc780288b1dce913d185/full_evolution/20261109/historical_pipeline) · [Evolution archive](https://github.com/jiaotangbuding177/WRD_dataset/tree/f05fcf4aa83e6b3ffc51b37577db55819c9a305c/full_evolution/20261109) · [Frozen test registry (access-controlled)](https://github.com/jiaotangbuding177/skillsloop-eval750-q-handoff/tree/36dbc8b8f00a2f4293e6f22648f5d2bd1797c5e2/DATA)
