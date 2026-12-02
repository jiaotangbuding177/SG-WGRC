# SG-WGRC method-strengthening research

This research branch contains the implementations developed for two concrete
problems: discovering shared workflows from recovered task instances and
localizing changes after paired direct/skill-assisted trials. The original
native SG-WGRC pipeline remains in the main repository.

Only the generic algorithm code, controlled demonstrations, tests, public
research basis and aggregate validation results are released here. The original
enterprise records, source-level annotations, evidence quotations, case
identifiers, private recovery archives and authentication data are not released
on a public branch.

## What the algorithms do

| Module | Method and code |
| --- | --- |
| Workflow grouping | Ordered operation alignment and rule–input/output compatibility; [workflow_merge.py](原型/workflow_merge.py), [group_workflows.py](原型/group_workflows.py) |
| Large-scale discovery | Sparse candidate retrieval across task goal and process text, bounded latent semantic supplementation; [sparse_group.py](规模与执行诊断/路线/sparse_group.py) |
| Evidence verification | Require a common goal, main operation sequence, trace evidence, and group-wide consistency; [semantic_group.py](规模与执行诊断/组织/semantic_group.py) |
| Feedback diagnosis | Native execution event normalization, skill selection and resource use diagnosis; [native_events.py](规模与执行诊断/执行诊断/native_events.py), [diagnose_pair.py](规模与执行诊断/执行诊断/diagnose_pair.py), [selection_feedback.py](规模与执行诊断/执行诊断/selection_feedback.py) |
| Trial revision | Evidence-supported repair candidates, minimal changes, regression gates; [revision_plan.py](原型/revision_plan.py), [probe_repair.py](原型/probe_repair.py) |
| Integration | [method_pipeline.py](原型/method_pipeline.py), [native-method-hooks.patch](原型/native-method-hooks.patch) |

## Reproduce the offline demonstrations

From the repository root, using Python 3.10 or later:

```powershell
python -m pip install -r "方法深化/requirements-research.txt"
python -B -X utf8 "方法深化/原型/group_workflows.py" "方法深化/原型/merge_example.json" --out group.json
python -B -X utf8 "方法深化/规模与执行诊断/路线/sparse_group.py" "方法深化/原型/merge_example.json" --out sparse.json
python -B -X utf8 "方法深化/原型/revision_plan.py" --demo --out revision.json
python -B -X utf8 "方法深化/原型/probe_repair.py" --search-patches
```

These are **controlled examples**, not enterprise experiment results. The
historical aggregate findings and their limitations are recorded separately in
[研究验证摘要.md](研究验证摘要.md). Do not present the old historical route
retrieval rate as the measured accuracy of reusable-workflow discovery.

The real source-level evaluation reference must be provided locally by the
data owner. The public branch deliberately does not contain private enterprise
source mappings or case-level histories.

The revised [reusable workflow catalogue](复用工作流复核/公开工作流目录.csv)
contains 112 recurring, reusable procedures, rather than the earlier complete
task-type inventory. See the [review summary](复用工作流复核/复用工作流复核摘要.md)
for the selection criteria and evaluation denominators.

## Zero-model workflow grouping benchmark

[Actual script-only evaluation](工作流归并实测/公开实测摘要.md) compares retrieval, strict grouping, lexical alignment and a connected-component ablation on the frozen 112-workflow reference. It reports the measured limitations rather than estimates; source-level records remain local.

## Semantic verification research

[Prior work and algorithm selection](语义归并调研/语义模块调研与算法选型.md): evidence-grounded, budgeted semantic constraints and candidate-graph clustering, based on published research and the measured zero-model bottleneck.

## Live semantic verification pilot

[Measured 96-relation pilot and algorithm code](语义归并实测/公开实测摘要.md) reports same-query semantic gains, output validation, constrained grouping and the execution blocker. Later budget checkpoints remain unmeasured. Provider-specific configuration and source-level results remain local.
