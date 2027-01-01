ACE-Vul
================

ACE-Vul detects file-level vulnerabilities by combining a target-code
representation with an evidence graph. The model encodes the selected target-file risk region and evidence snippets with CodeBERT, propagates messages with a two-layer relational graph
attention network (R-GAT), aggregates Support and Contradiction evidence separately, and predicts
the vulnerability label. Training has two stages: standard class-weighted
supervision (Stage I), followed by counterfactual evidence-removal training
(Stage II).

Contents
--------

- `code/core/`: the evidence model, graph construction utilities, and data
  collation.
- `code/pipelines/`: evidence generation, normalization, edge generation,
  graph completion, dataset construction, two-stage training, and prediction
  export.
- `data/reposvul.jsonl`: prepared ReposVul data used for the main pipeline.
- `cve2026/`: released pre-fix and post-fix CVE diagnostic inputs, evidence and
  edges.
- `entry.sh`: command-line entry point for evidence generation, Jev role
  generation, and two-stage training.

Installation
------------

Requirements:

- Python 3.9+
- PyTorch with CUDA support for training
- A CUDA-capable GPU with sufficient memory for `microsoft/codebert-base`

Install the principal Python dependencies in a clean environment:

```bash
pip install torch transformers numpy scikit-learn requests "scipy>=1.9"
```

Jev Role Generation
-------------------

The default role mode is `jev`. Set `TYPESAFE_API_KEY` in your environment
before generating new decisions. Each uncached request sends the target risk
region and **one** retained evidence snippet to TypeSafe. This can incur API
charges. The request excludes labels, split names, patches, proposer descriptions
and other evidence.

```bash
./entry.sh roles
DATA_PATH=data/project.jsonl ROLES_PATH=data/project_roles.json ./entry.sh roles
```

`roles` reads an existing evidence dataset. It covers train, validation and
test, and writes `roles.json` next to the dataset unless `ROLES_PATH` is set.
`JEV_MODEL` defaults to `jev-latest`. Set it to a specific available model
version for reproducibility. `JEV_WORKERS` defaults to 4.

> The experiments reported in the paper used Jev-1.14.0. The default model alias may refer to a different version as the service evolves.

The generator reuses identical requests by hashing the model, prompt and
input code. The adjacent `.requests.jsonl` journal stores hashes and validated
probability pairs for resuming interrupted runs. A failed request stops the
pipeline. Rerun `./entry.sh roles` to resume. The generator replaces the
final role file only after all samples succeed.

`train`, `stage1` and `stage2` automatically prepare the cache before training.
To use a frozen archive without generation, including older files without
per-evidence hashes, run `JEV_CACHE_ONLY=1 ./entry.sh train`. The loader
still validates input fingerprints, masks and role probabilities. Use a new
`ROLES_PATH` to regenerate roles alongside a legacy archive.

Two-Stage Training
------------------

Both stages use the same frozen Jev probabilities from `data/roles.json`.
To learn Support/Contradiction probabilities with the MLP instead, use the
second command:

```bash
chmod +x entry.sh
./entry.sh train
ROLE_MODE=learned RUN_NAME=reposvul_learned ./entry.sh train
```

This runs Stage I for five epochs and then initializes Stage II from the Stage
I checkpoint with the highest validation F1 (earliest tie). Set
`STAGE1_EPOCH` to explicitly select a checkpoint. The default configuration uses batch
size 16, CodeBERT learning rate `2e-5`, other-module learning rate `1e-4`,
two R-GAT layers with a 768-dimensional hidden projection, and
positive class weight `n_negative / n_positive` on the training split.
Stage II uses weighted cross entropy plus `0.2 * L_cf`.
It physically deletes disjoint top/bottom evidence sets (up to two per role)
and applies a logit margin of 0.5 to the label-aligned removal and zero to
the opposite removal. Graphs with fewer than two evidence nodes use CE only.

Stage II and prediction export infer the R-GAT hidden dimension from the
checkpoint. Use the same role mode at training and prediction time.
The Jev JSON maps each sample UID to its input fingerprint, pool
mask and ordered role pairs. The risk input and split are already materialized
in each JSONL record. The loader checks the packaged input fingerprint and
pool mask.

Run a single stage when needed:

```bash
RUN_NAME=reposvul_replication ./entry.sh stage1
RUN_NAME=reposvul_replication ./entry.sh stage2
```

Stage I checkpoints and result summaries are written below
`experiments/checkpoints/main/`. Stage II selects its saved checkpoint by
validation F1.

You can download the Stage II checkpoint use the following links:

```
https://drive.google.com/file/d/1YYbqZQ0Yx3NPIqPVAWuqi58-qTjzOYEr/view?usp=sharing
```

Evidence and Graph Pipeline
---------------------------

You can download the original raw ReposVul Dataset use the following links:

```
https://drive.google.com/file/d/1szQ9FnIC_onQRu_TjZ2uofkjv9z_s4pv/view
```

You can download the generated complete ReposVul Dataset and the Jev probabilities use the following links:

```
https://drive.google.com/file/d/1luvsVjtXVtgBEDEL09ViIGX048F14ruf/view?usp=sharing
https://drive.google.com/file/d/1-B2NHavC1J5DeZrej-FwVORZFiUxT3SL/view?usp=sharing
```

To construct a new dataset directly from the original nested `ReposVul.jsonl`,
place the downloaded file at `data/ReposVul.jsonl` and run:

```bash
OPENCLAW_MODEL=openai/gpt-5.4 \
./entry.sh evidence
```

The defaults are equivalent to the command above: raw `data/ReposVul.jsonl`
is read and the generated complete dataset is written to
`data/reposvul.jsonl`. Set `EVIDENCE_INPUT` or `EVIDENCE_OUTPUT` explicitly
when preserving an existing dataset.

`entry.sh evidence` expands the raw `details` records into one file sample per
JSONL line, assigns stable UIDs and creates the project-disjoint split by
default. Use `--split-strategy stratified` to retain existing split assignments
and fill missing assignments with a label-stratified 80/10/10 split.
Set `EVIDENCE_SPLIT_SEED` to change the seed.

To regenerate a project-disjoint split, install SciPy 1.9+ and run:

```bash
./entry.sh evidence --split-strategy project --split-seed 42
```

| Split | Samples | Positive | Negative | Positive rate |
|---|---:|---:|---:|---:|
| Train | 6,214 | 693 | 5,521 | 11.15% |
| Validation | 777 | 86 | 691 | 11.07% |
| Test | 777 | 87 | 690 | 11.20% |
| Total | 7,768 | 866 | 6,902 | 11.15% |

For the **chronological** split, use a separate work directory and output:

```bash
./entry.sh evidence --split-strategy chronological \
  --work-dir experiments/openclaw_temporal --output data/reposvul_temporal.jsonl
```

To **only repartition** the already prepared file-level dataset, without
regenerating evidence or roles:

```bash
python code/pipelines/prepare_reposvul_input_temporal.py \
  --input data/reposvul.jsonl --output data/reposvul_temporal.jsonl
```

This replaces previous split assignments without relabeling or reordering
samples. It ranks by UTC `commit_date` (to the second), then lowercase
project name, commit ID and numeric ReposVul UID indices (other user-supplied
UIDs sort lexically). The latest 10% (rounded to a whole sample) are test,
the preceding 10% validation, and the remainder training. The seed is unused;
a commit or CVE can span partitions. On the frozen 7,768-sample dataset,
the unexchanged split contains 6,214/777/777 files with **671/61/134**
positives. Different input labels need not yield those class counts.

Repository evidence generation requires Git, a configured OpenClaw CLI with
`infer model run`, and the Tree-sitter grammars. Install the grammars in
the same Python environment used by `entry.sh` (tested on Python 3.12).

```bash
python -m pip install -r requirements-repo.txt
```

The default `agent-repo` mode clones each repository into a local bare Git
cache and reads source blobs at a fixed revision. Supply an HTTPS repository
URL in `repo_url`, a GitHub `owner/project` in `project`, or an existing
absolute local Git directory in `repo_url`. Use a repository-relative
`target_file` or `file_name`. For ReposVul pre-fix samples, `commit_id`
denotes the fixing commit, so the reader selects its first parent. Use
`parent_commit_id` or `snapshot_sha` to pin the exact revision directly.

OpenClaw requests `find_callers`, `find_callees`, `list_symbols` and
`open_file` through the Python runner. The index covers C, C++, Java and
Python source files, excluding common dependency and build directories and
files over `--max-file-bytes`. Results match the terminal symbol name within
a language family and include candidate paths and line numbers. Overloads
and same-name methods can yield multiple candidates. Aliased imports,
indirect calls and dynamic dispatch can yield incomplete results.

Use `--repo-cache` to choose the Git cache directory, `--repo-turns` to set
the maximum inference turns per sample (default 10), and
`--agent-max-related-files` to set the number of additional source files
the model can open per sample (default 8). To run the target-window protocol,
use `./entry.sh evidence --evidence-protocol main5-compatible`.

The default workflow proceeds as follows.

1. `openclaw_evidence.py` asks OpenClaw to select target risk regions and
   cite two to eight evidence spans. It extracts each snippet from lines
   shown to the model at the resolved commit.
2. The same OpenClaw response supplies `Control Dependence`, `Data Dependence`,
   and `Control Flow` edges. The runner returns invalid graph responses to
   the model for correction within the turn budget. A valid graph connects
   all retained evidence nodes when edge directions are ignored.
3. Evidence identifiers are normalized, while the OpenClaw edges are validated
   against the retained node set.
4. `build_dataset.py` merges the resulting caches with the supplied fixed
   split template and writes `EVIDENCE_OUTPUT`.
5. `generate_jev_roles.py` reads that output and generates the role cache.
   Set `ROLE_MODE=learned` or `JEV_CACHE_ONLY=1` to skip this step.

The generated dataset records the resolved commit and requested tool calls
under `generation.repository_context`, plus the file and line range on each
evidence node.

Prediction Export
-----------------

Export per-sample predictions from a trained checkpoint:

```bash
python code/pipelines/export_predictions.py \
  --data data/reposvul.jsonl \
  --checkpoint experiments/checkpoints/main/<run>_from_stage1epoch<selected>_stage2_counterfactual_strict_softmax_best.pt \
  --output experiments/predictions/<run>.jsonl \
  --splits test
```

Jev is the default and reads `roles.json` next to the dataset unless
`--roles` is specified. Use `--role-mode learned` for learned roles.
To evaluate the archived project checkpoint, use the command below.

```bash
python code/pipelines/export_predictions.py --data data/reposvul.jsonl \
  --role-mode jev --roles data/roles.json --splits test \
  --checkpoint cve2026/checkpoint/reposvul_stage2.pt \
  --output experiments/predictions/project.jsonl
```

The test F1-scores reported in the paper are:

| Method | F1 |
|---|---:|
| Devign | 0.390 |
| Plain LLM | 0.402 |
| ReAct | 0.443 |
| LineVul | 0.456 |
| VulnLLM-R | 0.457 |
| LLMxCPG | 0.465 |
| OpenClaw | 0.469 |
| Dep-Aug LLM | 0.472 |
| StagedVulBERT | 0.476 |
| Codex | 0.496 |
| MAVUL | 0.597 |
| Ours | 0.786 |

Released CVE
------------------------

`cve2026/pre-fix/` and `cve2026/post-fix/` contain targets, evidence, and
edges for the released CVE set. These files are separate from the
ReposVul train/validation/test protocol.

Reproducibility Notes
---------------------

- Keep the supplied split assignments fixed for formal evaluation.
- Record the GPU configuration, dependency versions, and provider
  configuration for any regenerated evidence corpus.
- Evidence generation is label-blind. Grounding, normalization, and graph
  construction artifacts should be retained alongside regenerated outputs.
