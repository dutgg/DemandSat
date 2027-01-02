# DemandSat

Reference implementation and curated result artifacts for **DemandSat:
Quality-Constrained Physical Design for Semantic Query Processing with Shared
MoE Models**.

DemandSat compresses shared Mixture-of-Experts (MoE) backbones for multiple
semantic query operators without retraining. It (1) builds per-query demand
profiles from label-free calibration prompts, (2) selects shared experts with a
demand-saturation objective under fixed per-layer quotas, (3) chooses a profile
and pruning footprint with calibration/dev rules, and (4) exports a physically
pruned checkpoint whose routing decisions match the logical-mask evaluation.

This repository is self-contained for CPU verification: all datasets needed
to rebuild the splits, the core implementation, command-line entry points,
unit tests, curated paper artifacts, figure assets, and model configuration
references are bundled. Model weights are **not** bundled (download them from
their official publishers and point the toolkit at them). The GPU pipeline,
including all main-table method implementations and physical export, is
runnable with those weights; vLLM serving measurements and a few auxiliary
analyses are provided as curated artifacts only. See
[`docs/REPRODUCTION_SCOPE.md`](docs/REPRODUCTION_SCOPE.md) for the complete
item-by-item matrix.

## Contents

| Path | Description |
| --- | --- |
| `src/demandsat/` | Installable Python package: data, prompts, calibration collection, profiles, allocator, baselines, evaluation, metrics, export, CLI |
| `data/` | Bundled DeepMatcher, SemBench medical, mixed calibration, SemBench calibration data, and split manifest |
| `paper_artifacts/` | Curated JSON/CSV result artifacts, figure assets (`figures/`), serving summaries (`serving/`), and model config references (`model_configs/`) |
| `docs/` | Protocol, dataset, reproducibility, reproduction-scope, and paper-to-artifact mapping documentation |
| `tests/` | CPU-only unit tests (`pytest`) |
| `examples/` | CPU allocator demo and figure-regeneration scripts |
| `CITATION.cff`, `LICENSE` | Citation metadata and Apache-2.0 license |

## Installation

Python 3.10 or newer is required.

```bash
# CPU-only analysis, mask construction, artifact verification, and tests
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Add optional plotting support for figure regeneration
pip install -e ".[dev,plot]"

# Add GPU dependencies for collection, evaluation, and checkpoint export
pip install -e ".[gpu,dev]"
```

Alternatively: `pip install -r requirements.txt`.

Installation provides the `demandsat` command (equivalently, `python -m demandsat`).

The GPU workflow was developed with PyTorch (`torch>=2.1`), Transformers
(`transformers>=5.8`), `safetensors`, `accelerate`, and
`huggingface-hub`. The CPU workflow only needs NumPy (plus pytest for tests).

## Quick start (CPU only, no model weights)

```bash
# 1. Validate bundled datasets and refresh data/splits/manifest.json
demandsat prepare

# 2. Run the unit tests
python -m pytest -q

# 3. Verify curated paper artifacts and print headline tables
demandsat verify

# 4. Run the small deterministic allocator demo
python examples/toy_allocator_demo.py

# 5. Optionally regenerate the bundled method/latency figure assets
python examples/plot_query_goodput.py
python examples/plot_method_schematic.py
```

`demandsat verify` prints the 12-row main table and the 18-setting Auto-3
aggregate from the curated artifacts. If you do not install the package,
prefix commands with `PYTHONPATH=src`.

## Models and weights

The paper uses three MoE backbones:

| Model key | Layers | Routed experts/layer | Top-k | Paper removal ratios | Kept experts/layer |
| --- | ---: | ---: | ---: | --- | --- |
| `Qwen3-30B-A3B` | 48 | 128 | 8 | 0.5, 0.625, 0.75 | 64, 48, 32 |
| `Qwen3.6-35B-A3B` | 40 | 256 | 8 | 0.75, 0.8125, 0.875 | 64, 48, 32 |
| `GLM-4.7-Flash` | 47 (46 MoE + dense layer 0) | 64 | 4 | 0.5, 0.625, 0.75 | 32, 24, 16 |

`ratio` is always the **removal fraction**, and
`n_keep = max(top_k, round(E * (1 - ratio)))`.

Reference Hugging Face configuration files for the three backbones are
bundled under `paper_artifacts/model_configs/`; they are metadata references,
not weights.

Set model locations with environment variables:

```bash
export MODEL_ROOT=/path/to/model/checkpoints
# Defaults are $MODEL_ROOT/Qwen3-30B-A3B, $MODEL_ROOT/Qwen3.6-35B-A3B,
# and $MODEL_ROOT/GLM-4.7-Flash. Override individually if needed:
export DEMANDSAT_MODEL_PATH_QWEN3_30B_A3B=/data/Qwen3-30B-A3B
export DEMANDSAT_MODEL_PATH_QWEN3_6_35B_A3B=/data/Qwen3.6-35B-A3B
export DEMANDSAT_MODEL_PATH_GLM_4_7_FLASH=/data/GLM-4.7-Flash
```

Optional path overrides: `DEMANDSAT_DATA_DIR` and `DEMANDSAT_RESULTS_DIR`
(default `data/` and `runs/`).

## End-to-end workflow (GPU)

The complete commands, expected outputs, and per-model examples are in
[`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md). A compact overview:

```bash
# Semantic Join on Qwen3-30B-A3B: full calibration + extended profiles
demandsat collect --model Qwen3-30B-A3B \
  --sources dm_dblp_scholar,dm_abt_buy,dm_walmart_amazon \
  --device cuda:0 --extended
# Official EASY-EP 25-longest-prompt calibration subset
demandsat collect --model Qwen3-30B-A3B \
  --sources dm_dblp_scholar,dm_abt_buy,dm_walmart_amazon \
  --device cuda:0 --calibration-variant official_n25_s42
demandsat build-masks --model Qwen3-30B-A3B --workload join \
  --ratios 0.5,0.625,0.75 \
  --methods ds_v0,ds_v1,ds_v2,reap,reap_linear,reap_saturation,razor,premoe,easy,easy_official,avg_gate,ean
demandsat evaluate --model Qwen3-30B-A3B --task join --split test \
  --full --out runs/Qwen3-30B-A3B/eval/join_test_full.json
demandsat evaluate --model Qwen3-30B-A3B --task join --split test \
  --mask runs/Qwen3-30B-A3B/masks/mask_r0.5_ds_v0_join.json \
  --out runs/Qwen3-30B-A3B/eval/join_test_ds_v0_r0.5.json
demandsat summary \
  --full runs/Qwen3-30B-A3B/eval/join_test_full.json \
  --method DemandSat=runs/Qwen3-30B-A3B/eval/join_test_ds_v0_r0.5.json \
  --out runs/Qwen3-30B-A3B/eval/join_test_summary.json
```

Then select the profile/footprint on calibration/dev and export a checkpoint:

```bash
demandsat profile-select --full-cal ... --candidate routing=... \
  --candidate output=... --candidate hybrid=...
demandsat footprint-select --full-dev ... --candidate r0.5=... \
  --candidate r0.625=... --candidate r0.75=... --gamma 0.95 ...
demandsat export --model Qwen3-30B-A3B \
  --mask runs/Qwen3-30B-A3B/masks/mask_r0.5_ds_v0_join.json \
  --output exports/Qwen3-30B-A3B-r0.5 --mode safe_remap
```

## What is reproducible in this release

Two layers are provided, and they are intentionally separated:

1. **Runnable toolkit (CPU + GPU with external weights).** Rebuild data splits,
   collect calibration routing/statistics on GPU (including RAZOR refill
   saliency, PreMoE PEU, and the official EASY-EP 25-longest-prompt subset),
   construct DemandSat and all paper baselines/ablations, run logical-mask
   evaluation, compute paired-bootstrap summaries, apply the calibration
   profile / dev-footprint selection rules, and physically export checkpoints.
   Implemented methods: DemandSat V0/V1/V2/V3 (`ds_v0`..`ds_v3`), profile-alpha
   grid (`ds_a000`..`ds_a100`), linear/static-reweighted ablations (`lin_*`,
   `sta_*`), family-balanced statistics baselines (`frequency`, `avg_gate`,
   `ean`, matched-512 `easy`, official 25-shot `easy_official`, canonical
   `reap`, `razor`, `premoe`), matched-REAP factorial arms (`reap_linear`,
   `reap_saturation`), generic-calibration baselines (`cal_gate`, `cal_ortho2`,
   `cal_ortho2w2`), and `round_robin`.
2. **Curated paper artifacts and assets (CPU only).** `paper_artifacts/`
   contains the locked JSON/CSV result tables, figure assets, serving
   summaries, and model configuration references behind the active manuscript.
   They support CPU-only inspection, plotting, and re-derivation of the
   reported tables without a GPU or model weights. See
   [`docs/PAPER_MAP.md`](docs/PAPER_MAP.md) and
   [`docs/REPRODUCTION_SCOPE.md`](docs/REPRODUCTION_SCOPE.md).

Not included or not independently re-runnable from this repository:

- **Model weights.** Download the three official checkpoints; bundled configs
  are under `paper_artifacts/model_configs/`.
- **vLLM serving harness and raw serving logs.** The paper's serving runs used
  vLLM 0.18.0 on 8×96-GiB PPU-ZW810E GPUs; the harness, raw logs, and
  multi-run launcher are not bundled. Exact aggregated serving summaries are
  bundled under `paper_artifacts/serving/`, and `fig:latency` can be regenerated
  from them. Re-measuring latency/throughput requires re-implementing the
  serving harness and matching hardware.
- **GPU-scale raw outputs and checkpoints.** Per-token routing shards, full
  evaluation JSONs, exported safetensors, and raw logs are reproducible with
  the toolkit but are not shipped.
- **External equivalence dataset.** The GSM8K 32-sample/4,040-token check behind
  the 35B export-equivalence claim is not bundled; download GSM8K separately.
  The exact published NLL/agreement values are preserved in
  `paper_artifacts/summary.json`.
- **Auxiliary analysis drivers.** A few analyses (slot-exchange recovery,
  completion after saturation, non-uniform quality scenarios, quality-feedback
  subset sweeps, calibration-menu validation, design-overhead timing) are
  preserved as curated artifacts without standalone batch scripts.

The item-by-item table/figure status is in
[`docs/REPRODUCTION_SCOPE.md`](docs/REPRODUCTION_SCOPE.md).

## Documentation

- [`docs/REPRODUCTION_SCOPE.md`](docs/REPRODUCTION_SCOPE.md) — per-table/figure
  reproduction status, included data/assets, external weights/serving, and
  exact exclusions.
- [`docs/PROTOCOL.md`](docs/PROTOCOL.md) — data splits, prompts, profiles,
  allocator, baselines, evaluation/grading, bootstrap, and export modes.
- [`docs/DATA.md`](docs/DATA.md) — bundled datasets, counts, splits, hashes,
  asset inventory, and licensing/provenance notes.
- [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) — step-by-step commands
  for join/filter, official/extended collection, profile/footprint selection,
  evaluation, export, and figure regeneration.
- [`docs/PAPER_MAP.md`](docs/PAPER_MAP.md) — table/figure to artifact/field
  mapping, exact numbers, and caveats.

## Data, artifacts, and security

- The bundled calibration and evaluation files contain no private user data;
  preprocessing is deterministic and label-free for calibration.
- No model weights, raw token-level generations beyond curated summaries,
  raw serving logs, or internal cluster paths are included.
- Some curated artifact metadata retain historical relative experiment labels
  for provenance; they are not required to use this release. See the caveats
  in `docs/PAPER_MAP.md`.

## License and citation

Code and bundled data/artifacts are released under Apache-2.0 (`LICENSE`). If
you use this repository, please cite the paper via `CITATION.cff`.
