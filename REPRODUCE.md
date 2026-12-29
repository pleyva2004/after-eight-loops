# Reproducing After eight loops

Use the saved results to check the paper on a laptop. Only the last two sections require model inference. Run commands from the repository root.

## 1. Check the reported numbers with Python 3

```sh
git clone https://github.com/pleyva2004/after-eight-loops.git
cd after-eight-loops
python3 scripts/verify_results.py
```

The [check](scripts/verify_results.py) uses the standard library. It validates the original hashes available in this release, checks family separation, matches prompts by ID and seed, then scores the saved predictions, activation patches and weight edits. It should end with `All point-estimate checks passed.`

| Check | Expected result |
| --- | --- |
| Held-out set | 12 families × 10 prompts × 3 initial states = 360 |
| Lower loss at loop 32 than at loop 8 | 210 runs |
| Confidence MAE and confidence-plus-motion MAE | Both round to 0.2857 nats |
| Wrong → correct and correct → wrong | 11 and 28 runs |
| One-time and sustained patch flips | 0 and 333 of 357 eligible runs |
| Loop-32 top-1 correct, unedited / targeted / random-subspace gradient | 312 / 336 / 333 of 360 |

The [numbers table](paper/numbers.csv) maps paper quantities to source files and fields. The [protocol](outputs/P4/protocol.md) defines the metrics. A paired-name preference and a full-vocabulary top-1 answer use different denominators.

## 2. Refit the forecast and bootstrap interval on CPU

The [second implementation](src/p7/check_primary.py) starts from the readouts and features, fits ridge regressions with the [recorded penalties](outputs/P5/a_selection.json), and resamples entire test families 2,000 times. With [uv](https://docs.astral.sh/uv/), the minimal environment needs just NumPy and pandas.

```sh
uv run --no-project --python 3.12 --with numpy==2.5.5 --with pandas==3.1.2 python src/p7/check_primary.py
```

With NumPy and pandas already installed, use `python3 src/p7/check_primary.py`. The expected reduction is **0.00000843 nats**, with a 95% interval of **[−0.00002843, 0.00004582]**. The last line should say `AGREE` within a tolerance of 1e-6.

**Why a warning appears.** The original [selection record](outputs/P5/selection.json) hashes 31 files. This release includes 29 of them byte for byte. Two files of third-party WikiText-2 sentences, `outputs/P4/controls.jsonl` and `outputs/P4/controls_dev.jsonl`, are generated locally for the weight-edit controls. The original loader logs their absence to an ignored file even when fitting the forecast, which does not read either file. Investigate any other filename in that warning. The first check fails on any additional missing or altered frozen input.

## 3. Rebuild tables from saved data

The executable `run.sh` runs Python 3.12 through `uv run --frozen` using [uv.lock](uv.lock). The first use installs the study dependencies, including PyTorch. The following commands write derived files, so start in a disposable copy.

```sh
copy=$(mktemp -d)
git archive HEAD | tar -x -C "$copy"
cd "$copy"
./run.sh python src/p5/exp_a_forecast.py --mode eval --split test
./run.sh python src/p5/summarize.py --split test
./run.sh python src/p6/report.py --split test
./run.sh python src/replication/compare.py
./run.sh python scripts/plot_results.py
python3 scripts/verify_results.py
```

The hardware comparison reads the [saved A100 tables](outputs/replication/raw) and regenerates the [comparison](outputs/replication/replication.md). The plot reads [accuracy and transitions by depth](outputs/P5/forecast_by_depth.csv). These steps require no checkpoint.

### Dynamical systems and supplementary analyses

Run these commands in the same disposable copy. The two MATLAB steps are optional because the scalar trajectories and continuous-time comparison are included. The original runs used MATLAB R2026a.

```sh
(cd src && matlab -batch "runP1")
./run.sh python src/p2/p2_run.py
./run.sh python src/p2/p2_check_repro.py
./run.sh python src/p5/exp_c_calibrate.py
./run.sh python src/extensions/P1A/run.py
./run.sh python src/extensions/P2A/run.py
matlab -batch "addpath('src/extensions/P2B'), runContinuous"
./run.sh python src/extensions/P5E/run.py
./run.sh python src/extensions/P5F/run.py
```

The [roadmap](PROJECT_PLAN.md) separates the five supplementary analyses from the primary comparison.

## 4. Collect new model runs on Apple Silicon

The original pilot uses macOS-specific APIs and PyTorch MPS on an M4 Pro with 48 GB of unified memory. Allow about 16 GB for the model in memory, 15.7 GB of checkpoint storage and 0.8 GB for cached states, plus dependencies and outputs. A full rerun takes hours. Changing device or precision can affect results.

Return to the original Git checkout and open a fresh shell. The following creates a separate working directory under your home folder. The experiment records paths relative to that folder. Starting with a fresh output directory matters because the freeze step refuses to overwrite an existing selection.

```sh
fresh=$(mktemp -d "$HOME/after-eight-loops.XXXXXX")
git archive HEAD src run.sh PROJECT_PLAN.md pyproject.toml uv.lock outputs/P3/environment.json outputs/P4/protocol.md | tar -x -C "$fresh"
cd "$fresh"
export RECURRENT_CACHE="$fresh/.cache"
mkdir -p outputs/P5 outputs/P6
./run.sh python src/get_model.py
./run.sh python src/replication/verify_weights.py
```

[Huginn-0125](https://huggingface.co/tomg-group-umd/huginn-0125) is pinned to revision `bb6621b65e90b6a4b9b29ef88dc83866d450470c`. The next steps run model-supplied Python code via `trust_remote_code=True`. Check for `HASHES OK` against the original [environment record](outputs/P3/environment.json) before proceeding.

### Pilot and collection

```sh
./run.sh python src/p3_pilot.py
./run.sh python src/p4/build_prompts.py
./run.sh python src/p4/build_controls.py
./run.sh python src/p4/collect.py
./run.sh python src/p4/overview.py
```

The [prompt generator](src/p4/families.py) uses original templates. The split seed is 227 and the state seeds are 11, 23 and 47. The [control builder](src/p4/build_controls.py) downloads the validation and test splits of [WikiText-2 raw](https://huggingface.co/datasets/Salesforce/wikitext) at revision `b08601e04326c79dfdd32d625aee71d232d685c3` under CC BY-SA 3.0 and GFDL. It selects 100 examples per split. Model weights, cached tensors and source text stay local.

### Select on training and development data, then freeze

```sh
./run.sh python src/p5/exp_a_forecast.py --mode select
./run.sh python src/p5/exp_d_patch.py --mode select
./run.sh python src/p6/edit.py --mode gradient
./run.sh python src/p6/edit.py --mode select
./run.sh python src/p5/freeze.py
```

### Evaluate the held-out runs

```sh
./run.sh python src/p5/exp_a_forecast.py --mode eval --split test
./run.sh python src/p5/exp_b_perturb.py --split test
./run.sh python src/p5/exp_c_calibrate.py
./run.sh python src/p5/exp_c_jacobian.py --split test
./run.sh python src/p5/exp_d_patch.py --mode eval --split test
./run.sh python src/p5/summarize.py --split test
./run.sh python src/p6/geometry.py --split test
./run.sh python src/p6/topology.py --split test
./run.sh python src/p6/edit.py --mode eval --split test
./run.sh python src/p6/edit.py --mode rollback --split test
./run.sh python src/p6/edit.py --mode replicate --split test
./run.sh python src/p6/report.py --split test
./run.sh python src/p6/positions.py --split dev
./run.sh python src/p6/positions.py --split test
./run.sh python src/p7/check_primary.py
```

The rollback runs in a new process. The edit replication uses initial-state seed 71. The weight edit is evaluated in memory.

## 5. Optional CUDA replication

Use a separate copy of the published checkout with a CUDA-enabled PyTorch installation. The recorded [single-precision](outputs/replication/raw/f32/meta.json) and [double-precision](outputs/replication/raw/f64/meta.json) environments used an A100 with 80 GB. Budget at least 40 GB of GPU memory for double precision. As above, verify the checkpoint before running the model code.

```sh
python src/get_model.py
python src/replication/verify_weights.py
python src/replication/replicate.py --device cuda --dtype float32 --split all --out new-runs/f32
python src/replication/replicate.py --device cuda --dtype float64 --split test --out new-runs/f64
```

In that disposable copy, move the original `outputs/replication/raw` directory aside, put `new-runs` in its place as `outputs/replication/raw`, then run `python src/replication/compare.py`. The script expects both precision directories. Keep the [original comparison](outputs/replication/replication_summary.json) for reference.

This release includes the finished paper and slides. References in the PDF to manuscript build files and internal review logs describe the original project workspace.
