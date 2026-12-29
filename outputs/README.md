# Results and data

The primary comparison is in [forecast_summary.json](P5/forecast_summary.json) under `state_vs_conf`. The [experimental protocol](P4/protocol.md) gives the decision rule. Use [verify_results.py](../scripts/verify_results.py) to recompute point estimates from the rows.

| Forecast of NLL reduction from loop 8 to 32 | Reduction in MAE vs. confidence alone | 95% interval, nats |
| --- | ---: | ---: |
| Motion features with the penalty selected on development data | +0.00000843 | [−0.00002843, +0.00004582] |
| Motion features with a fixed weaker penalty | −0.01134 | [−0.02950, +0.00954] |

Positive values favor adding motion features. The first interval lies within ±0.005 nats. The second spans meaningful gains and losses. Both intervals use 2,000 resamples of the 12 held-out template families.

## Follow a run through the data

1. Choose a test prompt in [prompts.jsonl](P4/prompts.jsonl). Its `pair` identifies the matched prompt with the other answer. The [split validation](P4/validation.txt) lists the families.
2. Match `prompt` and `seed` in [loops.csv](P4/loops.csv) for all 64 iterations, or [readouts.csv](P4/readouts.csv) for loops 4, 8, 16, 32 and 64. The full collection has 400 prompts × 3 seeds × 64 loops.
3. Join [features.csv](P4/features.csv) to [forecast.csv](P5/forecast.csv) with the same keys. The forecast table has 360 test rows. Compare `y` with `pred_conf` and `pred_state`.
4. Inspect [patches](P5/interventions.csv) by condition and depth. For [edits](P6/edits.csv), filter to `kind=ioi` and use `item` as the prompt ID. Rows with `kind=control` refer to unrelated text.

## Evidence by experiment

| Analysis | Summary | Underlying tables |
| --- | --- | --- |
| Accuracy, target loss and answer changes | [By depth](P5/forecast_by_depth.csv) | [Readouts](P4/readouts.csv) · [Top tokens](P4/loops.csv) |
| Perturbations, Jacobians and patches | [Experiments B–D](P5/findings_numbers.json) | [Perturbations](P5/perturbations.csv) · [Jacobians](P5/jacobians.csv) · [Patch controls](P5/intervention_controls.csv) |
| Late oscillation | [Positions](P6/positions_summary.json) | [Per-token motion](P6/positions.csv) |
| Geometry and topology | [Geometry](P6/geometry_summary.json) · [Topology](P6/topology_summary.json) | [Geometry tables](P6/geometry_tables.csv) · [Persistence](P6/persistence.csv) |
| Weight editing | [Main test](P6/edit_summary.json) · [Rollback](P6/edit_rollback.json) · [Seed 71](P6/edit_replication.json) | [Edits](P6/edits.csv) · [Replication](P6/edits_replication.csv) |
| Hardware and precision | [Apple Silicon and A100 comparison](replication/replication.md) | [A100 single precision](replication/raw/f32) · [A100 double precision](replication/raw/f64) |

For the mathematical examples, pilot, and five supplementary analyses see the [study roadmap](../PROJECT_PLAN.md). For a specific number in the paper, look up its source in [numbers.csv](../paper/numbers.csv).
