# Replication on other hardware and in double precision

Not part of the pre-registered plan. Written by `src/replication/compare.py` from `outputs/replication/raw/` (made on a rented GPU by `src/replication/replicate.py`, which uses the same loop helpers, batch layout and initial states as the study) and the study's own tables. "Study" below means the runs on the Apple GPU in single precision that all results of the paper come from.

## Run `f32`: float32 on NVIDIA A100-SXM4-80GB

200 pairs (1200 runs, split `all`), 703 s; torch 2.14.1+cu130, transformers 4.53.3, CUDA 13.0; peak GPU memory 14.37 GB; TF32 products off. In single precision the same test gives 0.0e+00 and 0.0e+00: such a change is below the resolution.

| Depth | Largest logit difference | Median | Largest NLL difference | Top token agrees | Preference between the two names agrees | Mean NLL here | Mean NLL, study | Median relative difference of the step |
|---|---|---|---|---|---|---|---|---|
| 4 | 5.92e-05 | 9.58e-06 | 5.33e-05 | 1200/1200 | 1200/1200 | 1.4942 | 1.4942 | 1.8e-07 |
| 8 | 6.39e-05 | 1.14e-05 | 6.64e-05 | 1200/1200 | 1200/1200 | 0.7062 | 0.7062 | 7.3e-07 |
| 16 | 1.02e-04 | 1.14e-05 | 6.73e-05 | 1200/1200 | 1200/1200 | 0.7676 | 0.7676 | 5.5e-06 |
| 32 | 9.35e-05 | 1.15e-05 | 5.25e-05 | 1200/1200 | 1200/1200 | 0.7681 | 0.7681 | 1.2e-04 |
| 64 | 5.64e-04 | 1.15e-05 | 5.55e-04 | 1200/1200 | 1200/1200 | 0.7649 | 0.7649 | 9.0e-03 |

Benefit `Y = NLL(8) − NLL(32)` over 1200 runs: correlation with the study 1.000000; largest difference 6.75e-05 nats, median 4.85e-06; mean -0.06187 here, -0.06187 in the study.

Experiment A done again from scratch on this run's rows (penalties chosen on its development rows, evaluation on its test rows), next to the same code applied to the study's rows:

| | This run | Study |
|---|---|---|
| Penalties chosen (confidence, state block) | 100, 1e+06 | 100, 1e+06 |
| Error of the training mean, confidence, confidence + state (nats) | 0.30277, 0.28570, 0.28569 | 0.30277, 0.28569, 0.28569 |
| PRIMARY: error(confidence) − error(confidence + state) | 0.000008 [-0.000028, 0.000046] | 0.000008 [-0.000028, 0.000046] |
| error(mean) − error(confidence) | 0.01708 [0.00658, 0.02837] | 0.01708 [0.00658, 0.02837] |

Settling on the 360 test runs (step at loop 64 not smaller than at loop 48): 32 non-settling here, 32 in the study, 32 in both. Only here: none. Only in the study: none. By family here: {'F06': 2, 'F09': 4, 'F24': 6, 'F26': 2, 'F29': 17, 'F35': 1}.

The 32 test runs that are non-settling in the study: 32 are non-settling here too; their whole-prefix back-and-forth index here has quantiles (5%, 50%, 95%) -1.0000, -0.9918, 0.5672.

Per-position late steps, 600 runs compared with the study: runs with a position on a sustained alternation: 48 here, 48 in the study, 48 in both, with the same first position in 48. Only here: none. Only in the study: none.

Positions at rest in the study (step at loop 64 below 1e-5; 8475 positions): their step there has median 3.12e-06 and maximum 1.00e-05; here it has median 2.15e-06 and maximum 1.34e-05 (5% and 95% quantiles 1.92e-07 and 6.89e-06), with median back-and-forth index -0.334 and median ratio of the step at loop 64 to loop 48 of 0.23.

Positions still moving in the study (3807): the step at loop 64 differs by a median of 0.42%; the back-and-forth index differs by a median of 7.81e-04 (largest 2.01e-01).

## Run `f64`: float64 on NVIDIA A100-SXM4-80GB

60 pairs (360 runs, split `test`), 227 s; torch 2.14.1+cu130, transformers 4.53.3, CUDA 13.0; peak GPU memory 28.71 GB; TF32 products off. Double precision throughout: a change of 1e-10 and of 2e-10 in one coordinate changed the next state by 2.251e-11 and 4.502e-11 (ratio 2.000291; 2 for a linear response).

| Depth | Largest logit difference | Median | Largest NLL difference | Top token agrees | Preference between the two names agrees | Mean NLL here | Mean NLL, study | Median relative difference of the step |
|---|---|---|---|---|---|---|---|---|
| 4 | 6.67e-05 | 1.14e-05 | 6.40e-05 | 360/360 | 360/360 | 1.8352 | 1.8352 | 1.6e-07 |
| 8 | 6.29e-05 | 1.33e-05 | 4.45e-05 | 360/360 | 360/360 | 0.7143 | 0.7143 | 6.4e-07 |
| 16 | 6.49e-05 | 1.33e-05 | 5.41e-05 | 360/360 | 360/360 | 0.8225 | 0.8225 | 4.6e-06 |
| 32 | 7.82e-05 | 1.24e-05 | 4.71e-05 | 360/360 | 360/360 | 0.8277 | 0.8277 | 1.3e-04 |
| 64 | 2.78e-04 | 1.34e-05 | 2.74e-04 | 360/360 | 360/360 | 0.8167 | 0.8167 | 1.5e-02 |

Benefit `Y = NLL(8) − NLL(32)` over 360 runs: correlation with the study 1.000000; largest difference 6.49e-05 nats, median 5.06e-06; mean -0.11335 here, -0.11335 in the study.

Settling on the 360 test runs (step at loop 64 not smaller than at loop 48): 32 non-settling here, 32 in the study, 32 in both. Only here: none. Only in the study: none. By family here: {'F06': 2, 'F09': 4, 'F24': 6, 'F26': 2, 'F29': 17, 'F35': 1}.

The 32 test runs that are non-settling in the study: 32 are non-settling here too; their whole-prefix back-and-forth index here has quantiles (5%, 50%, 95%) -1.0000, -0.9917, 0.5679.

Per-position late steps, 360 runs compared with the study: runs with a position on a sustained alternation: 36 here, 36 in the study, 36 in both, with the same first position in 36. Only here: none. Only in the study: none.

Positions at rest in the study (step at loop 64 below 1e-5; 5012 positions): their step there has median 3.05e-06 and maximum 1.00e-05; here it has median 1.44e-07 and maximum 1.01e-05 (5% and 95% quantiles 3.92e-16 and 5.59e-06), with median back-and-forth index 0.500 and median ratio of the step at loop 64 to loop 48 of 0.0232.

Positions still moving in the study (2440): the step at loop 64 differs by a median of 0.39%; the back-and-forth index differs by a median of 8.55e-04 (largest 1.46e-01).

## What double precision changes (float64 against float32 on the same rented machine, held-out runs)

- **The floor was rounding.** 5034 positions are at rest in float32 (step at loop 64 below 1e-5; median 2.08e-06, back-and-forth index -0.34). In float64 the same positions have a median step of 1.45e-07 (5% to 95%: 3.92e-16 to 5.92e-06; 2313 below 1e-7), still shrinking (median ratio of loop 64 to loop 48: 0.023) with index 0.50. So these positions keep contracting, and what single precision showed there was its own rounding.
- **Positions that still move are unchanged.** For the 2418 positions above the floor, the step at loop 64 differs by a median of 0.31% and the index by 5.5e-04.
- **Sustained alternation** (protocol 7.12): 36 runs in float64, 36 in float32, 36 in both, the same first position in 36.
- **The 32 non-settling runs in float64, by their late motion** (whole-prefix back-and-forth index; a description made after seeing the data):

| Late motion | Runs | Families | Median index | Median return after two loops (0 = exact period two) |
|---|---|---|---|---|
| back and forth with a slow turn (-0.999 to -0.8) | 16 | F29 | -0.9892 | 0.133 |
| drifting one way (above 0.8) | 2 | F06 | 0.9961 | 2.069 |
| turning (-0.8 to 0.8) | 2 | F29, F35 | -0.1907 | 1.044 |
| two places (index below -0.999) | 12 | F09, F24, F26 | -1.0000 | 0.004 |

