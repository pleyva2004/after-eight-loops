# P4 protocol: data, readouts and the analysis lock

This file fixes, before any held-out outcome has been seen, what will be measured in P5 and P6 and how it will be judged. Anything done differently later is marked exploratory in the results.

## 1. Terms

- **Loop.** One pass through the model's recurrent block. **Depth** is the number of loops applied. `H_t` is the state after `t` loops.
- **Adapter.** The linear map applied at the start of every loop to the state and the embedded input together.
- **Last position.** The final token of the prompt, where the model predicts the next token.
- **Logit.** The model's score for one possible next token. `z_target` and `z_other` are the logits of the two names in a prompt.
- **Margin.** `z_target − z_other`. Positive means the model prefers the correct name of the two.
- **NLL.** Negative log likelihood of the correct name over the whole vocabulary, in nats. Lower is better.
- **Two-candidate accuracy.** Share of rows with a positive margin. **Top-1 accuracy.** Share of rows whose highest-scoring token in the whole vocabulary is the correct name.
- **Step.** Relative state change in loop `t`: `d_t = |H_t − H_{t−1}| / |H_{t−1}|`. `step` uses the whole prefix (every position). `step_last` uses the last position only. `|·|` of a state or a matrix is the root of the sum of its squared entries (the Frobenius norm).
- **Family.** One sentence template. Each family has five pairs of prompts.
- **Split.** Families are divided into training (20), development (8) and test (12). The test families are the held-out data.
- **Ridge regression.** Least-squares fitting with a **penalty** that shrinks the coefficients toward zero. A very large penalty leaves only the mean.
- **Jacobian.** The matrix that maps a small change of the state before a loop to the change after it. Its **singular values** are the stretch factors over one loop. Its **eigenvalues** decide what repeated application does: sizes below 1 mean small changes die out.
- **Persistence.** In the topology analysis, how long a loop-shaped feature of a point cloud survives as the linking distance grows.

## 2. Prompt set (locked)

- **Task.** Indirect object identification. "When Laura and Thomas went to the store, Laura gave a drink to" should continue with " Thomas". Changing the second "Laura" to "Thomas" makes the answer " Laura". The two prompts form a **matched pair**: they differ in one word and have swapped answers.
- **Size.** 40 families × 5 pairs × 2 prompts = 400 prompts (`prompts.jsonl`). Built by `src/p4/build_prompts.py` from `src/p4/families.py`.
- **Counterbalancing.** In every pair one prompt repeats the first-mentioned name and the other repeats the second. So the correct answer is the first-mentioned name in exactly half of the prompts of every split. Each of the 80 names is used in 5 pairs, as target and as other equally often. A female name comes first in 100 pairs and a male name in 100.
- **Tokenizer checks** (`validation.txt`, 12 checks, all pass). Each name is a single token with its leading space, also in context. The repeated name appears twice and the target once. The two prompts of a pair have the same number of tokens (14 to 28, plus the begin-of-text token).
- **Split.** By whole family, random with seed 227. Both prompts of a pair and all seeds stay together. Train: F02 F04 F05 F10 F11 F13 F14 F15 F17 F18 F19 F20 F21 F25 F30 F31 F32 F34 F37 F39. Development: F01 F08 F12 F23 F28 F33 F36 F40. Test: F03 F06 F07 F09 F16 F22 F24 F26 F27 F29 F35 F38.
- **What is held out.** Template families. Names are shared across splits (77 of the 80 names occur in more than one split), so a result on the test families is about new sentence frames, not new names.
- **Manual inspection.** The lead read one prompt of every one of the 200 pairs (`all_pairs.md`) before any model output existed. One filler word was changed for number agreement ("binoculars" to "lantern"). No family was removed. Kept although less clean: frames whose last word is "for" (F36, F38) or "with" (F37); frames where the transfer verb is less typical (F12, F27, F29, F31, F39, F40); two pairs with similar names (P082 Carl/Carol, P195 Andrea/Andrew).
- **Pilot prompts.** The eight P3 pilot prompts and their four names are not in this set (checked by `src/p3_pilot.py`).

## 3. Collection (done before this lock; outcomes of test rows not viewed)

- **Model.** `tomg-group-umd/huginn-0125` at revision `bb6621b65e90b6a4b9b29ef88dc83866d450470c`, single precision, Apple GPU, as verified in P3.
- **Runs.** Every prompt with three initial states (seeds 11, 23, 47), to depth 64. One batch is one pair × three seeds.
- **Initial states.** The initial state depends only on the seed and the number of tokens. Both prompts of a pair therefore start from the same state for a given seed, and so do any two prompts of equal length, in any split.
- **Recorded after every loop** (`loops.csv`, 76,800 rows): the two logits, NLL, entropy of the next-token distribution, top token, `step` and `step_last`.
- **Required table** (`readouts.csv`, 6,000 rows): depths 4, 8, 16, 32, 64 with the fields `family,pair,prompt,split,seed,depth,logit_target,logit_other,nll,step`.
- **Feature table** (`features.csv`, 1,200 rows): entropy and absolute margin at depth 8, `step` and `step_last` for loops 5 to 8.
- **States.** The last-position state after every loop, half precision, outside the project (`collection.json` gives the place; `state_manifest.csv` the hashes). Half precision cannot resolve the smallest late changes of a run; analyses that need those use the single-precision steps in `loops.csv`.
- **Command.** `./run.sh python src/p4/collect.py`. It prints counts only, never an outcome.

**Readout identity.** For two candidates, `tanh((z_target − z_other)/2) = 2·p − 1`, where `p` is the probability of the target in a softmax over the two logits. The collection script checks this on all 76,800 rows with its own softmax. The result is in `collection_log.txt`. This bounded preference is an observation. Whether it follows a scalar recurrence is tested in experiment A (secondary analysis).

**How held-out outcomes stay unseen.**

- Every analysis script reads the outcome tables and the saved states through `src/p5/data.py`. That loader refuses test rows, test states and the held-out control sentences until `outputs/P5/selection.json` exists. Prompt texts and labels are not outcomes and are not guarded.
- `src/p5/freeze.py` writes that file once, after all choices below are made, with the hashes of the evaluation scripts and inputs. It refuses to overwrite it.
- After the freeze the loader logs any hashed file that has changed (`outputs/P5/changes_after_freeze.txt`). Results from a changed script count as exploratory.
- The guard prevents accidents. It is a convention, not a lock: a script that read the CSV files directly would get around it. No analysis script does. The collection script and `tools/progress.py` read all rows for structure checks and print no outcome.
- The completeness checks in section 5 use counts and validity tests only.

## 4. Control sentences

- **Source.** WikiText-2 (raw), Hugging Face dataset `Salesforce/wikitext` at revision `b08601e04326c79dfdd32d625aee71d232d685c3`. Text from Wikipedia; the dataset's tags give the licence as CC BY-SA 3.0 and GFDL.
- **Held-out set.** 100 sentences from its test split (`controls.jsonl`). Used for every preservation check in P5 and P6, and for nothing else.
- **Selection set.** 100 sentences from its validation split (`controls_dev.jsonl`). Used while choosing the edit size and in development runs.
- **Rule** (`src/p4/build_controls.py`). A paragraph is a non-blank line that is not a heading. Its sentences are split at " . ". A sentence qualifies if, after the dataset's spacing marks are undone, it starts with a capital letter, ends with a full stop, is plain ASCII, has no quotation mark and no unknown-word mark, contains none of the 80 names as a whole word, and has at least 24 tokens. From the paragraphs with a qualifying sentence, 100 are drawn at random and one qualifying sentence is drawn from each (Python's generator seeded with the text `227-test` or `227-validation`).
- **Item.** The first 24 tokens: 16 prefix tokens and 8 continuation tokens. **Loss** of an item = mean NLL of its 8 continuation tokens, each given all tokens before it. The same prefixes, continuations and depths are used in every condition.

## 5. Completeness checks (no outcomes inspected)

From `collection_log.txt`, written by the collection script. These are counts and validity tests over all rows, including the test rows. No outcome value was printed.

| Check | Result |
|---|---|
| Rows in `readouts.csv` | 6,000 of 6,000 expected; 6,000 distinct (prompt, seed, depth) |
| Rows per split | train 3,000, development 1,200, test 1,800 |
| Rows per seed | 2,000 each for 11, 23, 47 |
| Rows per depth | 1,200 each for 4, 8, 16, 32, 64 |
| Values | all finite; every NLL and every step is at least 0 |
| `loops.csv` | 76,800 of 76,800 rows; its rows at the five depths equal `readouts.csv` exactly |
| `features.csv`, states | 1,200 feature rows; 200 state files, 0.81 GB |
| Readout identity | largest error of `tanh((z_target − z_other)/2) − (2p − 1)` over all 76,800 rows: `3.3 × 10⁻¹⁶` |
| Time | 200 pairs in 2,620 s on the Apple GPU |

`python3 tools/progress.py` repeats the structural checks (splits, five pairs per family, two prompts per pair, seeds, depths, finite values) when the phase is sealed. An independent verifier recomputed the dataset checks, the tokenizer checks, the identity and, with the model, 90 training rows using its own code (`outputs/P4/reviews/`).

## 6. First look at training and development rows

Made with `src/p4/overview.py` and the selection mode of `src/p5/exp_a_forecast.py`, which load training and development rows only. Full tables: `train_dev_overview.md`. No test row was loaded. What it showed, and what was decided because of it:

- **The two-name choice is solved early.** Two-candidate accuracy is 1.000 from loop 6 on, in all 600 training rows and all 240 development rows. Nothing changes between depth 8 and 32 by this measure.
- **Top-1 accuracy is lower** and not at its ceiling: training 0.930 at depth 8 and 0.910 at depth 32; development 0.975 and 0.988. When the model is wrong, its top token is neither name but some other continuation.
- **More loops after 8 do little on average.** `Y` (defined in 7.2) has mean −0.056 nats in training (standard deviation 0.447) and 0.001 in development (0.217). About half of the rows improve and half get worse. The question is whether one can tell which.
- **Most runs slow down steadily.** The median step falls from about 0.19 at loop 8 to `2 × 10⁻³` at loop 32 and `3 × 10⁻⁵` at loop 64, shrinking by a factor of 0.78 to 0.90 per loop.
- **Not every run does.** In 71 of the 840 training and development rows the step at loop 64 is larger than at loop 48, and the largest step at loop 64 is 0.046. These rows cluster in a few families (F19, F15, F32, F14, F25, F33). In 70 of the 71 the state alternates between two places from one loop to the next: successive steps point in opposite directions.
- **Decision 1: penalty grid.** The grid first ended at 1000. The development error of the state features was smallest at that end, so the grid was extended to `10⁶` before the lock. A very large penalty lets a model drop features that do not help on development rows.
- **Decision 2: the state features get their own penalty.** With one penalty for all twelve features, the development rows chose `10⁶`, which removes the margin and entropy as well. The comparison "state against confidence" would then really compare the training mean with the confidence model. So the primary predictor keeps the confidence model as fitted and gives the ten state features a separate penalty (7.2). The one-penalty version is kept as a sensitivity analysis.
- **Decision 3: a smallest effect of interest.** A difference in forecast error below 0.005 nats (about 3% of the development error of the training mean, 0.154) is treated as no practical difference (7.1).
- **Decision 4: a second horizon.** Because little changes after loop 8, the same comparison is also made from loop 4, where answers are still changing (secondary).
- **Decision 5: the edit's target.** Two-candidate accuracy cannot improve, so the edit's target is top-1 accuracy at depth 32.
- **Decision 6: settling is measured.** A working definition of settling is fixed in 7.9. Experiment C gets a second set of runs chosen by rule from the two ends of it (7.4), and the topology analysis gets a late window (7.7).
- **Decision 7: the edit-size grid.** A dry run on two development pairs showed that an edit of relative size 0.001 already raises the control loss above the limit, and sizes of 0.01 and more wreck the predictions. The grid was moved to smaller sizes (7.8).
- **Decision 8: the single-precision floor.** In a dry run a perturbation of size `10⁻³` had shrunk to about `5 × 10⁻⁶` of the state's length by depth 32, where rounding in single precision matters. The comparison with the linear prediction is therefore judged at size `10⁻²`, and at size `10⁻³` only at depth 16 (7.4).
- **Decision 9: where the eigenvalue is read.** In one non-settling development run the leading eigenvalue of the whole-prefix Jacobian was −0.995 at depth 32 and 0.920 at depth 48. The rule of 7.4 therefore uses the larger of the two, and the eigenvalues of two loops taken together are computed as well.
- **Decision 10: where the late motion sits.** The development run of experiment C gave the two prompts of a non-settling pair the same leading eigenvalue (−0.995187 at depth 32) although the prompts differ. The reason is structural. Attention is causal, so a position's state after a loop depends only on itself and on earlier positions; the whole-prefix Jacobian is block triangular in position and its eigenvalues are those of the per-position blocks. The shared eigenvalue belongs to a position in the part that the two prompts have in common. A per-position record of the late steps was therefore added (7.12). On development rows it shows the alternation starting at one token and reaching the positions after it: in 6 of the 7 non-settling runs every later position is unsettled too, and in the seventh the later positions alternate with slowly shrinking steps. 12 of 240 runs (4 prompts, all three seeds each, family F33) hold a position on a sustained alternation, the same position in every seed.
- **Not decided from the data:** the outcome `Y`, the features of the predictors, the perturbation sizes, the patch depth and the control sets were fixed before any model output was looked at.

## 7. Analysis lock

### 7.1 Rules for everything

- **Unit.** One prompt with one seed. Test set: 120 prompts × 3 seeds = 360 rows.
- **Uncertainty.** 95% percentile intervals from 2,000 bootstrap resamples of whole test families (12 families, generator seed 227). All rows of a drawn family stay together, so pairs and seeds are kept intact. For the control sentences, 2,000 resamples of sentences.
- **Limit of these intervals.** With only 12 families, percentile intervals tend to be too narrow. For the primary result the 12 per-family differences and the range of the estimate when each family is left out in turn are reported as well.
- **Verdict words** for a difference where positive means better: **supported** if the interval lies above 0, **unfavorable** if it lies below 0, **uncertain** otherwise. "Uncertain" is not evidence of no effect.
- **Verdict words for forecast errors (7.2, 7.6).** With the smallest effect of interest `δ = 0.005` nats: **no practical difference** if the whole interval lies between `−δ` and `δ`; **supported** if the interval lies above 0 and the estimate is at least `δ`; **unfavorable** if the interval lies below 0 and the estimate is at most `−δ`; **uncertain** otherwise.
- **One primary result.** The comparison in 7.2. Everything else is secondary and is reported whatever its sign. No correction for multiple comparisons is applied to secondary results; they are not used to claim success.
- **Same layout.** Outputs differ by about `7 × 10⁻⁵` logits between batch layouts (P3). Conditions that are compared are therefore run in the same batch, or, where the weights differ (7.8), in batches of the same layout.
- **Selection.** Every remaining choice (ridge penalties, patch subspace, edit size) is made on training and development rows by the rules below, recorded by `src/p5/freeze.py`, and then not changed.
- **Random controls** are single seeded draws unless stated. This is a limitation.
- **A null result is a result.** No analysis is repeated with different settings to obtain a better-looking outcome.

### 7.2 Experiment A: forecast (primary)

- **Outcome.** `Y = NLL(depth 8) − NLL(depth 32)` for each row. Positive means 24 more loops helped.
- **Predictors**, all from information at loop 8, none using the label:
  1. **mean**: the training mean of `Y`.
  2. **conf**: ridge regression on the absolute margin `|z_target − z_other|` and the entropy at depth 8.
  3. **state**: conf exactly as fitted, plus a second ridge model of conf's training residuals on ten state features: `log10 step_t` and `log10 step_last_t` for `t = 5, 6, 7, 8`, and the trend `step_8/step_7` and `step_last_8/step_last_7`. The state block has its own penalty.
- **Fitting.** Steps are floored at `10⁻¹²` before logarithms and ratios are taken (a step of exactly 0 would break them; none occurs in training or development rows). Features standardised with training means and standard deviations (population form; a constant feature is left unscaled). The intercept is not penalised. Each penalty comes from {`10⁻³`, `10⁻²`, …, `10⁶`} (ten values): the value with the smallest mean absolute error on development rows, ties to the larger penalty. The penalty of conf is chosen first, then the penalty of the state block with conf fixed. Models are fit on training rows only.
- **Primary endpoint.** `MAE(conf) − MAE(state)` on the 360 test rows, with its family-bootstrap interval and the verdict word of 7.1 for forecast errors. Positive means the state features improved the forecast.
- **If development rows choose the largest penalty for the state block,** its coefficients are negligible and state is almost the same forecast as conf. That is itself the answer from the development data: no contribution was selected. The test difference is then reported to confirm it, and the largest difference between the two forecasts on any test row is reported.
- **Sensitivity 1: joint.** One ridge model on all twelve features with a single penalty, against conf. If its penalty is the largest of the grid it is close to the training mean; its result is then read together with `MAE(mean) − MAE(conf)`.
- **Sensitivity 2: state at a fixed penalty.** The state block with penalty 100, whatever the development rows prefer, against conf. This shows what the state features do when they are made to count.
- **Also reported.** MAE of every predictor; `MAE(mean) − MAE(conf)`; `MAE(mean) − MAE(state)`; the distribution of `Y`; the split audit (no family in two splits); per-family differences and leave-one-family-out ranges.
- **By depth.** Two-candidate accuracy, top-1 accuracy and mean NLL at depths 4, 8, 16, 32, 64, with intervals. From depth 8 to 32: answers corrected, regressed, unchanged right and unchanged wrong, for both kinds of accuracy, with counts. Where a count is 0 the bootstrap interval is [0, 0]; the one-sided 95% binomial upper bound is then given too, with the warning that rows within a family are not independent.
- **Secondary: forecast from loop 4.** The same predictors with every feature taken four loops earlier (margin and entropy at depth 4, steps of loops 1 to 4, trend `step_4/step_3`), predicting `NLL(depth 4) − NLL(depth 32)`. Its penalties are chosen separately by the same rule.
- **Secondary: scalar tanh update.** With `m_t = tanh((z_target − z_other)/2)`, fit `m_{t+1} = tanh(w·m_t + b)` by least squares (SciPy `least_squares`, default settings, start `w = 1`, `b = 0`) to all training transitions `t → t+1` for `8 ≤ t < 32`, pooled. On test families compare its absolute error with persistence (`m_{t+1} = m_t`), for one loop (transitions pooled) and for the 24-loop forecast of `m_32` from `m_8`. The plain verdict words of 7.1 apply here, without `δ`.
- **Script.** `src/p5/exp_a_forecast.py`.

### 7.3 Experiment B: do perturbations persist?

- **Prompts.** For each test family the two lowest-numbered pairs, both prompts: 24 pairs, 48 prompts, all three seeds (144 runs).
- **Perturbation.** At depth 8 the last-position state `h` is replaced by `h + ε·|h|·u`. `u` is a random unit vector (three per run, generator seed `1000000·k + 100·(prompt number) + seed` for `k = 1, 2, 3`). Sizes `ε = 10⁻³, 10⁻², 10⁻¹`. The loop then runs to depth 32. That gives 144 × 3 × 3 = 1,296 perturbed runs.
- **Sham.** Each batch holds the unperturbed run twice. One copy is the reference. The other is the sham: its distance from the reference shows the noise floor.
- **Measures.** Recorded at depth 8 (right after the perturbation), 16 and 32, and at every loop in a second table: realised size after casting to single precision; relative distance from the reference at the last position; **amplification** = distance / realised size; whether the two-candidate preference changed sign (**flip**); whether the top token changed; the largest change of any logit. A size that rounds to zero is a failed dose and is reported as such.
- **Summary** at depths 16 and 32. Geometric mean amplification by size with family-bootstrap intervals. **Recovery** = share of perturbed runs with amplification below 1. Flips with their denominators.
- **Check.** The perturbation must not reach earlier positions (largest difference there must be 0), because attention only looks backward.
- **Script.** `src/p5/exp_b_perturb.py`.

### 7.4 Experiment C: the local derivative

- **Prompts.** The lowest-numbered prompt of the lowest-numbered pair of each test family (12 prompts), seed 11. All are in experiment B.
- **Object.** `J_t`: the Jacobian of one loop at `H_t` with the input fixed. **last** block: with respect to the last-position state (5280 × 5280). **full** block: with respect to the whole prefix state. Products `J v` and `Jᵀ u` by reverse-mode differentiation; no matrix is formed.
- **Largest singular value** of `J_8`, `J_16`, `J_32`, both blocks: power iteration on `JᵀJ`, at most 60 iterations, stop when the value changes by less than `10⁻⁴` (relative) twice in a row. Start vectors are random with generator seeds `1000 + prompt number` (last block and products) and `2000 + prompt number` (full block). Reported: iterations, the residual `|Jᵀu − σv|/σ` and whether it converged.
- **Validation.** `|J v|` against a central finite difference (`ε = 10⁻³` of the state's length) at depths 8 and 16, for the top singular direction and the three directions of experiment B. Calibration of the same code on the 2-D maps of P2 and on a 300 × 300 matrix (`src/p5/exp_c_calibrate.py`, `outputs/P5/jacobian_calibration.csv`).
- **Products along the path.** Largest singular value of `J_15⋯J_8` and of `J_31⋯J_8` (last block; at most 25 iterations, tolerance `10⁻³`).
- **Eigenvalues.** The three eigenvalues of largest size of `J_8`, `J_16`, `J_32`, both blocks, by Arnoldi iteration (ARPACK, tolerance `10⁻³`, 24 basis vectors, at most 300 restarts, start vector from generator seed 0), each with the residual `|J v − λv|/|λ|`. All three are saved; the tables use the largest.
- **Predicted against observed growth.** For the three directions of experiment B: `|J_{t−1}⋯J_8 u|` at every loop, in the same relative units as B's amplification. Compared with the observed amplification at depths 16 and 32 for each size: the geometric mean of observed/predicted and the rank correlation over the 36 prompt-direction cases. Observed growth counts as **close to the linear prediction** if that geometric mean lies between 0.8 and 1.25. This is judged at size `10⁻²` (both depths) and at size `10⁻³` at depth 16; size `10⁻³` at depth 32 is reported but lies at the single-precision floor (section 6).
- **Convergence rate.** The largest eigenvalue size of `J_32` (full block) against the median of the 31 ratios of successive steps in loops 33 to 64, for the same prompts.
- **Second set: the two ends of settling.** Among test runs with seed 11, the four with the largest and the four with the smallest ratio `step(64)/step(48)` (whole prefix), chosen by the script. For these eight: largest singular value and leading eigenvalues of `J_32` and `J_48`, both blocks, and the leading eigenvalues of two loops taken together (`J_33 J_32` and `J_49 J_48`, full block), which is the right object if the state alternates between two places. A leading eigenvalue size counts as **near or above 1** if it is at least 0.98. **Prediction:** take the larger of the leading eigenvalue sizes of `J_32` and `J_48` (full block). For the non-settling runs among the eight (ratio at least 1) it is near or above 1; for the settling runs it is below 0.98. Reported: in how many of the eight this holds. If the eigenvalue routine did not converge for a run, its value is used only if it is already at least 0.98; otherwise that run counts as unknown and is reported.
- **Reading.** A singular value above 1 shows that some small change can grow in one loop. It does not show that changes grow in the long run; that is what the eigenvalues and the products are for. Because attention is causal, the full block is block triangular in position: its eigenvalues are those of the per-position blocks, the last block being one of them. A leading eigenvalue of the full block can therefore belong to an earlier position, and two prompts that share a beginning can share it.
- **Precision.** Single precision on the Apple GPU. **Script.** `src/p5/exp_c_jacobian.py`.

### 7.5 Experiment D: a targeted patch

- **Intervention.** At depth 8, in the original prompt's last-position state `h`, the coordinates inside a subspace `U` are replaced by those of the donor's state: `h → h − U Uᵀ h + U Uᵀ h_donor`. The **donor** is the other prompt of the pair with the same seed. The loop then continues to depth 32 with the original prompt as input.
- **Candidate subspaces**, from training pairs only (300 state differences between the two prompts of a pair at depth 8, same seed, each taken as the prompt whose repeated name is the second-mentioned one minus the prompt whose repeated name is the first-mentioned one): `dm1`, the mean difference (one direction), and `pcaK`, the first `K` right singular vectors of the matrix of differences (not centred), `K` = 1, 2, 4, 8, 16, 32, 64.
- **Effect** of a condition at a depth: total shift of the margin toward the donor's margin, divided by the total gap between the donor's and the original's margins. 0 means no change; 1 means the donor's behaviour. The ratio of totals assumes the gaps share a sign; the share of rows with a negative gap is reported.
- **Selection rule** (development pairs, seed 11): the candidate with the largest effect at depth 32. If no candidate reaches 0.05 there, the largest effect at depth 16; failing that, at depth 8. Candidates within 0.01 of the best count as tied and the smaller dimension wins (`dm1` before `pca1`). The record states which depth decided and the interval of the chosen effect over development families. If that interval includes 0 the record says **no site found**; the candidate is evaluated anyway.
- **Conditions on test pairs** (60 pairs × 3 seeds, both prompts as original), all in one batch:
  - unchanged;
  - self-patch (the prompt as its own donor);
  - **target**: the selected subspace once at depth 8;
  - **random**: a random subspace of the same dimension (seed 4242);
  - **random, same length**: the donor difference projected onto that random subspace, enlarged to the length of the move made by the target patch;
  - **full**: the whole last-position state replaced once;
  - **sustained**: the selected subspace again after every loop from 8 to 32, each time with the donor's state at that loop.
- **Measures** at depths 8, 16, 32: effect with interval; two-candidate and top-1 accuracy for the original's correct name; share of rows preferring the donor's answer among rows whose unchanged run preferred the correct name; NLL of the original target.
- **Main D comparisons** at depth 32, each with interval and verdict word: target minus random, and target minus random of the same length.
- **Fading.** A one-time patch **fades** if its effect at depth 32 is below 10% of its effect at depth 8, and **persists** if it is at least 50%. This is judged only if the effect at depth 8 is at least 0.05.
- **Unrelated loss.** The same patches applied to the 100 control sentences (seed 11) at the last prefix position. Donors are the first 100 test prompts in order of their IDs, with their states at depth 8 (and at each later loop for the sustained patch). Change in loss at depths 16 and 32 against the unchanged run, with a paired interval.
- **What it can show.** The patch changes the last position only. The earlier positions keep the original prompt and are read again at every loop. So if a patch fades, that shows the state at depth 8 does not by itself fix the later answer. It does not show that the patched information is absent or unused.
- **Estimands.** D is a donor swap only. No correction of wrong answers is attempted at the level of states. The weight edit of 7.8 is the correction attempt and is judged separately.
- **Script.** `src/p5/exp_d_patch.py`.

### 7.6 P6 geometry

- **PCA.** Fit on training states only (all 64 loops of the 600 training runs, centred on the training mean), 50 components. Report the share of variance explained in training and in held-out states. Project held-out paths.
- **Original-space check.** The distance of each held-out state to its run's final state, in the original space and in the first 2, 10 and 50 components: ratio by loop, and rank correlation for 2 and 10 components. Pairwise distances between prompts at depth 32 (seed 11): rank correlation for 2, 10 and 50 components.
- **SVD of state changes.** Unit-length changes `H_t − H_{t−1}` for loops 9 to 32, training runs, per seed: first 10 singular directions. Overlap between seeds (`|AᵀB|²/10`), against 20 random 10-dimensional subspaces, and the share of held-out change captured.
- **Predictive check (kept apart from the pictures).** The first 10 PCA coordinates of the depth-8 state are added to predictor **state** of 7.2 as a third block with its own penalty (same grid and rule). Reported: the change in test MAE with interval and the verdict word of 7.1 for forecast errors. The penalty of this block is computed inside the script from training and development rows; it is not copied into the freeze record, but the script is hashed there.
- **Script.** `src/p6/geometry.py`.

### 7.7 P6 topology

- **Cloud.** The 64 last-position states of one run. Euclidean distance in the original space, divided by the cloud's diameter. Vietoris–Rips persistent homology in dimensions 0 and 1 (ripser).
- **Statistic.** The largest persistence of a one-dimensional feature (a loop), in diameter units.
- **Calibration.** A noisy circle (a loop must be found), a contracting path and a contracting spiral (no real loop), and a period-4 orbit of the P2 map.
- **Null.** For each run, 20 Gaussian clouds of 64 points with the run's mean and covariance. A permutation of the same points would not change the distances, so it is not used.
- **Standing out.** A run stands out if its statistic exceeds that of all 20 of its null clouds. For a run that is just another draw from its null this happens with probability 1/21 (4.8%). The share of runs standing out is compared with that figure.
- **Runs.** All 360 test runs. Reported by seed, and separately for settling and non-settling runs (7.9, from the single-precision steps).
- **Robustness.** Every second loop only; loops 9 to 64 only; distances divided by the median instead of the diameter; the first 10 training PCA coordinates instead of the original space.
- **Late window.** Loops 33 to 64 only (32 points), with its own diameter and its own null. A run that keeps circling after the early transient would show a loop here even if the transient hides it in the full cloud. The saved states are in half precision. The result for the late window is the one restricted to windows whose diameter is at least 10 times the rounding scale of those states; the number of windows that fail this is reported, and the figures for all windows are given beside it. The expectation in 7.10 refers to the full cloud.
- **Direct check.** The ratio `|H_64 − H_62| / |H_64 − H_63|`, which is near 0 for a period-2 alternation. A loop-shaped feature cannot detect a period of 2, because two places make no loop.
- **Back-and-forth index.** The mean cosine between successive steps `H_t − H_{t−1}` over the last eight loops. It is −1 when the state alternates between two places and +1 when it keeps moving one way. A run counts as **alternating** if the index is below −0.8. The index is used only for runs whose last step is at least 3 times the rounding scale of the saved states. **Prediction** (from training and development rows, where 70 of 71 non-settling runs alternate): most non-settling test runs alternate. Met if at least 80% of the non-settling test runs with resolved steps are alternating; contradicted if fewer than 50% are.
- **What it can show.** Whether these finite sets of 64 points contain a loop that Gaussian clouds of the same shape do not. It cannot show anything about states that were not sampled.
- **Script.** `src/p6/topology.py`.

### 7.8 P6 weight edit

- **Site.** The adapter (5280 × 10560). The stored checkpoint is never changed. The edit is a matrix added in memory and removed afterwards.
- **Targeted edit.** `dW = −c·U Uᵀ G`. `G` is the gradient, with respect to the adapter, of the mean NLL of the correct name at depth 32 over the 200 training prompts (seed 11). `U` is the subspace selected in experiment D. `c` rescales the step so that `|dW| = ρ·|W|`. So it is one projected and rescaled gradient step.
- **In what sense it is localized.** It changes one matrix by a matrix of low rank whose output lies inside `U`. It still acts on every input at every loop.
- **Size.** `ρ` from {`2 × 10⁻⁵`, `5 × 10⁻⁵`, `10⁻⁴`, `2 × 10⁻⁴`, `5 × 10⁻⁴`, `10⁻³`, `2 × 10⁻³`}. Rule: among sizes that raise the loss on the selection set of control sentences (seed 11, depth 32) by at most 0.005 nats per token, the one with the highest top-1 accuracy at depth 32 on the development prompts (all three seeds); ties by lower NLL. If no size meets the limit, the smallest size is evaluated as the fallback.
- **Controls.** Unedited; sham (`dW = 0` through the same code); **random**: one random matrix of the same rank and norm, `Q Z` with `Q` a random subspace (seed 9092) and `Z` a matrix of standard normal coefficients (seed 9091); **random subspace**: the same projected gradient step through a random subspace of the same dimension (seed 9090).
- **Target criterion.** Top-1 accuracy at depth 32 on the 360 test rows. Edited minus unedited, judged by the lower end of the family-bootstrap interval: it must be above 0. Two-candidate accuracy is not used because it is already 1.000 in training and development rows (section 6).
- **Preservation criterion.** Loss on the 100 held-out control sentences at depth 32 rises by at most **0.01 nats per token**, judged by the upper end of the paired 95% interval.
- **Claim rule.** "Selective improvement" is claimed only if both criteria are met and targeted minus random also has an interval above 0 (so that a random change of the same size does not do as well). It is attributed to the selected subspace only if targeted minus random-subspace has an interval above 0 too. Otherwise the result is reported as it is.
- **Also measured.** NLL and both accuracies at depths 8, 16, 32; the change in perturbation amplification (experiment B's prompts, seed 11, size `10⁻²`) at depths 16 and 32, as a difference of `log10` amplification.
- **Rollback.** After the edits the adapter must equal the original bit for bit (hash before and after), and the unedited rows must be reproduced with difference 0. A fresh process then loads the checkpoint and must reproduce the same rows.
- **Replication.** The unedited, random and targeted conditions again with a new initial-state seed (71) for the test prompts and for the control sentences. **Replicated** means both criteria come out the same way as in the main run. Rollback and replication are rehearsed on development data first (`--split dev`).
- **Script.** `src/p6/edit.py`. The saved gradient is hashed in `outputs/P6/edit_gradient.json`.

### 7.9 Settling

- **Working definition.** For each run, `r = step(64)/step(48)` with whole-prefix steps from `loops.csv`. **Settling** if `r < 1`, **non-settling** otherwise. It says only that the step at loop 64 is smaller than at loop 48. It does not prove convergence.
- **Reported on test rows.** The share of non-settling runs with a family-bootstrap interval; counts by family and by seed; the step at loop 64; `|NLL(64) − NLL(32)|` and the outcome `Y` for the two groups (descriptive, with intervals for the differences; bootstrap resamples in which one group is empty are left out and counted).
- **Use.** Settling status is known only at loop 64. It is not a feature of any forecast in 7.2.
- **Script.** `src/p5/summarize.py`.

### 7.10 What is expected, and what would contradict it

Written before any test outcome was seen. These are predictions, not results. The thresholds are constants in `src/p5/summarize.py` and, for the topology and alternation rows, in `src/p6/topology.py`. An outcome that falls between the last two columns is reported as **undecided**. An expectation whose precondition fails (too few runs, or an effect at depth 8 below 0.05 for D) is reported as **not testable**.

| Experiment | Expectation | Counts as met | Counts as contradicted |
|---|---|---|---|
| A | None. If the development rows select no state contribution (largest penalty), "no practical difference" follows almost by construction; the informative results are then the fixed-penalty sensitivity analysis and the forecast from loop 4. | | |
| B | Small perturbations shrink by depth 32, as in a contracting map. They may grow first. | Size `10⁻³`, depth 32: interval of the geometric mean amplification below 1. | That interval above 1. |
| C, growth | For small sizes, observed growth is close to the linear prediction. | Geometric mean of observed/predicted between 0.8 and 1.25 for size `10⁻²` at depths 16 and 32 and for size `10⁻³` at depth 16. | Outside that range in any of the three. |
| C, settling | Leading eigenvalue size near or above 1 for non-settling runs and below it for settling runs. | The rule of 7.4 holds in at least 7 of the 8 runs. | It can hold in at most 4, even if every unknown run is counted as holding. Anything else: undecided. |
| D | A one-time patch fades, because the input is re-read at every loop. | Target patch: effect at depth 32 below 10% of its effect at depth 8. | At least 50% (not judged if the effect at depth 8 is below 0.05). |
| Topology | Settling runs show no loop beyond the null. | The family-bootstrap interval of the share of settling runs standing out includes 4.8% or lies below it. | That interval lies entirely above 4.8%. |
| Alternation | Most non-settling runs alternate between two places. | At least 80% of the non-settling test runs with resolved steps have a back-and-forth index below −0.8. | Fewer than 50%. |
| Positions (7.12) | None. Descriptive. | | |
| Edit | None. | Either outcome is reported. | |

### 7.11 Two stages of the lock

- **Stage 1, this file (P4).** The outcome, predictors, splits, metrics, control conditions, perturbation sizes, geometry and topology settings, the rules for every remaining selection, and the criteria are fixed here. All analysis scripts named above exist and were run from start to end on development data before this file was sealed (`outputs/P5/*_dev.*`, `outputs/P6/*_dev.*`). Two code reviews followed the first development runs (`outputs/P5/reviews/00_prefreeze_code_review_*`), and their fixes touched seven scripts. Afterwards the following were run again in full with the final scripts: the experiment A selection and evaluation, experiment C, the patch selection (identical result), the edit-size selection (the same size was selected), the edit's rollback and replication, geometry and topology (identical output), the position record and the summary. Two full development runs predate the fixes and were not repeated in full: the patch evaluation (its script changed only in the tie-break of the selection) and the edit evaluation (its script changed in the comparison used by the rollback check). Both were run again on two development pairs (files ending in `_smoke`). The edit's gradient record also predates the fixes; the part of the script that computes it was not changed, and the edit-size record now stores the hash of the gradient it used. The script of experiment B was not changed. Limited runs (`--limit`) exist for development rehearsals only: no limited run will be made on test rows.
- **Stage 2, `src/p5/freeze.py` (start of P5).** The remaining values are produced by the rules above from training and development rows: the ridge penalties (`outputs/P5/a_selection.json`), the patch subspace (`outputs/P5/d_selection.json`) and the edit size (`outputs/P6/edit_selection.json`, with the gradient record). `freeze.py` copies them into `outputs/P5/selection.json` with the hashes of the scripts and inputs. Only then can a script load test rows.

### 7.12 Where the late motion sits (descriptive)

- **Why.** Settling (7.9) and the back-and-forth index (7.7) describe a run by one number. Because of the block-triangular structure noted in 7.4, a single position that does not settle can keep driving the positions after it, and earlier positions cannot feel it. This record says which position that is.
- **Runs.** All 360 test runs, recomputed in the batch layout of the collection (one pair × three seeds). No logits are computed. The whole-prefix steps at loops 48 and 64 must reproduce those in `loops.csv` (relative difference at most `10⁻³`, or the script stops).
- **Per position.** The relative step of that position's state at loops 48 and 64, their ratio, the back-and-forth index of 7.7 computed for that position from the steps of the last eight loops in single precision, and the position's share of the squared whole-prefix step at loop 64.
- **At rest.** A position whose step at loop 64 is below `10⁻⁵` counts as at rest. Rounding alone leaves steps of up to about `4 × 10⁻⁶` on development runs.
- **Unsettled position.** Step at loop 64 at least `10⁻⁵` and not smaller than at loop 48. For each non-settling run (7.9): the first unsettled position, its token, whether it lies before the pair's first different token, the largest step of any earlier position, the share of the step carried from it on, and how many later positions are unsettled.
- **Sustained alternation.** A position above the floor with back-and-forth index below −0.8 whose step at loop 64 is at least 0.9 of its step at loop 48. Reported: the number of runs that hold such a position, how many of them are non-settling by 7.9, whether all three seeds of a prompt show it, and whether the first such position is the same across seeds.
- **Implementation check.** The two prompts of a pair, with the same seed, must agree at every position before their first different token. What is compared is the step at loop 64; the largest relative difference is reported.
- **No expectation is judged.** The counts are reported as they come out.
- **Script.** `src/p6/positions.py`. Writes `outputs/P6/positions.csv`, `positions_summary.json`, `positions.md`.

## 8. Files and commands

| File | Made by |
|---|---|
| `prompts.jsonl`, `validation.txt`, `all_pairs.md`, `sample_for_review.md`, `name_tokens.jsonl` | `./run.sh python src/p4/build_prompts.py` |
| `controls.jsonl`, `controls_dev.jsonl`, `controls_log.txt` | `./run.sh python src/p4/build_controls.py` |
| `readouts.csv`, `loops.csv`, `features.csv`, `state_manifest.csv`, `collection.json`, `collection_log.txt` | `./run.sh python src/p4/collect.py` |
| `train_dev_overview.md` | `./run.sh python src/p4/overview.py` |
