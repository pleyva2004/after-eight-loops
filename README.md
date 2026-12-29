# After eight loops

**Can a recurrent language model tell when more computation will help?**

Pablo Leyva · New Jersey Institute of Technology · MATH 227 · December 2026

[Read the paper](paper/paper.pdf) · [View the slides](paper/slides.pdf) · [Explore the results](outputs) · [Run the checks](REPRODUCE.md) · [Browse the code](src)

Huginn-0125, a 3.6-billion-parameter language model, can apply the same block of layers repeatedly before predicting a token. At loop 8, should it stop or spend 24 more loops on the same prompt? I tested whether the motion of its hidden states could help answer that question beyond what its output confidence already revealed.

**On 360 held-out runs, adding ten measures of hidden-state motion reduced mean absolute forecast error by just 0.000008 nats.** The entire 95% interval fell inside the range set in advance as too small to matter. The result is specific to this model, task and forecasting method.

![Full-vocabulary accuracy peaked at 91.4% at loop 8 and reached 86.7% at loop 32. Of 360 runs, 11 became correct, 28 became wrong, 301 stayed correct and 20 stayed wrong.](paper/loop-results.png)

## What counts as improvement?

> When Laura and Thomas went to the store, Laura gave a drink to **___**

The target is **Thomas**. For each [prompt](outputs/P4/prompts.jsonl), the forecast target was the drop in negative log likelihood of the correct name, **NLL₈ − NLL₃₂**. A positive value means the model gave the correct name more probability.

That happened in **210 of 360 runs**, even as full-vocabulary top-1 accuracy fell from **329/360 to 312/360**. A name can gain probability without becoming the most likely token. The [depth table](outputs/P5/forecast_by_depth.csv) reports both measures.

## Could the model forecast that gain?

The experiment used 400 prompts from 40 template families. Holding out entire families left 20 for training, 8 for development and 12 for testing. Each test family contributed 10 prompts with three initial states each. The [protocol](outputs/P4/protocol.md) and [frozen choices](outputs/P5/selection.json) document the design before test evaluation.

| Information available at loop 8 | Mean absolute error in nats ↓ |
| --- | ---: |
| Training-set mean gain | 0.302773 |
| Confidence from the two names’ logit gap and output entropy | 0.285694 |
| Confidence plus hidden-state motion over loops 5–8 | 0.285686 |

The [estimated reduction](outputs/P5/forecast_summary.json) was **0.00000843 nats** with a 95% interval of **[−0.00002843, 0.00004582]**, bootstrapped over template families. The threshold for a meaningful difference was 0.005 nats.

An important caveat is that development data selected the strongest regularization available for the motion features. This gave them almost no weight. A separate analysis with a weaker, fixed penalty was inconclusive. Other representations or more difficult tasks could behave differently.

## What happens if we change the model's state?

- **Activation patching.** Among the 357 runs where the clean model preferred the correct name over the other name at loop 32, a single patch at loop 8 reversed **0** preferences by loop 32. Repeating the patch through loop 32 reversed **333**. The patch copied part of the hidden state from a matched prompt with the opposite answer. [Patch code](src/p5/exp_d_patch.py) · [Matched results](outputs/P5/interventions.csv)
- **Weight editing.** A reversible edit raised loop-32 top-1 accuracy from **86.7% to 93.3%**. Projecting the same gradient through a random subspace reached **92.5%**. That control makes it hard to credit the gain to the chosen directions. [Edit code](src/p6/edit.py) · [Results](outputs/P6/edit_summary.json) · [Rollback](outputs/P6/edit_rollback.json)

## Verify the results

From the repository root, run this check with Python 3. It needs no packages, model weights or GPU.

```sh
python3 scripts/verify_results.py
```

It checks the available frozen files, matches prompt and seed pairs, and recomputes the forecast errors, answer changes, patch effects and edit controls. The [reproduction guide](REPRODUCE.md) also covers refitting the regressions and recomputing the bootstrap interval.

Use the [study roadmap](PROJECT_PLAN.md) to follow the experiments from scalar maps to Huginn, the [numbers table](paper/numbers.csv) to trace paper values to their sources, and the [hardware comparison](outputs/replication/replication.md) to inspect numerical sensitivity.

## Contributions

I set the research question, designed the seven phases and their acceptance criteria, specified the supplementary analyses and hardware replication, and directed the work. Claude agents derived the mathematics, wrote and ran the experimental code, and drafted the paper under my direction. Separate sessions from the same model family checked the results. [Appendix J](paper/paper.pdf#page=36) records these roles and their limitations. Codex helped organize this public release and added the lightweight check and chart.
