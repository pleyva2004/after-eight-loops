# Study design

This roadmap follows the seven phases of *After eight loops*. The [original protocol](outputs/P4/protocol.md) defines the measurements, decision criteria and controls. The [selection record](outputs/P5/selection.json) captures the decisions and file hashes fixed before held-out evaluation. The [reproduction guide](REPRODUCE.md) explains how to run the code.

| Phase | Question | Evidence |
| --- | --- | --- |
| P1 · Scalar dynamics | When do iterates settle or alternate? | [MATLAB entry point](src/runP1.m) · [Trajectories](outputs/P1) |
| P2 · Two-dimensional maps | Can a stable system amplify a perturbation temporarily? | [Python maps](src/p2) · [Spectra and gain](outputs/P2) |
| P3 · Huginn pilot | Does the instrumented loop agree with the model's own forward pass? | [Pilot](src/p3_pilot.py) · [Parity comparisons](outputs/P3/parity.csv) |
| P4 · Data collection | How does the state move over 64 loops? | [Collection code](src/p4) · [Prompts, states manifest and readouts](outputs/P4) |
| P5 · Forecast and interventions | Do motion features improve the forecast? Do perturbations and patches persist? | [Experiments A–D](src/p5) · [Held-out results](outputs/P5) |
| P6 · Geometry and weight edits | Which positions keep moving? How specific is the edit's effect? | [Analyses](src/p6) · [Geometry, edits and rollback](outputs/P6) |
| P7 · Synthesis | Can the main estimate be recovered directly from the rows? | [Independent fit](src/p7/check_primary.py) · [Paper](paper/paper.pdf) · [Slides](paper/slides.pdf) |

## Additional analyses

The [five extensions](src/extensions) cover bifurcations, second-order recurrences, continuous-time dynamics, finite-time growth rates and exploratory compute allocation. Their [tables](outputs/extensions) are separate from the primary test.

The [hardware replication](src/replication) compares the original Apple Silicon run with [NVIDIA A100 runs](outputs/replication) in single and double precision. It checks numerical sensitivity using the same model and task. It does not test generalization to other models or tasks.
