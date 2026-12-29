"""P6: tables for geometry, topology and the weight edit, and the rollback and replication record.

Reads the JSON summaries written by geometry.py, topology.py and edit.py and writes
  outputs/P6/p6_tables[_dev].md     every number that the P6 text quotes
  outputs/P6/replication[_dev].md   rollback evidence and the replication with a fresh seed
Run from the project root:
  ./run.sh python src/p6/report.py --split dev
  ./run.sh python src/p6/report.py --split test     (after the test runs of the three scripts)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from p5 import data  # noqa: E402

OUT = data.ROOT / "outputs" / "P6"


def load(name: str, sfx: str) -> dict:
    return json.loads((OUT / f"{name}{sfx}.json").read_text(encoding="utf-8"))


def iv(v) -> str:
    return f"[{v[0]:.4g}, {v[1]:.4g}]"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("dev", "test"), required=True)
    args = ap.parse_args()
    data.check((args.split,))
    sfx = "" if args.split == "test" else "_dev"
    G, T, E = load("geometry_summary", sfx), load("topology_summary", sfx), load("edit_summary", sfx)
    S = json.loads((OUT / "edit_selection.json").read_text(encoding="utf-8"))
    GR = json.loads((OUT / "edit_gradient.json").read_text(encoding="utf-8"))
    L = [f"# P6 tables ({args.split} split)", "", "Written by `src/p6/report.py` from the summary files of `geometry.py`, `topology.py` and `edit.py`.", ""]

    # ---- geometry
    v, c = G["variance explained by number of components"], G["counts"]
    L += ["## Geometry", "", f"PCA fitted on {c['training states']} training states ({c['training traces']} runs); {c['held-out traces']} held-out runs.", "",
          "| Components | " + " | ".join(v["training"]) + " |", "|---|" + "---|" * len(v["training"]),
          "| Training variance explained | " + " | ".join(f"{x:.3f}" for x in v["training"].values()) + " |",
          "| Held-out variance explained | " + " | ".join(f"{x:.3f}" for x in v["held-out"].values()) + " |", ""]
    r = G["median projected over original distance to final state, by components then loop"]
    loops = list(next(iter(r.values())))
    L += ["Distance to the run's final state: median of projected over original, by loop.", "",
          "| Components | " + " | ".join(f"loop {t}" for t in loops) + " |", "|---|" + "---|" * len(loops)]
    L += [f"| {k} | " + " | ".join(f"{x:.3f}" for x in row.values()) + " |" for k, row in r.items()]
    d0 = G["median original distance to final state by loop"]
    L += ["| median original distance | " + " | ".join(f"{d0[t]:.3g}" for t in loops) + " |", ""]
    sp, sq = G["spearman of original and projected distance to final state"], G["spearman of original and projected distances between prompts at loop 32"]
    L += ["Rank correlation between original and projected distance to the final state: " + ", ".join(f"{k} components {x:.3f}" for k, x in sp.items())
          + ". Between prompts at loop 32: " + ", ".join(f"{k} components {x:.3f}" for k, x in sq.items()) + ".", ""]
    ch = G["state changes"]
    L += ["State changes, loops 9 to 32, first 10 singular directions per seed. Overlap between seeds: "
          + ", ".join(f"{k}: {x:.3f}" for k, x in ch["overlap between seeds"].items())
          + f". With random subspaces: mean {ch['overlap of seed 11 subspace with random subspaces']['mean']:.4f}, largest {ch['overlap of seed 11 subspace with random subspaces']['maximum']:.4f}. "
          f"Share of held-out change captured: {ch['share of held-out change energy in the training seed 11 subspace']:.3f} (random subspace {ch['share of held-out change energy in a random subspace (mean)']:.4f}). "
          f"Overlap with the first 10 principal components: {ch['overlap of seed 11 subspace with the first 10 principal components']:.3f}.", ""]
    pc = G["predictive check"]
    L += [f"Predictive check: error of the experiment-A state forecast {pc['mean absolute error of state']:.5f}, with 10 PCA coordinates {pc['mean absolute error of state plus pcs']:.5f}; "
          f"reduction {pc['error reduction from pcs (positive means they help)']:.5f}, interval {iv(pc['95 percent interval of the reduction'])}, {pc['label']}. Penalties {pc['chosen penalties']}."
          + (f" {pc['note']}" if "note" in pc else ""), ""]

    # ---- topology
    cal, n = T["calibration"], T["counts"]
    L += ["## Topology", "", f"{n['traces']} runs: {n['settling']} settling, {n['non_settling']} non-settling. The statistic is the largest persistence of a loop, in units of the cloud's diameter.", "",
          "| Calibration cloud | Largest loop | Expected |", "|---|---|---|"]
    L += [f"| {k} | {x['max_h1']:.4f} | {x['expected']} |" for k, x in cal.items()]
    L += ["", "| Runs | Window | n | Standing out (above all 20 null clouds) | Share | Interval | By chance | Median largest loop | Largest | Median of null clouds | Expectation of 7.10 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, window in (("main_null", "all 64 loops"), ("late_window_null_resolved_only", "loops 33 to 64, resolved windows only"), ("late_window_null", "loops 33 to 64, all windows")):
        for grp, x in T[key].items():
            if x.get("count"):
                # the protocol judges one row only: settling runs, all 64 loops
                judged = x["expectation_no_loop_beyond_null"] if (key, grp) == ("main_null", "settling") else "not judged"
                L.append(f"| {grp.replace('_', '-')} | {window} | {x['count']} | {x['n_exceeding_all_null_clouds']} | {x['share_exceeding_all_null_clouds']:.3f} | {iv(x['share_ci95_over_families'])} | "
                         f"{x['share_expected_by_chance']:.3f} | {x['median_max_h1']:.4g} | {x['largest_max_h1']:.4f} | {x['median_null_max_h1']:.4f} | {judged} |")
    L += ["", f"Late windows above the half-precision resolution rule: {T['late_window_resolved_counts']}.", "",
          "| Variant | Runs | Median largest loop | 95th percentile | Largest |", "|---|---|---|---|---|"]
    for variant, groups in T["variants_max_h1"].items():
        for grp, x in groups.items():
            if x["count"]:
                L.append(f"| {variant} | {grp.replace('_', '-')} ({x['count']}) | {x['median']:.4g} | {x['p95']:.4g} | {x['max']:.4g} |")
    lr = T["late_ratio"]["late_ratio_2"]
    L += ["", "Direct check, `|H_64 - H_62| / |H_64 - H_63|` (near 0 for a period-2 alternation; from half-precision states, so unreliable for runs whose last steps are below their rounding): "
          + "; ".join(f"{g.replace('_', '-')}: median {x['median']:.3f}, {x['n_below_0.5']} of {x['count']} below 0.5" for g, x in lr.items() if x.get("count")) + ".", ""]

    al = T["alternation"]
    L += ["Back-and-forth index (mean cosine between successive steps over the last eight loops; -1 means the state alternates between two places), for runs whose last step is above the rounding of the saved states: "
          + "; ".join(f"{g.replace('_', '-')}: {x['with_resolved_steps']} of {x['count']} runs resolved, median index "
                      + (f"{x['median_index_resolved']:.3f}" if x["median_index_resolved"] is not None else "n/a")
                      + f", {x['n_alternating_resolved']} below {x['flag']}" for g, x in al.items() if isinstance(x, dict) and x["count"])
          + f". Expectation \"most non-settling runs alternate\": {al['expectation_non_settling_runs_alternate']}.", ""]

    # ---- edit
    fc, cond = E["frozen_criteria"], E["conditions"]
    L += ["## Weight edit", "",
          f"Subspace {E['subspace']}; relative size rho = {E['rho']} (adapter norm {E['adapter_norm']:.4f}, edit norm {E['edit_norms']['targeted']:.5f}). "
          f"Share of the training gradient's norm inside the subspace: {GR['share_of_gradient_norm_in_subspace']:.3f} (random subspace {GR['share_in_random_subspace']:.3f}). "
          f"Size chosen by: {S['decided_by']}.", "",
          "| Condition | Top-1 accuracy at depth 32 (unedited) | Change | Interval | NLL change at depth 32 | Interval | Control loss change (nats per token) | Interval | log10 amplification change at depth 32 | Interval |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for name, x in cond.items():
        a, nl, ct = x["ioi_top_correct_depth32"], x["ioi_nll_depth32"], x["control_loss_change_depth32"]
        am = x.get("log10_amplification_change_depth32")
        L.append(f"| {name} | {a['edited']:.4f} ({a['base']:.4f}) | {a['difference']:.4f} | {iv(a['ci95'])} | {nl['difference']:.4f} | {iv(nl['ci95'])} | {ct['difference']:.5f} | {iv(ct['ci95'])} | "
                 + (f"{am['difference']:.4f} | {iv(am['ci95'])} |" if am else "n/a | n/a |"))
    for key, name in (("targeted_vs_random", "Targeted minus random"), ("targeted_vs_random_subspace_gradient", "Targeted minus random-subspace gradient step")):
        a, ct = E[key]["ioi_top_correct_depth32"], E[key]["control_loss_change_depth32"]
        L.append(f"| {name} | | {a['difference']:.4f} | {iv(a['ci95'])} | {E[key]['ioi_nll_depth32']['difference']:.4f} | {iv(E[key]['ioi_nll_depth32']['ci95'])} | {ct['difference']:.5f} | {iv(ct['ci95'])} | | |")
    t = cond["targeted"]
    L += ["", "Targeted edit at other depths: " + "; ".join(
              f"depth {d}: top-1 {t[f'ioi_top_correct_depth{d}']['difference']:+.4f} {iv(t[f'ioi_top_correct_depth{d}']['ci95'])}, two-candidate {t[f'ioi_pair_correct_depth{d}']['difference']:+.4f}, "
              f"NLL {t[f'ioi_nll_depth{d}']['difference']:+.4f} {iv(t[f'ioi_nll_depth{d}']['ci95'])}" for d in (8, 16, 32)) + ".", "",
          f"Frozen criteria: target met: {fc['target_met']}; preservation met: {fc['preservation_met']}; beats the random edit: {fc['beats_random']}; "
          f"beats the random-subspace gradient step: {fc['beats_random_subspace_gradient']}; selective improvement: {fc['selective_improvement']}; "
          f"attributed to the selected subspace: {fc['attributed_to_selected_subspace']}.", ""]
    (OUT / f"p6_tables{sfx}.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    # ---- rollback and replication
    R = ["# Rollback and replication of the weight edit" + ("" if args.split == "test" else " (development rehearsal)"), "",
         "Written by `src/p6/report.py`.", "", "## Rollback", ""]
    rb = E["rollback"]
    R += [f"- Adapter hash before the edits: `{rb['adapter_sha256_before']}`.",
          f"- Adapter hash after all edits were removed: `{rb['adapter_sha256_after_all_edits']}`. Restored bit for bit: {rb['weights_restored_bit_for_bit']}.",
          f"- Unedited rows recomputed in the same process after the edits ({rb['baseline_rows_recomputed']} rows): largest margin difference {rb['largest_margin_difference_after_rollback']}, largest NLL difference {rb['largest_nll_difference_after_rollback']}."]
    f = OUT / f"edit_rollback{sfx}.json"
    if f.is_file():
        x = json.loads(f.read_text(encoding="utf-8"))
        R += [f"- Fresh process, checkpoint loaded from disk: adapter hash `{x['adapter_sha256_fresh_process']}`; {x['rows_compared']} of {x['expected_rows']} stored unedited rows recomputed; "
              f"largest margin difference {x['largest_margin_difference']}, largest NLL difference {x['largest_nll_difference']}. Identical: {x['identical']}."]
    else:
        R += ["- Fresh-process check: not run yet."]
    R += ["", "## Replication with a fresh initial-state seed", ""]
    f = OUT / f"edit_replication{sfx}.json"
    if f.is_file():
        x = json.loads(f.read_text(encoding="utf-8"))
        a, nl, ct = x["targeted"]["ioi_top_correct_depth32"], x["targeted"]["ioi_nll_depth32"], x["targeted"]["control_loss_change_depth32"]
        a0, ct0 = cond["targeted"]["ioi_top_correct_depth32"], cond["targeted"]["control_loss_change_depth32"]
        R += [f"Seed {x['seed']} for the prompts and for the control sentences ({x['note']}).", "",
              "| Run | Top-1 accuracy change at depth 32 | Interval | Control loss change | Interval | Target met | Preservation met |", "|---|---|---|---|---|---|---|",
              f"| main (seeds 11, 23, 47) | {a0['difference']:.4f} | {iv(a0['ci95'])} | {ct0['difference']:.5f} | {iv(ct0['ci95'])} | {x['main_run_verdicts']['target_met']} | {x['main_run_verdicts']['preservation_met']} |",
              f"| replication (seed {x['seed']}) | {a['difference']:.4f} | {iv(a['ci95'])} | {ct['difference']:.5f} | {iv(ct['ci95'])} | {x['verdicts']['target_met']} | {x['verdicts']['preservation_met']} |", "",
              f"NLL change of the correct name at depth 32 in the replication: {nl['difference']:.4f}, interval {iv(nl['ci95'])}. Replicated ({x['definition']}): {x['replicated']}."]
    else:
        R += ["Not run yet."]
    (OUT / f"replication{sfx}.md").write_text("\n".join(R) + "\n", encoding="utf-8")
    print("\n".join(L + [""] + R))


if __name__ == "__main__":
    main()
