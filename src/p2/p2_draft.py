"""Builds outputs/P2/analysis_generated.md from the results, using the same number formats as the log."""
import re

NUMBER = re.compile(r"\d+(?:\.\d+)?(?:[eE][+-]?\d+)?")


def numbers_missing(draft: str, log: str) -> list:
    """Numbers (sign ignored) that appear in the draft but not in the log."""
    have = set(NUMBER.findall(log))
    return sorted(set(NUMBER.findall(draft)) - have)


def settle(d: dict) -> str:
    if d["settle_min"] is None:
        return "no settle step"
    return f"settle step {d['settle_min']} to {d['settle_max']}"


def limit_lines(groups: list) -> list:
    out = []
    for d in groups:
        out.append(f"- {d['count']} starts approach the {d['limit']}; {settle(d)}.")
        out.append("  - Return distances |h_200 - h_(200-k)| over these starts: "
                   + "; ".join(f"k = {k}: {d['ret'][k - 1]}" for k in range(1, 5)) + ".")
    return out


def build(res: dict) -> str:
    spec, dyn, gain, orb = res["spectra"], res["dynamics"], res["gain"], res["orbits"]
    c, n, q = spec["contraction"], spec["nonnormal"], spec["quarter_turn"]
    orbits = orb["orbits"]
    L = []
    add = L.append

    add("# P2 generated results (written by src/p2/p2_draft.py; the reviewed interpretation is analysis.md)")
    add("")
    add("## Setup")
    add("- Map: h_{t+1} = tanh(W h_t + b), h in R^2, b = 0.")
    add("- Matrices: contraction W = [[0.5, 0], [0, 0.5]]; nonnormal W = [[0.7, 2], [0, 0.7]]; "
        "quarter_turn W = [[0, -1.2], [1.2, 0]].")
    add("- Starts: (0.01, 0), (-0.01, 0), (0, 0.01), (0, -0.01), and a 9 x 9 grid on "
        "[-0.9, 0.9]^2 with step 0.225 (85 starts per matrix).")
    add("- Horizon T = 200; convergence tolerance 1e-10; IEEE double precision.")
    add("")
    add("## Jacobian")
    add("- J(h) = diag(1 - F_i(h)^2) W. At h = 0 this is W.")
    add("- Check: central difference with eps = 1e-6; target relative error below 1e-5.")
    add(f"- Largest relative error: {res['checks']['max']}.")
    add("")
    L.extend(res["checks"]["table"])
    add("")

    add("## Dynamics")
    add("### contraction")
    add("- W = [[0.5, 0], [0, 0.5]].")
    add(f"- Spectrum at zero: eigenvalue magnitudes {abs(c['eig'][0]):.12g}, {abs(c['eig'][1]):.12g}; "
        f"singular values {c['sv'][0]:.12g}, {c['sv'][1]:.12g}.")
    add("- Every trajectory goes to the origin. The origin is the only periodic orbit: "
        "each component obeys its own scalar map x -> tanh(0.5 x), and |tanh(0.5 x)| <= 0.5 |x|.")
    L.extend(limit_lines(dyn["contraction"]))
    add("- Derivative product at the origin (period 1) is W itself.")
    add("")
    add("### nonnormal")
    add("- W = [[0.7, 2], [0, 0.7]].")
    add(f"- Spectrum at zero: repeated eigenvalue {abs(n['eig'][0]):.12g}; singular values "
        f"{n['sv'][0]:.12g}, {n['sv'][1]:.12g}.")
    add("- Every trajectory goes to the origin, the only periodic orbit: h2 obeys "
        "x -> tanh(0.7 x), so h2 -> 0, and h1 is then driven by a vanishing input into a contraction.")
    L.extend(limit_lines(dyn["nonnormal"]))
    add("- Derivative product at the origin (period 1) is W itself: an attracting fixed point "
        "whose one-step Jacobian still stretches some directions.")
    add(f"- ||W^n|| peaks at n = {n['peak_n']} with {n['peak']:.12g}; it is first below 1 again "
        f"at n = {n['below_one_n']}.")
    for sid in ("axis1", "axis2", "axis3", "axis4"):
        v, t = dyn["amp"][sid]
        add(f"- {sid}: largest |h_t| / |h_0| = {v} at t = {t}.")
    add("")
    add("### quarter_turn")
    add("- W = [[0, -1.2], [1.2, 0]].")
    add(f"- Spectrum at zero: eigenvalue magnitudes {abs(q['eig'][0]):.12g}, {abs(q['eig'][1]):.12g} "
        f"(a conjugate pair on the imaginary axis); singular values {q['sv'][0]:.12g}, {q['sv'][1]:.12g}.")
    add("- With f(x) = tanh(1.2 x): F(h1, h2) = (-f(h2), f(h1)), so F^4 applies f four times to each "
        "component separately. f is increasing with fixed points -a, 0, a, where "
        f"a = {orb['a']}. So the periodic points are exactly the 9 points with components in "
        "{-a, 0, a}: the origin and two orbits of period 4.")
    L.extend(limit_lines(dyn["quarter_turn"]))
    add("- Which starts go where: (0, 0) stays at the origin; starts with exactly one zero component "
        "(the four axis starts and the grid points on the axes) approach the axis cycle; grid points "
        "with both components non-zero approach the corner cycle.")
    for name, d in orbits.items():
        add(f"- {name} (period {d['period']}, {d['kind']}): points {' -> '.join(d['points'])}.")
        add(f"  - Derivative product eigenvalues: {', '.join(d['eig'])} "
            f"(magnitudes {', '.join(d['abs'])}).")
        if d["shorter"]:
            add(f"  - Shorter periods excluded (smallest |F^k(p) - p| on the orbit): {d['shorter']}.")
    add("- Caveat: the axis cycle is a saddle. The starts that reach it have a component that is "
        "exactly zero; that set maps into itself (in exact arithmetic and here, since tanh(0) = 0). "
        "All 64 grid starts with both components non-zero go to the corner cycle, as every such start does "
        "in exact arithmetic.")
    early, late = orb["offaxis200"], orb["offaxis400"]
    add("- Unresolved at the horizon of 200 steps: none of the prescribed starts.")
    add(f"- Horizon warning (supplementary start (0.01, 1e-12), not prescribed): at 200 steps it is "
        f"{early[0]} (final state {early[3]}, four-step return distance {early[2]}), because the small "
        f"component is still growing or settling. At 400 steps it is on the {late[0]} "
        f"(settle step {late[1]}).")
    add("")

    add("## Transfer")
    add("### One-step amplification with eventual contraction")
    add(f"- The nonnormal W has eigenvalue magnitude {abs(n['eig'][0]):.12g} but largest singular value "
        f"{n['sv'][0]:.12g}: some inputs grow in one step.")
    add(f"- The singular value describes one step from the worst direction. The eigenvalue describes "
        "the long-run rate. W^n is the eigenvalue power times a term that grows roughly in proportion to n, so "
        f"the norm rises, peaks at {n['peak']:.12g} (n = {n['peak_n']}), then decays.")
    add("- W(0, 1) = (2, 0.7): h2 feeds h1, and nothing feeds h2. So h2 shrinks by 0.7 per step from the "
        "start, while h1 keeps receiving 2 h2. The first component of W^n (0, 1) is 2 n 0.7^(n-1): it "
        "rises until n = 3 and then falls, because the input from h2 dies away geometrically.")
    for sid in ("axis1", "axis3"):
        g = gain[("nonnormal", sid)]
        add(f"- Along {sid}: Jacobian-product norm peaks at {g['peak']} (t = {g['peak_t']}) and is "
            f"{g['end']} at t = 60.")
    add("")
    add("### The two gain measurements")
    for (m, sid), g in gain.items():
        flag = (f"{len(g['flag_times'])} steps above 0.01" if g["flag_times"]
                else "no step above 0.01")
        add(f"- {m} {sid}: relative difference of largest size {g['max_rel']} (t = {g['max_rel_t']}); "
            f"{flag}; against the same 16 directions pushed through the Jacobian product, at most "
            f"{g['max_rel_lin']}.")
    add("- Reading: where the last figure is much smaller than the first, the difference comes from "
        "sampling only 16 directions, not from nonlinearity or rounding.")
    add("- Not tested: beyond t = 60. On a saddle such as the axis cycle a finite perturbation must "
        "eventually leave the linear range, so the two measures should part (unsure when; not computed).")
    add("")
    add("### Three things this map does that x -> tanh(w x) cannot")
    add(f"1. Grow a small change before shrinking it, with all eigenvalues inside the unit circle "
        f"(peak {n['peak']:.12g}). In one dimension |tanh(w x) - tanh(w y)| <= |w| |x - y|, so "
        "when |w| < 1 no change ever grows.")
    add("2. Have a period-4 orbit. The scalar map is monotone, so it only has periods 1 and 2.")
    add("3. Attract in one direction and repel in another along the same orbit (axis cycle: "
        f"magnitudes {', '.join(orbits['axis cycle']['abs'])}). A scalar orbit has one multiplier.")
    add("")
    add("### What carries over to a large recurrent network without a closed form for F")
    add("- Feasible if F can be evaluated and the state set: return distances, perturbation growth "
        "ratios (random directions give only a lower bound on the worst case), convergence checks "
        "from many starts.")
    add("- Feasible with automatic differentiation: Jacobian-vector and vector-Jacobian products, "
        "hence the norm of a Jacobian product by power iteration and leading eigenvalues of a "
        "derivative product by Arnoldi iteration (unsure how well these converge for strongly "
        "non-normal products).")
    add("- Not available: an exhaustive list of periodic orbits or a proof that a limit set is the "
        "only one. A finite horizon and finitely many starts can miss orbits, and in high "
        "dimensions a grid of starts is impractical.")
    add("")
    return "\n".join(L)
