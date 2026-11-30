r"""Does the coarse-end gain from training in VP coordinates move a sample?

`experiments/vp_coords.py` measured that a score network trained in VP
coordinates has a lower score error than its VE twin above
``sigma ~ sd(x_0)`` (0.68-0.78x on the three deep ladders) and little or
nothing below it. Its last paragraph named what was *not* tested: whether that
gain changes a *sample*. The prediction, written down before this ran, was that
it does not, because the sampler's own error budget is spent elsewhere: at
``sigma_max = 8`` even replacing the prior with an exact draw from
``p_{sigma_max}`` costs nothing measurable (`experiments/vp_ve.py`), so the
coarse end is not where this repo's sampling error lives.

This runs it. The networks are the ones ``vp_coords.py`` trains, retrained here
with the same seeds, the same cells, the same step budget and the same data
stream (the relative score MSE this script recomputes is logged next to the
number in ``logs/vp_coords.csv`` and a test pins that the two agree). Two cells
are used, the ring as the repo uses it and the standardized ring, both on the
full ladder, five paired seeds each. Per seed:

* ``ve`` and ``vp``: the two trained networks, sampled from the *same* prior
  draw and the *same* ancestral noise, so a VP/VE gap is the network and not
  the draw;
* ``exact``: the analytic score at every level, same draws. This is the floor:
  whatever it scores is error that no score, however good, can remove at this
  sampler and budget (discretization, the prior, the finite sample);
* ``ve_exact_coarse``: the *VE network* with its score replaced by the exact
  score wherever ``sigma / sd(x_0) > 0.71``, the band where VP wins. This is
  the ceiling on the coarse-end gain: VP lowers the score error there by about
  a half, and this arm lowers it to zero. If zeroing it moves no sample, then
  halving it cannot.

Samplers are the repo's standard ones at one matched setting each: ancestral
at 200 levels (the ladder ``experiments/sampling.py`` uses), ancestral at 50
levels (where the discretization error is larger), and the probability-flow ODE
with RK4 at 41 nodes. The metric is the one the repo already uses against the
ring's exact density, sliced Wasserstein-2 against an exact draw (512
projections, 16,000 samples), with the mode-weight total variation and the
within-mode spread beside it. The standardized cell is multiplied back by
``sd(x_0)`` before scoring, so every number is in the ring's own units and the
two cells are comparable.

Run:  python experiments/vp_samples.py          (~5 min on CPU; writes the log)
"""

from __future__ import annotations

import json
import math
import pathlib
import sys

import torch

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

import sampling  # noqa: E402  -- the ring, the metrics, the exact-score closure
import vp_coords as V  # noqa: E402  -- the networks, cells and their seeds

from diffusion.dsm import score_diagnostics, train_score_model  # noqa: E402
from diffusion.langevin import geometric_sigmas  # noqa: E402
from diffusion.ode import pf_ode_sample  # noqa: E402
from diffusion.samplers import ddpm_ancestral  # noqa: E402

LOGS = ROOT / "logs"

CELLS = [("native", "full"), ("unit", "full")]
SEEDS = V.SEEDS
N_SAMPLES = sampling.N_SAMPLES
# (name, kind, number of levels / nodes)
SAMPLERS = [("anc200", "ancestral", 200),
            ("anc50", "ancestral", 50),
            ("ode41", "ode", 41)]
ARMS = ("exact", "ve", "vp", "ve_exact_coarse")
REFERENCE_SEED = 4321          # the reference draw vp_ve.py and the floor use
FLOOR_SEEDS = (1, 2, 3)
RESAMPLE_SEEDS = (1, 2, 3)     # extra noise draws for the resolution control
BAND = V.SHARED_BAND           # sigma / sd above which VP won


def scale_back(scale: str) -> float:
    """Factor taking a cell's samples back into the ring's own units."""
    return 1.0 if scale == "native" else V.DATA_SD


def score_fns(scale: str, net) -> dict:
    """The score closures for one cell and one network, by arm name."""
    p = V.target(scale)
    sd = math.sqrt(V.data_var(scale))
    exact = sampling.exact_score(p)
    learned = sampling.learned_score(net) if net is not None else None

    def coarse_exact(x: torch.Tensor, sigma: float) -> torch.Tensor:
        return exact(x, sigma) if sigma / sd > BAND else learned(x, sigma)

    return {"exact": exact, "learned": learned, "ve_exact_coarse": coarse_exact}


def draw(score, scale: str, kind: str, n_levels: int, seed: int,
         noise_seed: int | None = None) -> torch.Tensor:
    """One sample set in the ring's units. The prior draw is a function of
    ``seed`` and the ancestral noise of ``noise_seed``, so arms that share both
    are paired draw for draw."""
    lo, hi = V.sigma_range(scale, "full")
    sigmas = geometric_sigmas(hi, lo, n_levels)
    z = torch.randn(N_SAMPLES, 2, generator=torch.Generator().manual_seed(100 + seed))
    x0 = hi * z
    if kind == "ancestral":
        ns = 1000 + seed if noise_seed is None else noise_seed
        x = ddpm_ancestral(score, x0, sigmas,
                           generator=torch.Generator().manual_seed(ns))
    else:
        x = pf_ode_sample(score, x0, sigmas, method="rk4")
    assert isinstance(x, torch.Tensor)
    return x * scale_back(scale)


def metrics(samples: torch.Tensor, reference: torch.Tensor) -> dict[str, float]:
    m = sampling.cheap_measure(samples, reference, seed=99)
    return {"sw2": m["sw2"], "weight_tv": m["weight_tv"], "mode_sd": m["mode_sd"]}


def train(coords: str, scale: str, seed: int):
    """The vp_coords.py training run, call for call."""
    p = V.target(scale)
    lo, hi = V.sigma_range(scale, "full")
    net = V.net_for(coords, seed)
    train_score_model(
        net, p, lo, hi, n_steps=V.N_STEPS, batch_size=V.BATCH, lr=V.LR,
        seed=seed, log_every=2000, eval_every=V.EVAL_EVERY,
        eval_sigmas=[lo, math.sqrt(lo * hi), hi], eval_points=V.EVAL_POINTS,
    )
    diag = score_diagnostics(net, p, V.eval_sigmas(scale, "full"),
                             n_points=V.EVAL_POINTS,
                             generator=torch.Generator().manual_seed(12345))
    net.eval()
    return net, sum(diag.relative_mse) / len(diag.relative_mse)


def median(xs: list[float]) -> float:
    s = sorted(xs)
    return s[len(s) // 2]


def run() -> dict:
    reference = sampling.target().sample(
        N_SAMPLES, generator=torch.Generator().manual_seed(REFERENCE_SEED))
    floor = [sampling.cheap_measure(
        sampling.target().sample(N_SAMPLES, generator=torch.Generator().manual_seed(s)),
        reference, seed=99)["sw2"] for s in FLOOR_SEEDS]

    runs: dict = {}
    for scale, ladder in CELLS:
        for sampler, kind, n_levels in SAMPLERS:
            runs[f"{scale}/{sampler}"] = {arm: [] for arm in ARMS}
        trained_mse = {"ve": [], "vp": []}
        for seed in SEEDS:
            nets = {}
            for coords in V.COORDS:
                nets[coords], mse = train(coords, scale, seed)
                trained_mse[coords].append(mse)
            exact = score_fns(scale, None)["exact"]
            ve_fns = score_fns(scale, nets["ve"])
            arms = {"exact": exact, "ve": ve_fns["learned"],
                    "vp": score_fns(scale, nets["vp"])["learned"],
                    "ve_exact_coarse": ve_fns["ve_exact_coarse"]}
            for sampler, kind, n_levels in SAMPLERS:
                for arm, fn in arms.items():
                    x = draw(fn, scale, kind, n_levels, seed)
                    runs[f"{scale}/{sampler}"][arm].append(metrics(x, reference))
            print(f"  {scale} seed {seed} done", flush=True)
        runs[f"{scale}/relative_mse"] = trained_mse

    # Resolution control: one VE network sampled with fresh ancestral noise.
    # The spread of sw2 over noise draws alone is the scale below which a
    # VP/VE gap at one noise draw cannot be told from resampling.
    net0, _ = train("ve", "native", SEEDS[0])
    fn0 = sampling.learned_score(net0.eval())
    resample = {}
    for sampler, kind, n_levels in SAMPLERS:
        if kind != "ancestral":
            continue
        vals = [metrics(draw(fn0, "native", kind, n_levels, SEEDS[0], noise_seed=s),
                        reference)["sw2"] for s in RESAMPLE_SEEDS]
        resample[sampler] = vals

    return {"runs": runs, "floor_two_exact_draws": floor, "resample_ve_seed0": resample}


def summarize(raw: dict) -> dict:
    out: dict = {}
    for scale, _ in CELLS:
        for sampler, _, _ in SAMPLERS:
            r = raw["runs"][f"{scale}/{sampler}"]
            sw = {a: [m["sw2"] for m in r[a]] for a in ARMS}
            ratios = [b / a for a, b in zip(sw["ve"], sw["vp"])]
            coarse_ratios = [b / a for a, b in zip(sw["ve"], sw["ve_exact_coarse"])]
            mean = {a: sum(v) / len(v) for a, v in sw.items()}
            t = V.paired_sign_test(sw["ve"], sw["vp"])
            tc = V.paired_sign_test(sw["ve"], sw["ve_exact_coarse"])
            excess = mean["ve"] - mean["exact"]
            out[f"{scale}/{sampler}"] = {
                "sw2_mean": mean,
                "sw2_min": {a: min(v) for a, v in sw.items()},
                "sw2_max": {a: max(v) for a, v in sw.items()},
                "vp_over_ve": {"median": median(ratios), "min": min(ratios),
                               "max": max(ratios), "wins": int(t["wins_for_b"]),
                               "n": int(t["n"]), "p": t["p_two_sided"],
                               "per_seed": ratios},
                "coarse_exact_over_ve": {"median": median(coarse_ratios),
                                         "min": min(coarse_ratios),
                                         "max": max(coarse_ratios),
                                         "wins": int(tc["wins_for_b"]),
                                         "n": int(tc["n"]),
                                         "per_seed": coarse_ratios},
                "exact_over_ve": mean["exact"] / mean["ve"],
                "score_excess_ve": excess,
                "vp_gain_over_excess": (mean["ve"] - mean["vp"]) / excess,
                "weight_tv_mean": {a: sum(m["weight_tv"] for m in r[a]) / len(r[a])
                                   for a in ARMS},
                "mode_sd_mean": {a: sum(m["mode_sd"] for m in r[a]) / len(r[a])
                                 for a in ARMS},
            }
    floor = raw["floor_two_exact_draws"]
    res = raw["resample_ve_seed0"]
    return {
        "cells": [list(c) for c in CELLS],
        "samplers": [list(s) for s in SAMPLERS],
        "seeds": list(SEEDS),
        "n_samples": N_SAMPLES,
        "n_projections": sampling.N_PROJECTIONS,
        "band": BAND,
        "floor_mean": sum(floor) / len(floor),
        "resample_sd": {k: _sd(v) for k, v in res.items()},
        "summary": out,
        "raw": raw,
    }


def _sd(xs: list[float]) -> float:
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def report(log: dict) -> None:
    print(f"\nsliced W2 against an exact draw, ring units; floor between two "
          f"exact draws {log['floor_mean']:.4f}")
    print(f"{'cell':8s} {'sampler':7s} {'exact':>8s} {'VE':>8s} {'VP':>8s} "
          f"{'VP/VE':>7s} {'wins':>5s} {'VE|exact coarse':>16s}")
    for scale, _ in CELLS:
        for sampler, _, _ in SAMPLERS:
            c = log["summary"][f"{scale}/{sampler}"]
            m = c["sw2_mean"]
            print(f"{scale:8s} {sampler:7s} {m['exact']:8.4f} {m['ve']:8.4f} "
                  f"{m['vp']:8.4f} {c['vp_over_ve']['median']:6.2f}x "
                  f"{c['vp_over_ve']['wins']}/{c['vp_over_ve']['n']:<3d} "
                  f"{c['coarse_exact_over_ve']['median']:15.2f}x")
    print("noise-only sd of sw2 (one VE net, resampled):", log["resample_sd"])


def main() -> None:
    log = summarize(run())
    report(log)
    LOGS.mkdir(exist_ok=True)
    with (LOGS / "vp_samples.json").open("w") as f:
        json.dump(log, f, indent=2)
    print("wrote logs/vp_samples.json")


if __name__ == "__main__":
    main()
