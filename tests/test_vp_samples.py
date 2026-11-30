"""The sample-level test of the VP-coordinates gain, and what it pins.

The script retrains the networks ``vp_coords.py`` trains, so the first claim to
pin is that they *are* those networks: the relative score MSE it recomputes must
equal the one in ``logs/vp_coords.csv``. After that, the small functions that
build the arms (the exact-coarse splice, the unit rescaling) are checked on
their definitions, and the log is checked for the structure the README reads.
"""

import json
import math
import pathlib
import sys

import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

import vp_coords as V  # noqa: E402
import vp_samples as S  # noqa: E402

LOG = json.loads((ROOT / "logs" / "vp_samples.json").read_text())


def test_the_retrained_networks_are_the_vp_coords_networks():
    csv_rows = V.load_rows()
    for scale in ("native", "unit"):
        got = LOG["raw"]["runs"][f"{scale}/relative_mse"]
        for coords in ("ve", "vp"):
            want = [csv_rows[(coords, scale, "full", s)]["relative_mse"]
                    for s in V.SEEDS]
            assert got[coords] == pytest.approx(want, rel=1e-6, abs=0)


def test_the_log_has_every_arm_for_every_seed_and_no_wall_clock():
    for scale in ("native", "unit"):
        for sampler, _, _ in S.SAMPLERS:
            r = LOG["raw"]["runs"][f"{scale}/{sampler}"]
            assert set(r) == set(S.ARMS)
            assert all(len(v) == len(V.SEEDS) for v in r.values())
    assert "seconds" not in json.dumps(LOG)


def test_the_unit_cell_is_scored_in_the_rings_own_units():
    assert S.scale_back("native") == 1.0
    assert S.scale_back("unit") == pytest.approx(math.sqrt(V.DATA_VAR))


def test_the_exact_coarse_arm_is_exact_above_the_band_and_learned_below():
    sd = math.sqrt(V.data_var("native"))
    x = torch.randn(7, 2)
    marker = lambda x, s: torch.full_like(x, 123.0)  # noqa: E731

    class Net(torch.nn.Module):
        def forward(self, x, sigma):
            return marker(x, sigma)

    fns = S.score_fns("native", Net())
    hi, lo = 2.0 * sd, 0.3 * sd
    assert torch.equal(fns["ve_exact_coarse"](x, hi), fns["exact"](x, hi))
    assert torch.equal(fns["ve_exact_coarse"](x, lo), marker(x, lo))


def test_arms_that_share_a_seed_share_their_prior_draw():
    exact = S.score_fns("native", None)["exact"]
    a = S.draw(exact, "native", "ode", 6, seed=3)
    b = S.draw(exact, "native", "ode", 6, seed=3)
    c = S.draw(exact, "native", "ode", 6, seed=4)
    assert torch.equal(a, b) and not torch.equal(a, c)
