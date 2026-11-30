#!/usr/bin/env bash
#
# Regenerate every figure in figures/ from the committed logs and weights.
#
#     ./reproduce.sh              # 368 tests, then all 14 figures: 2-3 min
#     PYTHON=/path/to/python ./reproduce.sh
#
# NO TRAINING AND NO SAMPLING happens here, and that is the point. Running this
# repo end to end is roughly an hour of CPU -- the sampler sweep alone draws
# 16,000 samples per arm across eight arms and six ladder refinements, and the
# ODE sweep solves six budgets times three integrators. So the artifacts ship
# with the repo -- CSV sweeps and JSON summaries in logs/, the trained score
# network in logs/score_net.pt, the sample tensors in logs/samples.pt and
# logs/ode_figures.pt -- and each experiment's --figures flag turns them back
# into its figures without recomputing anything.
#
# Why tensors and not just CSVs: a figure of a *number* (the accuracy-vs-budget
# panels, the schedule curves) can come from a sweep log, but a figure of a
# *cloud* (figures/samples.png) or of a *field* (figures/score_fields.png) is a
# picture of actual draws and of the network itself, and only the tensors and
# the weights reproduce those.
#
# To actually recompute, run the experiments without --figures. Each prints its
# own cost; the README's Reproduce section lists them:
#     python experiments/score_matching.py   # ~2 min  (trains the score net)
#     python experiments/sampling.py         # ~20 min (8 arms + ladder sweep)
#     python experiments/ode.py              # ~25 min (NFE sweep + likelihoods)
#     python experiments/schedules.py        # ~15 min (3 ladders x 5 budgets x 3 seeds)
#     python experiments/vp_ve.py            # ~2 min  (VP vs VE prior sweep)
#     python experiments/vp_coords.py --train  # ~35 min (40 paired training runs)
#     python experiments/vp_samples.py       # ~9 min (retrains 20 of those, samples them)
#     python experiments/guidance.py         # ~19 min (classifier-free guidance sweep)
#     python experiments/overlap.py          # ~3 min  (guidance vs component overlap)
#     python experiments/overlap_samplers.py # ~20 min (the samplers in that regime)
#
# Determinism: the replay is pure post-processing of committed files, so it is
# exact -- rerunning it leaves the working tree clean. Recomputation is seeded
# and replays on the same torch build and CPU, but torch guarantees no bitwise
# determinism across versions or hardware, which is why the artifacts are
# committed rather than regenerated.
set -euo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-}"
if [ -z "${PY}" ]; then
    if [ -x .venv/bin/python ]; then PY="$PWD/.venv/bin/python"; else PY="python3"; fi
fi

echo "=================================================================="
echo "diffusion-from-scratch: figure reproduction (no training, no sampling)"
echo "python:     $("$PY" -V 2>&1)  ($PY)"
"$PY" - <<'EOF'
import importlib
for name in ("torch", "numpy", "matplotlib"):
    try:
        m = importlib.import_module(name)
        print(f"{name+':':11s} {m.__version__}")
    except ImportError:
        print(f"{name+':':11s} MISSING")
EOF
echo "=================================================================="

started=$SECONDS

step() {  # step <label> <script> [args...]
    local label="$1"; shift
    echo
    echo "------------------------------------------------------------------"
    echo ">>> $label"
    echo "------------------------------------------------------------------"
    local t0=$SECONDS
    "$PY" "$@"
    echo "    [${label}: $((SECONDS - t0))s]"
}

# The suite includes the checks that every experiment's --figures path reads
# only committed artifacts and that the committed weights still load into the
# model the code builds today -- the failures this script exists to catch.
step "test suite" -m pytest -q
step "score fields, score error vs sigma, training curve" experiments/score_matching.py --figures
step "samples, sampler accuracy vs budget" experiments/sampling.py --figures
step "SDE vs ODE, likelihoods" experiments/ode.py --figures
step "noise schedules" experiments/schedules.py --figures
step "EMA-of-weights ablation" experiments/ema.py --figures
step "VP vs VE: one chain, two coordinate systems" experiments/vp_ve.py --figures
step "classifier-free guidance: what it samples from" experiments/guidance.py --figures
step "training in VP coordinates" experiments/vp_coords.py --figures
step "guidance against component overlap" experiments/overlap.py --figures
step "the samplers in that overlapping regime" experiments/overlap_samplers.py --figures

echo
echo "=================================================================="
echo "done in $((SECONDS - started))s. figures/:"
ls -1 figures/
echo "=================================================================="

# Check the "leaves the working tree clean" claim rather than repeating it. The
# replay above is pure post-processing of committed sweeps, tensors and weights
# -- no training, no sampling -- so unlike the NumPy repos in this series there
# is no machine-dependent column to excuse: a figure that now differs from its
# committed copy means the plotting code and the shipped PNG have diverged.
# That is how gp-from-scratch found two of its figures sitting stale, and
# reading `git status` by hand afterwards is not a check.
if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    # Worktree-vs-index differences only: the porcelain format is XY<space>path,
    # X the index status and Y the worktree's, so a figure that is merely newly
    # staged reads "A  path" and is not drift. Untracked ("??") ones are: a PNG
    # the replay writes but nobody committed is the same problem seen from the
    # other side.
    changed=$(git status --porcelain -- figures/ \
        | awk '{ y = substr($0, 2, 1); if (y == "M" || substr($0,1,2) == "??") print $2 }')
    echo
    if [ -z "${changed}" ]; then
        echo "reproduction: all 14 committed figures came back byte-for-byte."
    else
        echo "reproduction: DRIFT -- these differ from the committed copies:"
        for f in ${changed}; do echo "    ${f}"; done
        echo "Nothing here plots wall-clock, so this is not machine variation."
        echo "Inspect the difference, then commit the regenerated files."
    fi
    echo "=================================================================="
fi
