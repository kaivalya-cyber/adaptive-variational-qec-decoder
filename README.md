# Adaptive Variational Quantum Error Correction Decoding via Real-Time Noise Classification

**Kaivalya Singh** — Evergreen Valley High School

Paper: [`paper.pdf`](paper.pdf) · Source: [`manuscript.tex`](manuscript.tex)

## Summary

Fault-tolerant quantum computing is limited by high physical error rates and noise that drifts
during a computation. Fixed decoders such as minimum-weight perfect matching assume a static,
unbiased noise model and lose performance when the noise moves. This paper presents a
noise-adaptive variational decoder: a fast CNN reads a rolling window of syndrome measurements
and classifies the current noise regime, and a specialised variational ansatz, trained with the
parameter-shift rule in PennyLane, is switched in for that regime. Under non-stationary noise
the routing recovers most of the gap that fixed variational decoders lose, the ansatz-noise
match itself matters more than any single ansatz, and online adaptation with SPSA replaces the
too-slow parameter-shift update.

## Headline numbers

| Result | Value |
|---|---|
| Classifier accuracy (noise regime) | **94.2%** |
| Logical error rate vs MWPM, non-stationary code capacity | **−18.4%** average, **−27.2%** peak |
| Classical overhead of the routing layer | **3.8%** |
| Matched vs mismatched ansatz-noise structure | **2.5×** LER improvement |
| Threshold | raised from 10.8% to **14.1%** |
| Phenomenological noise | routing recovers ≈50 percentage points of the fixed-decoder gap |
| Surface code | verified at d = 5 |

## Reproduce

```bash
python -m venv vqec_env && source vqec_env/bin/activate
pip install -r requirements.txt && pip install -e .

# classical baseline
python experiments/run_baseline.py --d 3 --shots 1000 --noise depolarizing

# train and evaluate the variational / adaptive decoders (see README_PROJECT.md for the full list)
python experiments/<experiment>.py
```

`README_PROJECT.md` is the original project readme: installation detail, every experiment entry
point, and the per-experiment result tables. Outputs go to `results/data/`, `results/figures/`
and `results/models/`.

**Paper note:** `paper.pdf` was compiled from `manuscript.tex` (IEEEtran) in this repository.

## What is in here

- `src/` — decoder, CNN noise classifier, adaptive selector, stim/PennyLane glue
- `experiments/` — baselines, fixed variational decoders, adaptive routing, ablations
- `tests/`, `.github/` — test suite and CI
- `results/`, `fixed_graphs/` — recorded outputs and paper figures
- `manuscript.tex`, `paper.pdf` — the paper

## Licence

MIT — see [`LICENSE`](LICENSE).
