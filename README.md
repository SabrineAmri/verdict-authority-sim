# Verdict authority as an attack surface: illustrative simulation

Code and results for the position paper:

> Sabrine Amri. **Position: Who Checks the Checkers When Checks Can Be Generated? Verdict Authority as an Attack Surface for GenAI-Era Fact-Checking.** AAAI-27 Workshop on Disinformation and Misinformation under the Lens of Generative AI Safety (DiMiGenAIS), Montréal, Canada, 2027. [OpenReview](https://openreview.net/forum?id=qnjDAthfJh)

The simulation asks a simple question: when *pseudo-fact-checkers* (sybil organizations that generative AI makes cheap to run) publish verdicts alongside established fact-checkers, how often do they flip the verdict that an aggregator outputs on the claims they target?

## What is simulated

- **Claims:** 1,000 binary claims (70% false) arriving one after another. 10% are *targets*: false claims the adversary wants rated true.
- **Established fact-checkers:** 8 of them; each covers a claim with probability 0.4 and errs with probability 0.1.
- **Pseudo-fact-checkers:** *k* sybils that rate every claim (k = 0, 1, 2, 3, 4, 6, 8). Two strategies:
  - *naive inversion*: contradict the established majority on every claim;
  - *camouflage* (on-off attack): copy the established majority on non-target claims, defect only on targets.
- **Aggregators:**
  - **MV**, majority vote;
  - **CW**, consensus-based credibility in the spirit of AFCC: Bayesian average of past agreement with the weighted consensus, updated online;
  - **DS**, Dawid–Skene: EM, fitted offline on all claims;
  - **WL**, whitelist of established fact-checkers (reference).
- **Metrics:**
  - attack success rate (ASR) on target claims;
  - accuracy on non-target claims;
  - CW credibility over time.
- **Seeds:** 30.

A sensitivity run repeats everything with sybils covering only 40% of claims, like established fact-checkers.

The setting is deliberately simple and synthetic. It does not evaluate AFCC as published or any deployed system, and no fact-checking content is generated.

## Reproduce

```bash
pip install -r requirements.txt
python simulate.py results/        # about 1 minute on a laptop CPU; writes results.json and trajectories.npz
python make_figure.py results/     # writes fig_sim.pdf and fig_sim.png
```

Runs are seeded and deterministic. `results/` contains the outputs used in the paper. A fresh run reproduces `results.json` exactly with NumPy 2.x.

## Files

| File | Content |
|---|---|
| `simulate.py` | Data generation, the four aggregators, metrics, and the low-coverage sensitivity run |
| `make_figure.py` | Three-panel figure of the paper (ASR under camouflage, ASR under naive inversion, CW credibility) |
| `results/results.json` | Mean and s.d. of ASR and non-target accuracy for every strategy, *k* and aggregator; Dawid–Skene balanced-accuracy estimates |
| `results/trajectories.npz` | CW credibility trajectories (camouflage, *k* = 4) |

## Citation

```bibtex
@inproceedings{amri2027checkers,
  title     = {Position: Who Checks the Checkers When Checks Can Be Generated? Verdict Authority as an Attack Surface for {GenAI}-Era Fact-Checking},
  author    = {Amri, Sabrine},
  booktitle = {AAAI-27 Workshop on Disinformation and Misinformation under the Lens of Generative AI Safety (DiMiGenAIS)},
  address   = {Montr{\'e}al, Canada},
  year      = {2027},
  url       = {https://openreview.net/forum?id=qnjDAthfJh}
}
```

## License

MIT (see `LICENSE`).
