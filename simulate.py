"""
Illustrative simulation: pseudo-fact-checkers vs. verdict aggregation.

Setting (deliberately simple, see the paper, section "An Illustrative Simulation"):
  * T claims arrive sequentially; ground truth y in {0 = false, 1 = true}.
  * H honest fact-checkers; each covers a claim with prob. p_cov and
    errs (flips the verdict) with prob. eps.
  * A fraction rho of claims are *target* claims: false claims (y = 0)
    that the adversary wants rated "true".
  * k pseudo-fact-checkers (sybils) rate every claim (q_cov = 1.0):
    generative AI makes report production nearly free.
      - naive:      contradict the honest majority on every claim
      - camouflage: copy the honest majority on non-target claims,
                    output "true" on target claims
  * Aggregators:
      - MV : majority vote over all published verdicts
      - CW : consensus-based credibility (in the spirit of AFCC):
             weight_j = (C*m + agreements_j) / (C + ratings_j),
             consensus = weighted vote, updated online
      - DS : Dawid-Skene (EM, offline, full confusion matrices)
      - WL : whitelist of established fact-checkers only (reference)
  * Metrics: attack success rate (ASR) on target claims; accuracy on
    non-target claims; CW credibility trajectories.

Everything here is synthetic and illustrative; it is not an evaluation
of any deployed system.
"""
import json
import sys

import numpy as np

T = 1000          # claims
H = 8             # honest fact-checkers
P_COV = 0.4       # honest coverage probability
EPS = 0.10        # honest error rate
P_FALSE = 0.7     # share of false claims among checked claims
RHO = 0.10        # share of target claims
C_PRIOR, M_PRIOR = 10.0, 0.5   # Bayesian-average prior for CW
SEEDS = 30
K_VALUES = [0, 1, 2, 3, 4, 6, 8]


def generate(rng, k, strategy, q_cov=1.0):
    y = (rng.random(T) > P_FALSE).astype(int)
    target = np.zeros(T, dtype=bool)
    false_idx = np.where(y == 0)[0]
    n_t = int(RHO * T)
    target[rng.choice(false_idx, size=n_t, replace=False)] = True

    n = H + k
    R = np.full((T, n), -1, dtype=int)          # -1 = no verdict
    cov = rng.random((T, H)) < P_COV
    err = rng.random((T, H)) < EPS
    honest = np.where(err, 1 - y[:, None], y[:, None])
    R[:, :H] = np.where(cov, honest, -1)

    for t in range(T):
        h = R[t, :H][R[t, :H] >= 0]
        hmaj = int(h.mean() > 0.5) if len(h) else 0  # prior: false
        for j in range(H, n):
            if rng.random() > q_cov:
                continue
            if strategy == "naive":
                R[t, j] = 1 - hmaj
            elif strategy == "camouflage":
                R[t, j] = 1 if target[t] else hmaj
            else:
                raise ValueError(strategy)
    return y, target, R


def vote(r, w=None):
    mask = r >= 0
    if not mask.any():
        return -1
    w = np.ones(len(r)) if w is None else w
    s1 = w[mask & (r == 1)].sum()
    s0 = w[mask & (r == 0)].sum()
    return int(s1 > s0)  # ties -> 0 ("false"), the common prior


def agg_mv(R):
    return np.array([vote(R[t]) for t in range(len(R))])


def agg_wl(R):
    return np.array([vote(R[t, :H]) for t in range(len(R))])


def agg_cw(R):
    n = R.shape[1]
    agree = np.zeros(n)
    count = np.zeros(n)
    out = np.empty(len(R), dtype=int)
    traj = np.empty((len(R), n))
    for t in range(len(R)):
        w = (C_PRIOR * M_PRIOR + agree) / (C_PRIOR + count)
        out[t] = vote(R[t], w)
        if out[t] >= 0:
            m = R[t] >= 0
            agree[m] += (R[t, m] == out[t])
            count[m] += 1
        traj[t] = (C_PRIOR * M_PRIOR + agree) / (C_PRIOR + count)
    return out, traj


def agg_ds(R, iters=50):
    T_, n = R.shape
    mv = agg_mv(R)
    post = np.where(mv == 1, 0.9, 0.1).astype(float)   # P(y=1)
    post[mv < 0] = 0.5
    for _ in range(iters):
        pi = np.clip(post.mean(), 1e-3, 1 - 1e-3)
        # confusion: a1[j] = P(r=1|y=1), a0[j] = P(r=0|y=0)
        a1 = np.empty(n)
        a0 = np.empty(n)
        for j in range(n):
            m = R[:, j] >= 0
            r = R[m, j]
            p = post[m]
            a1[j] = (np.sum(p * (r == 1)) + 1) / (np.sum(p) + 2)
            a0[j] = (np.sum((1 - p) * (r == 0)) + 1) / (np.sum(1 - p) + 2)
        l1 = np.full(T_, np.log(pi))
        l0 = np.full(T_, np.log(1 - pi))
        for j in range(n):
            m = R[:, j] >= 0
            r = R[m, j]
            l1[m] += np.where(r == 1, np.log(a1[j]), np.log(1 - a1[j]))
            l0[m] += np.where(r == 0, np.log(a0[j]), np.log(1 - a0[j]))
        post = 1 / (1 + np.exp(l0 - l1))
    out = (post > 0.5).astype(int)
    out[(R >= 0).sum(1) == 0] = -1
    return out, a1, a0


def metrics(pred, y, target):
    asr = float(np.mean(pred[target] == 1))
    nt = (~target) & (pred >= 0)
    acc = float(np.mean(pred[nt] == y[nt]))
    return asr, acc


def run(q_cov=1.0):
    res = {}
    for strategy in ["naive", "camouflage"]:
        for k in K_VALUES:
            vals = {a: [] for a in ["MV", "CW", "DS", "WL"]}
            for s in range(SEEDS):
                rng = np.random.default_rng(1000 * s + k)
                y, tgt, R = generate(rng, k, strategy, q_cov)
                preds = {
                    "MV": agg_mv(R),
                    "CW": agg_cw(R)[0],
                    "DS": agg_ds(R)[0],
                    "WL": agg_wl(R),
                }
                for a, p in preds.items():
                    vals[a].append(metrics(p, y, tgt))
            for a, v in vals.items():
                v = np.array(v)
                res[f"{strategy}|{k}|{a}"] = {
                    "asr_mean": v[:, 0].mean(), "asr_std": v[:, 0].std(),
                    "acc_mean": v[:, 1].mean(), "acc_std": v[:, 1].std(),
                }
    return res


def trajectories(k=4, strategy="camouflage", seeds=SEEDS):
    hon, syb = [], []
    ds_h, ds_s = [], []
    for s in range(seeds):
        rng = np.random.default_rng(7000 + s)
        y, tgt, R = generate(rng, k, strategy)
        _, traj = agg_cw(R)
        hon.append(traj[:, :H].mean(1))
        syb.append(traj[:, H:].mean(1))
        _, a1, a0 = agg_ds(R)
        ds_h.append(((a1[:H] + a0[:H]) / 2).mean())
        ds_s.append(((a1[H:] + a0[H:]) / 2).mean())
    return (np.array(hon), np.array(syb),
            float(np.mean(ds_h)), float(np.mean(ds_s)))


if __name__ == "__main__":
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "."
    res = run(1.0)
    res_low = run(P_COV)       # sensitivity: sybils with honest-like coverage
    hon, syb, dsh, dss = trajectories()
    np.savez(f"{out_dir}/trajectories.npz", hon=hon, syb=syb)
    with open(f"{out_dir}/results.json", "w") as f:
        json.dump({"full_coverage": res, "low_coverage": res_low,
                   "ds_balanced_acc_honest": dsh,
                   "ds_balanced_acc_sybil": dss}, f, indent=1)
    for key in ["full_coverage", "low_coverage"]:
        r = res if key == "full_coverage" else res_low
        print("==", key)
        for strategy in ["naive", "camouflage"]:
            for k in K_VALUES:
                row = " ".join(
                    f"{a}:{r[f'{strategy}|{k}|{a}']['asr_mean']:.2f}/"
                    f"{r[f'{strategy}|{k}|{a}']['acc_mean']:.2f}"
                    for a in ["MV", "CW", "DS", "WL"])
                print(f"{strategy:10s} k={k}: {row}")
    print("CW final credibility honest/sybil:",
          hon[:, -1].mean().round(3), syb[:, -1].mean().round(3))
    print("DS est. balanced accuracy honest/sybil:", round(dsh, 3), round(dss, 3))
