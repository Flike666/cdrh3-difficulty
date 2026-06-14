#!/usr/bin/env python
"""Fully independent audit. Uses scipy/numpy (NOT tier1_analyze.py's hand-rolled stats)."""
import csv
import numpy as np
from scipy import stats
from collections import defaultdict

np.random.seed(12345)
RES = "./repro/results/"

# ---- load pool ----
pool = {}
for r in csv.DictReader(open(RES+"tier1_temporal_pool.csv")):
    pool[r['test_id']] = dict(
        L=int(r['h3_len']), seq=r['h3_seq'],
        seqid=float(r['nn_train_seqid']),
        loop=float(r['nn_train_looprmsd']) if r['nn_train_looprmsd'] else np.nan,
        pool=int(r['n_samelen_train']))

selected = [l.strip() for l in open(RES+"tier1_selected.csv").read().splitlines()[1:] if l.strip()]
selected_ids = [s.split(',')[0] for s in selected]
print("selected count:", len(selected_ids), "unique:", len(set(selected_ids)))

# ---- per-chain median RMSD from raw samples ----
rm = defaultdict(list)
ndiv = defaultdict(int)
nsamp = defaultdict(int)
for r in csv.DictReader(open(RES+"summary_tier1.csv")):
    if r.get('cdr') != 'H_CDR3':
        continue
    try:
        v = float(r['rmsd'])
    except:
        continue
    nsamp[r['structure']] += 1
    if v > 25.0:
        ndiv[r['structure']] += 1
        continue
    rm[r['structure']].append(v)

# build rows restricted to selected ids
rows = []
for tid in rm:
    if tid in pool and rm[tid]:
        p = pool[tid]
        rows.append(dict(id=tid, L=p['L'], seq=p['seq'], seqid=p['seqid'],
                         loop=p['loop'], pool=p['pool'],
                         rmsd=float(np.median(rm[tid])),
                         nsamp=nsamp[tid], ndiv=ndiv[tid]))

print("rows analyzed:", len(rows))
print("distinct loop seqs:", len(set(r['seq'] for r in rows)))
print("rows ids in selected set:", sum(1 for r in rows if r['id'] in set(selected_ids)))
print("samples/chain min/median/max:",
      min(r['nsamp'] for r in rows), int(np.median([r['nsamp'] for r in rows])), max(r['nsamp'] for r in rows))
print("total divergent excluded:", sum(r['ndiv'] for r in rows))

R = np.array([r['rmsd'] for r in rows])
L = np.array([r['L'] for r in rows], float)
S = np.array([r['seqid'] for r in rows])
LP = np.array([r['loop'] for r in rows])
P = np.array([r['pool'] for r in rows], float)

def partial_spearman(x, y, *covs):
    """Partial Spearman = Pearson of residuals after OLS of rank(x),rank(y) on rank(covs)."""
    rx = stats.rankdata(x); ry = stats.rankdata(y)
    Z = np.column_stack([stats.rankdata(c) for c in covs])
    Z = np.column_stack([np.ones(len(x)), Z])
    bx = np.linalg.lstsq(Z, rx, rcond=None)[0]
    by = np.linalg.lstsq(Z, ry, rcond=None)[0]
    ex = rx - Z@bx; ey = ry - Z@by
    return stats.pearsonr(ex, ey)[0]

def boot_ci(func, n_boot=5000):
    n = len(R); vals = []
    idxall = np.arange(n)
    for _ in range(n_boot):
        idx = np.random.choice(idxall, n, replace=True)
        try:
            v = func(idx)
            if np.isfinite(v):
                vals.append(v)
        except Exception:
            pass
    vals = np.array(vals)
    return np.percentile(vals, 2.5), np.percentile(vals, 97.5), len(vals)

print("\n=== TASK 1: independent recompute ===")
print("Spearman RMSD vs length     :", round(stats.spearmanr(R, L).statistic, 3))
print("Spearman RMSD vs seqid (raw):", round(stats.spearmanr(R, S).statistic, 3))
print("Spearman RMSD vs loop  (raw):", round(stats.spearmanr(R, LP).statistic, 3))
print("Spearman length vs seqid    :", round(stats.spearmanr(L, S).statistic, 3))
print("Spearman length vs loop     :", round(stats.spearmanr(L, LP).statistic, 3))

ps_seq = partial_spearman(R, S, L)
ps_loop = partial_spearman(R, LP, L)
print("\nPartial Spearman(RMSD, seqid | length):", round(ps_seq, 4))
lo, hi, nb = boot_ci(lambda idx: partial_spearman(R[idx], S[idx], L[idx]))
print("   bootstrap 95pct CI: [%.3f, %.3f]  (%s)" % (lo, hi, "EXCLUDES 0" if lo*hi > 0 else "spans 0"))
print("Partial Spearman(RMSD, loop  | length):", round(ps_loop, 4))
lo, hi, nb = boot_ci(lambda idx: partial_spearman(R[idx], LP[idx], L[idx]))
print("   bootstrap 95pct CI: [%.3f, %.3f]  (%s)" % (lo, hi, "EXCLUDES 0" if lo*hi > 0 else "spans 0"))

print("\n=== TASK 2: POOL-SIZE CONFOUND ===")
print("(a) Spearman(loop, pool)         :", round(stats.spearmanr(LP, P).statistic, 3))
print("    Spearman(length, pool)       :", round(stats.spearmanr(L, P).statistic, 3))
print("(c) partial Spearman(RMSD, pool | length):", round(partial_spearman(R, P, L), 4))
lo, hi, _ = boot_ci(lambda idx: partial_spearman(R[idx], P[idx], L[idx]))
print("    CI: [%.3f, %.3f] (%s)" % (lo, hi, "EXCLUDES 0" if lo*hi > 0 else "spans 0"))
sec = partial_spearman(R, LP, L, P)
print("(b) SECOND-ORDER partial Spearman(RMSD, loop | length, pool):", round(sec, 4))
lo, hi, _ = boot_ci(lambda idx: partial_spearman(R[idx], LP[idx], L[idx], P[idx]))
print("    CI: [%.3f, %.3f] (%s)" % (lo, hi, "EXCLUDES 0" if lo*hi > 0 else "spans 0"))
# also control loop for pool only
print("    partial Spearman(RMSD, loop | pool only):", round(partial_spearman(R, LP, P), 4))

print("\n=== TASK 4: WITHIN-BIN ===")
def binname(x):
    if x <= 10: return 'short'
    if x <= 15: return 'med'
    if x <= 20: return 'long'
    return 'vlong'
bins = defaultdict(list)
for i, r in enumerate(rows):
    bins[binname(r['L'])].append(i)
for b in ['short', 'med', 'long', 'vlong']:
    idx = np.array(bins[b])
    rs = R[idx]; ll = LP[idx]; ss = S[idx]
    rho = stats.spearmanr(rs, ll).statistic
    # permutation test
    obs = rho
    perms = []
    for _ in range(10000):
        perms.append(stats.spearmanr(rs, np.random.permutation(ll)).statistic)
    perms = np.array(perms)
    p_two = np.mean(np.abs(perms) >= abs(obs))
    # bootstrap CI within bin
    bvals = []
    for _ in range(5000):
        bi = np.random.choice(len(idx), len(idx), replace=True)
        bvals.append(stats.spearmanr(rs[bi], ll[bi]).statistic)
    bvals = np.array(bvals)
    blo, bhi = np.nanpercentile(bvals, [2.5, 97.5])
    print(f"  {b:6} n={len(idx):2d}  RMSDvsLoop={rho:+.3f}  perm p={p_two:.3f}  bootCI[{blo:+.3f},{bhi:+.3f}]  L-range[{int(L[idx].min())},{int(L[idx].max())}]")

# leave-one-bin-out: is consistency driven by one bin? recompute overall partial dropping each bin
print("\n  leave-one-bin-out partial Spearman(RMSD, loop | length):")
for b in ['short', 'med', 'long', 'vlong']:
    keep = np.array([i for i in range(len(rows)) if binname(rows[i]['L']) != b])
    print(f"    drop {b:6}: {partial_spearman(R[keep], LP[keep], L[keep]):+.3f} (n={len(keep)})")
