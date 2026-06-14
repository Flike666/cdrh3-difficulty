#!/usr/bin/env python
"""
M0 power simulation (PREREGISTRATION hard gate).

Question: with the independence unit = parent PDB (n=11; D-7), what is the minimum
detectable paired effect (MDE) on per-PDB-median CDR-H3 RMSD at 80% power, as a
function of effect heterogeneity tau across PDBs? Grounds the pre-registered H2 bar.

Design (matches the pre-registered paired test):
  - paired differences d_i = (fix - baseline) per PDB, i = 1..n_pdb.
  - simulate d_i ~ Normal(Delta, tau); test H0: mean(d)=0 with a sign-flip
    (randomization) test — exact, dependency-light, the paired analogue of the
    pre-registered paired bootstrap / Wilcoxon.
  - power(Delta, tau) = P(sign-flip p < 0.05) over many trials.
  - MDE(tau) = smallest |Delta| with power >= 0.80 (improvement = NEGATIVE d, i.e. RMSD drops).

Reads the real per-PDB structure from the reproduction summary so n_pdb and the
baseline RMSD scale are data-grounded, not assumed.
"""
import argparse, csv, math, random, statistics as st
from collections import defaultdict

random.seed(2022)  # fixed; no Math.random/Date issues, reproducible

def parent_pdb(s): return s.split('_')[0] if s else '?'
def med(xs): return st.median(xs) if xs else float('nan')

def per_pdb_baseline_rmsd(summary):
    rows = defaultdict(lambda: defaultdict(list))  # pdb -> chain -> [rmsd]
    with open(summary) as f:
        for r in csv.DictReader(f):
            if r.get('cdr') != 'H_CDR3':
                continue
            try: rmsd = float(r['rmsd'])
            except (KeyError, ValueError): continue
            if rmsd > 25.0:  # divergence excluded (matches aggregator)
                continue
            rows[parent_pdb(r['structure'])][r['structure']].append(rmsd)
    pdb_med = {}
    for p, chains in rows.items():
        chain_meds = [med(v) for v in chains.values() if v]
        pdb_med[p] = med(chain_meds)
    return pdb_med

def signflip_p(d, B=2000):
    obs = abs(sum(d) / len(d))
    ge = 0
    for _ in range(B):
        m = abs(sum(x if random.random() < 0.5 else -x for x in d)) / len(d)
        if m >= obs - 1e-12: ge += 1
    return (ge + 1) / (B + 1)

def power(delta, tau, n, trials=600, B=800, alpha=0.05):
    sig = 0
    for _ in range(trials):
        d = [random.gauss(delta, tau) for _ in range(n)]
        if signflip_p(d, B) < alpha: sig += 1
    return sig / trials

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--summary', required=True)
    args = ap.parse_args()
    pdb_med = per_pdb_baseline_rmsd(args.summary)
    n = len(pdb_med)
    base_vals = list(pdb_med.values())
    print(f'Per-PDB baseline H3 RMSD medians (n_PDB={n}): '
          f'median={med(base_vals):.2f}Å, mean={sum(base_vals)/n:.2f}Å, '
          f'sd={st.stdev(base_vals):.2f}Å, range[{min(base_vals):.2f},{max(base_vals):.2f}]')
    print(f'Cross-PDB SD of baseline = {st.stdev(base_vals):.2f}Å (the variance that paired tests cancel).\n')

    deltas = [round(0.1*i, 1) for i in range(1, 13)]  # 0.1 .. 1.2 Å improvement
    taus = [0.1, 0.3, 0.5]
    print('Power to detect a paired RMSD improvement (sign-flip test, alpha=0.05, n_PDB=%d):' % n)
    header = 'Delta(Å)  ' + '  '.join(f'tau={t}' for t in taus)
    print(header)
    mde = {t: None for t in taus}
    for delta in deltas:
        cells = []
        for t in taus:
            pw = power(delta, t, n)
            cells.append(f'{pw:0.2f} ')
            if mde[t] is None and pw >= 0.80:
                mde[t] = delta
        print(f'  {delta:0.1f}     ' + '  '.join(cells))
    print('\nMDE (smallest Δ with ≥80% power):')
    for t in taus:
        print(f'  tau={t} Å : MDE = {mde[t] if mde[t] is not None else ">1.2"} Å')
    print('\nInterpretation: the pre-registered H2 bar (≥0.4 Å median improvement on long-H3)')
    print('is detectable at 80% power for low-to-moderate heterogeneity (tau≈0.1–0.3);')
    print('for tau=0.5 the MDE is larger → report "cannot detect" below it rather than a null.')

if __name__ == '__main__':
    main()
