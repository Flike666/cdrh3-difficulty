#!/usr/bin/env python
"""
Aggregate per-CDR AAR (=seqid) and RMSD from an eval summary.csv with the
PRE-REGISTERED hierarchical aggregation, and compare CDR-H3 to the DiffAb-paper
REFERENCE using a structure-level SEM test (NOT a per-sample tolerance).

M0 g* reconciliation (DECISIONS.md D-5; PREREGISTRATION.md):
  - The DiffAb-paper numbers (AAR 28.70% / RMSD 3.48 Å) are a labeled REFERENCE
    column only — never the pass/fail target and never substituted for our value.
  - The project ANCHOR is the reproduced number computed here from the data.
  - The comparison uses the STRUCTURE-LEVEL SEM (the 100 samples/chain are
    correlated; the honest replication unit is the parent PDB, not the sample).
    The old per-sample tolerance over-stated significance and is removed.

Aggregation order (pre-registered): per-chain median over samples
  -> per-PDB median over its chains -> across-PDB median/mean (+ SEM over PDBs).
Divergence (RMSD > DIVERGENCE_A) is reported as a separate per-tier failure-rate,
never folded into the headline RMSD distribution.
"""
import argparse
import csv
import math
import statistics as st
from collections import defaultdict

# DiffAb-paper REFERENCE (labeled; NOT a target to pass, NOT substituted for ours).
PAPER_REF = {'H_CDR3': {'aar': 28.70, 'rmsd': 3.48}}
DIVERGENCE_A = 25.0  # RMSD above this = generation failure, reported separately.

def parent_pdb(structure_id):
    # '5tlk_B_A_X' -> '5tlk'
    return structure_id.split('_')[0] if structure_id else '?'

def med(xs):
    return st.median(xs) if xs else float('nan')
def mean(xs):
    return sum(xs) / len(xs) if xs else float('nan')
def sd(xs):
    return st.stdev(xs) if len(xs) > 1 else 0.0
def sem(xs):
    return sd(xs) / math.sqrt(len(xs)) if len(xs) > 1 else 0.0

def load(summary):
    # rows[cdr][chain] = {'aar':[...], 'rmsd':[...], 'pdb':...}
    rows = defaultdict(lambda: defaultdict(lambda: {'aar': [], 'rmsd': []}))
    with open(summary) as f:
        for r in csv.DictReader(f):
            cdr = r.get('cdr', '')
            try:
                aar = float(r['seqid']); rmsd = float(r['rmsd'])
            except (KeyError, ValueError):
                continue
            chain = r.get('structure', '?')
            rows[cdr][chain]['aar'].append(aar)
            rows[cdr][chain]['rmsd'].append(rmsd)
    return rows

def hierarchical(rows_cdr, drop_divergent=True):
    """Return per-chain medians and per-PDB medians for one CDR.
    AAR uses all samples; RMSD optionally drops divergent (>DIVERGENCE_A) samples
    from the distribution (they are counted separately as a failure rate)."""
    chain_aar, chain_rmsd = {}, {}
    pdb_chain_aar, pdb_chain_rmsd = defaultdict(list), defaultdict(list)
    n_div = n_tot = 0
    for chain, d in rows_cdr.items():
        n_tot += len(d['rmsd'])
        n_div += sum(1 for x in d['rmsd'] if x > DIVERGENCE_A)
        rmsd_samples = [x for x in d['rmsd'] if x <= DIVERGENCE_A] if drop_divergent else d['rmsd']
        ca, cr = med(d['aar']), med(rmsd_samples) if rmsd_samples else float('nan')
        chain_aar[chain], chain_rmsd[chain] = ca, cr
        p = parent_pdb(chain)
        pdb_chain_aar[p].append(ca); pdb_chain_rmsd[p].append(cr)
    pdb_aar = {p: med(v) for p, v in pdb_chain_aar.items()}        # per-PDB MEDIAN (decision metric)
    pdb_rmsd = {p: med(v) for p, v in pdb_chain_rmsd.items()}
    pdb_aar_mean = {p: mean(v) for p, v in pdb_chain_aar.items()}  # per-PDB MEAN (for paper-comparison parity)
    pdb_rmsd_mean = {p: mean(v) for p, v in pdb_chain_rmsd.items()}
    return {
        'chain_aar': chain_aar, 'chain_rmsd': chain_rmsd,
        'pdb_aar': pdb_aar, 'pdb_rmsd': pdb_rmsd,
        'pdb_aar_mean': pdb_aar_mean, 'pdb_rmsd_mean': pdb_rmsd_mean,
        'n_div': n_div, 'n_tot': n_tot,
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--summary', required=True)
    args = ap.parse_args()
    rows = load(args.summary)

    order = ['H_CDR1', 'H_CDR2', 'H_CDR3', 'L_CDR1', 'L_CDR2', 'L_CDR3']
    present = [c for c in order if c in rows] + [c for c in rows if c not in order]

    print('\n=== Per-CDR aggregate (pre-registered hierarchical: chain-median -> PDB-median) ===')
    print(f'{"CDR":8} {"nchain":>6} {"nPDB":>5} {"AAR%(PDBmed)":>13} {"RMSD(PDBmed)":>13} {"RMSD(mean,all)":>15} {"div%":>6}')
    H = {}
    for c in present:
        h = hierarchical(rows[c])
        H[c] = h
        aar_pdb = list(h['pdb_aar'].values())
        rmsd_pdb = [x for x in h['pdb_rmsd'].values() if x == x]
        flat_rmsd = [x for ch in rows[c].values() for x in ch['rmsd']]  # incl divergent, protocol parity
        divpct = 100.0 * h['n_div'] / h['n_tot'] if h['n_tot'] else 0.0
        print(f'{c:8} {len(h["chain_aar"]):>6} {len(h["pdb_aar"]):>5} '
              f'{med(aar_pdb):>12.2f} {med(rmsd_pdb):>13.2f} {mean(flat_rmsd):>15.2f} {divpct:>5.1f}%')

    print('\n=== CDR-H3 per-PDB medians (independence unit = parent PDB; D-7) ===')
    h3 = H.get('H_CDR3')
    if not h3:
        print('No H_CDR3 rows.'); return
    for p in sorted(h3['pdb_aar']):
        nchains = sum(1 for ch in h3['chain_aar'] if parent_pdb(ch) == p)
        print(f'  {p:6}  chains={nchains}  AAR={h3["pdb_aar"][p]:.2f}%  RMSD={h3["pdb_rmsd"][p]:.2f}Å')

    ref_aar, ref_rmsd = PAPER_REF['H_CDR3']['aar'], PAPER_REF['H_CDR3']['rmsd']
    n_pdb, n_chain = len(h3['pdb_aar']), len(h3['chain_aar'])

    # (A) Reproduction-vs-paper verdict: APPLES-TO-APPLES (paper uses the sample-MEAN protocol).
    flat_aar = [x for ch in rows['H_CDR3'].values() for x in ch['aar']]
    repro_aar_mean = mean(flat_aar)                                  # DiffAb-protocol sample mean (= our 27.15)
    pdb_mean_aar = list(h3['pdb_aar_mean'].values())                 # per-PDB MEANS (paper-parity unit)
    sem_aar_pdb = sem(pdb_mean_aar)
    sem_aar_chain = sem(list(h3['chain_aar'].values()))
    z_pdb = abs(ref_aar - repro_aar_mean) / sem_aar_pdb if sem_aar_pdb else float('nan')
    z_chain = abs(ref_aar - repro_aar_mean) / sem_aar_chain if sem_aar_chain else float('nan')

    print('\n=== (A) Reproduction-vs-paper verdict — APPLES-TO-APPLES (sample-mean protocol) ===')
    print(f'  Our sample-mean CDR-H3 AAR = {repro_aar_mean:.2f}%  vs  DiffAb-paper REFERENCE {ref_aar}%')
    print(f'    gap = {abs(ref_aar-repro_aar_mean):.2f} pts;  structure-level SEM: per-PDB(n={n_pdb})={sem_aar_pdb:.2f} -> z={z_pdb:.2f}σ'
          f';  per-chain(n={n_chain})={sem_aar_chain:.2f} -> z={z_chain:.2f}σ')
    print(f'    VERDICT: {"WITHIN-NOISE — reproduction consistent with paper" if z_pdb < 2.0 else "OUTSIDE 2σ — investigate"}'
          ' (paper number is a labeled REFERENCE, never substituted).')

    # (B) Pre-registered DECISION metric for BUILD deltas: per-PDB MEDIAN (robust, structure-level).
    dec_aar, dec_rmsd = med(list(h3['pdb_aar'].values())), med([x for x in h3['pdb_rmsd'].values() if x == x])
    print('\n=== (B) Pre-registered DECISION metric for BUILD deltas (per-PDB MEDIAN; D-7) ===')
    print(f'  CDR-H3 AAR  (per-PDB median) = {dec_aar:.2f}%')
    print(f'  CDR-H3 RMSD (per-PDB median, divergent>{DIVERGENCE_A}Å excluded) = {dec_rmsd:.2f}Å')
    print(f'  Headline-RMSD anchor for deltas = {dec_rmsd:.2f}Å; fix-ON vs fix-OFF measured SAME-box vs this.')
    print('  (BUILD deltas use this robust per-PDB median; the paper-comparison above uses sample-mean for parity.)')

if __name__ == '__main__':
    main()
