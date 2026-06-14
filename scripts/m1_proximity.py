#!/usr/bin/env python
"""
M1a: training-proximity dependence curve (the reframed headline, D-6).
For each Tier-0 test complex, compute proximity to the TRAIN-ONLY set the model
actually saw (DiffAb's Tier-0 train split already excludes same-50%-H3-cluster items):
  (i)  max CDR-H3 sequence identity to any train H3
  (ii) min CDR-H3-loop CA-RMSD to any EQUAL-LENGTH train H3 (Kabsch-aligned)
Join with the per-complex baseline H3 RMSD (median over 100 samples) and correlate.
No GPU, no new sampling. Integrity: proximity is measured to TRAIN ONLY.
"""
import os, sys, csv, math, argparse
import numpy as np
import statistics as st
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + '/baseline_diffab')
from diffab.datasets.sabdab import SAbDabDataset

CA = 1  # BBHeavyAtom.CA index in pos_heavyatom

def h3_of(structure):
    """Return (h3_seq, h3_ca_coords[np Lx3]) for the heavy chain, or None."""
    h = structure.get('heavy')
    if h is None or not h.get('H3_seq'):
        return None
    seq = h['H3_seq']
    cdr = h['cdr_flag'].numpy() if hasattr(h['cdr_flag'], 'numpy') else np.asarray(h['cdr_flag'])
    # find the flag value whose residue count == len(seq) (robust to the H3 constant)
    pos = h['pos_heavyatom'].numpy() if hasattr(h['pos_heavyatom'], 'numpy') else np.asarray(h['pos_heavyatom'])
    for flagval in (3, 6, 33):  # common H3 encodings; verified by length match
        idx = np.where(cdr == flagval)[0]
        if len(idx) == len(seq) and len(seq) > 0:
            return seq, pos[idx, CA, :]
    # fallback: contiguous block matching length
    return None

def seq_identity(a, b):
    """Conservative identity: identical positions / max(len) via a simple global
    alignment (Needleman-Wunsch, match=1, mismatch=0, gap=0). Short loops → fast."""
    la, lb = len(a), len(b)
    if la == 0 or lb == 0:
        return 0.0
    dp = [[0]*(lb+1) for _ in range(la+1)]
    for i in range(1, la+1):
        ai = a[i-1]
        row, prow = dp[i], dp[i-1]
        for j in range(1, lb+1):
            row[j] = max(prow[j-1] + (1 if ai == b[j-1] else 0), prow[j], row[j-1])
    return dp[la][lb] / max(la, lb)

def kabsch_rmsd(P, Q):
    """Min RMSD after optimal superposition (P,Q: Lx3, same L)."""
    Pc = P - P.mean(0); Qc = Q - Q.mean(0)
    H = Pc.T @ Qc
    V, S, Wt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Wt.T @ V.T))
    D = np.diag([1, 1, d])
    U = Wt.T @ D @ V.T
    Pr = Pc @ U.T
    return float(np.sqrt(((Pr - Qc)**2).sum() / len(P)))

def spearman(x, y):
    n = len(x)
    def rank(v):
        order = sorted(range(n), key=lambda i: v[i])
        r = [0.0]*n; i = 0
        while i < n:
            j = i
            while j+1 < n and v[order[j+1]] == v[order[i]]: j += 1
            avg = (i+j)/2 + 1
            for k in range(i, j+1): r[order[k]] = avg
            i = j+1
        return r
    rx, ry = rank(x), rank(y)
    mx, my = sum(rx)/n, sum(ry)/n
    num = sum((rx[i]-mx)*(ry[i]-my) for i in range(n))
    den = math.sqrt(sum((rx[i]-mx)**2 for i in range(n))*sum((ry[i]-my)**2 for i in range(n)))
    return num/den if den else float('nan')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--summary', required=True)
    ap.add_argument('--processed', default='./baseline_diffab/data/processed')
    ap.add_argument('--out', default='m1_proximity.csv')
    args = ap.parse_args()

    base = os.path.dirname(os.path.abspath(__file__))
    pdir = os.path.join(base, 'baseline_diffab', 'data', 'processed')

    # per-complex baseline H3 RMSD (per-chain median over samples, divergent>25 excluded)
    rmsd_by_chain = defaultdict(list)
    with open(args.summary) as f:
        for r in csv.DictReader(f):
            if r.get('cdr') != 'H_CDR3': continue
            try: v = float(r['rmsd'])
            except: continue
            if v <= 25.0: rmsd_by_chain[r['structure']].append(v)
    base_rmsd = {k: st.median(v) for k, v in rmsd_by_chain.items() if v}

    print('Loading TRAIN split (the set the model actually saw; same-50%-cluster-as-test excluded)...')
    ds_tr = SAbDabDataset(split='train', processed_dir=pdir)
    ds_te = SAbDabDataset(split='test',  processed_dir=pdir)
    train_h3 = []
    for i in ds_tr.ids_in_split:
        r = h3_of(ds_tr.get_structure(i))
        if r: train_h3.append(r)
    print(f'  train H3s: {len(train_h3)}; test ids: {len(ds_te.ids_in_split)}')

    # bucket train H3 coords by length for the structural NN
    train_by_len = defaultdict(list)
    for seq, ca in train_h3:
        train_by_len[len(seq)].append(ca)

    rows = []
    for tid in ds_te.ids_in_split:
        r = h3_of(ds_tr.get_structure(tid))
        if r is None or tid not in base_rmsd: continue
        tseq, tca = r
        max_id = max((seq_identity(tseq, s) for s, _ in train_h3), default=0.0)
        same_len = train_by_len.get(len(tseq), [])
        min_rmsd = min((kabsch_rmsd(tca, q) for q in same_len), default=float('nan'))
        rows.append({'test_id': tid, 'h3_len': len(tseq), 'h3_seq': tseq,
                     'nn_train_seqid': round(max_id, 4),
                     'nn_train_looprmsd': round(min_rmsd, 4) if min_rmsd==min_rmsd else '',
                     'base_h3_rmsd': round(base_rmsd[tid], 4),
                     'n_samelen_train': len(same_len)})

    with open(args.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader()
        for r in rows: w.writerow(r)

    print(f'\nWrote {len(rows)} test complexes to {args.out}\n')
    print(f'{"test_id":16}{"len":>4}{"NN_seqid":>10}{"NN_loopRMSD":>13}{"base_RMSD":>11}')
    for r in sorted(rows, key=lambda x: x['nn_train_seqid']):
        print(f'{r["test_id"]:16}{r["h3_len"]:>4}{r["nn_train_seqid"]:>10.3f}'
              f'{(r["nn_train_looprmsd"] if r["nn_train_looprmsd"]!="" else float("nan")):>13.3f}{r["base_h3_rmsd"]:>11.3f}')

    seqids = [r['nn_train_seqid'] for r in rows]
    rmsds  = [r['base_h3_rmsd'] for r in rows]
    looprm = [(r['nn_train_looprmsd'] if r['nn_train_looprmsd']!='' else float('nan')) for r in rows]
    print('\n=== Proximity-dependence (H1) ===')
    print(f'  Spearman(base_H3_RMSD, NN_train_seqid)    = {spearman(rmsds, seqids):+.3f}  (expect NEGATIVE: closer train H3 -> lower RMSD)')
    valid = [(rm, lr) for rm, lr in zip(rmsds, looprm) if lr==lr]
    if len(valid) > 3:
        print(f'  Spearman(base_H3_RMSD, NN_train_loopRMSD) = {spearman([v[0] for v in valid],[v[1] for v in valid]):+.3f}  (expect POSITIVE: more distant train loop -> higher RMSD)')
    print(f'  n={len(rows)} complexes; seqid range [{min(seqids):.3f},{max(seqids):.3f}]; H3 len range [{min(r["h3_len"] for r in rows)},{max(r["h3_len"] for r in rows)}]')
    print('  NOTE: n=11 parent PDBs is the real independence unit; this is a first-look correlation, CI in M5.')

if __name__ == '__main__':
    main()
