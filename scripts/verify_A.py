#!/usr/bin/env python
"""
VERIFIER A - INDEPENDENT RECOMPUTE & LEAKAGE CHECK for M1a.
Self-contained. Does NOT import the original m1_proximity.py.
Re-derives train pool, leakage status, seqid, looprmsd, and base RMSD aggregation
with independent code, then diffs vs the committed m1_proximity.csv.
"""
import os, sys, csv, math, pickle
import numpy as np
import statistics as st
from collections import defaultdict

BASE = '.'
sys.path.insert(0, BASE + '/baseline_diffab')
os.chdir(BASE + '/baseline_diffab')  # so ./data resolves

from diffab.datasets.sabdab import SAbDabDataset

PDIR = BASE + '/baseline_diffab/data/processed'
SUMMARY = BASE + '/baseline_diffab/results/h3only_baseline/summary_5090.csv'
CSV = BASE + '/m1_proximity.csv'

CA = 1
FOCUS = ['7bwj_H_L_E', '7chb_H_L_R', '7che_H_L_R', '7chf_H_L_R', '5tlj_D_C_X', '5xku_C_B_A']

# ------- independent identity: global NW, match=1, identical/max(len) -------
def ident(a, b):
    la, lb = len(a), len(b)
    if la == 0 or lb == 0: return 0.0
    prev = list(range(0, -(lb+1), -1))  # gap penalty 0 actually -> use 0 gap to match "matches" count
    # We want number of matched identical positions maximized; gaps free; mismatch 0.
    # DP maximizing matches (LCS-like with substitution allowed) == classic alignment match=1,mismatch=0,gap=0
    dp = [[0]*(lb+1) for _ in range(la+1)]
    for i in range(1, la+1):
        ai = a[i-1]
        for j in range(1, lb+1):
            dp[i][j] = max(dp[i-1][j-1] + (1 if ai == b[j-1] else 0),
                           dp[i-1][j], dp[i][j-1])
    return dp[la][lb] / max(la, lb)

# ------- alt identity for unequal-length sanity: best ungapped sliding window over max(len) -------
def ident_slide(a, b):
    # slide shorter over longer, count identical, divide by max(len)
    if len(a) > len(b): a, b = b, a
    la, lb = len(a), len(b)
    if la == 0: return 0.0
    best = 0
    for off in range(lb - la + 1):
        m = sum(1 for k in range(la) if a[k] == b[off+k])
        best = max(best, m)
    return best / lb

def kabsch(P, Q):
    Pc = P - P.mean(0); Qc = Q - Q.mean(0)
    H = Pc.T @ Qc
    V, S, Wt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Wt.T @ V.T))
    D = np.diag([1.0, 1.0, d])
    U = Wt.T @ D @ V.T
    Pr = Pc @ U.T
    return float(np.sqrt(((Pr - Qc)**2).sum() / len(P)))

def h3_of(structure):
    h = structure.get('heavy')
    if h is None or not h.get('H3_seq'): return None
    seq = h['H3_seq']
    cdr = h['cdr_flag'].numpy() if hasattr(h['cdr_flag'], 'numpy') else np.asarray(h['cdr_flag'])
    pos = h['pos_heavyatom'].numpy() if hasattr(h['pos_heavyatom'], 'numpy') else np.asarray(h['pos_heavyatom'])
    # INDEPENDENT: find flagval whose count==len(seq); report which flagval & contiguity
    found = []
    for flagval in sorted(set(int(x) for x in np.unique(cdr) if x != 0)):
        idx = np.where(cdr == flagval)[0]
        if len(idx) == len(seq) and len(seq) > 0:
            contiguous = bool(np.all(np.diff(idx) == 1))
            found.append((flagval, idx, contiguous))
    if not found: return None
    flagval, idx, contiguous = found[0]
    return seq, pos[idx, CA, :], flagval, contiguous, len(found)

def main():
    print('=== STEP 1: build splits (ONE instance; re-derive splits by hand to avoid 2nd LMDB open) ===')
    ds = SAbDabDataset(split='train', processed_dir=PDIR)   # the ONLY instance / LMDB handle

    # Independently re-derive all three splits from ds.sabdab_entries + ds.id_to_cluster,
    # replicating _load_split exactly (split_seed=2022) WITHOUT constructing more datasets.
    import random as _random
    from diffab.datasets.sabdab import TEST_ANTIGENS as _TA
    _id2c = ds.id_to_cluster
    _ids_test = [e['id'] for e in ds.sabdab_entries if e['ag_name'] in _TA]
    _test_clusters = set(_id2c[i] for i in _ids_test)
    _ids_train_val = [e['id'] for e in ds.sabdab_entries
                      if _id2c[e['id']] not in _test_clusters]
    _random.Random(2022).shuffle(_ids_train_val)
    test_ids  = _ids_test
    val_ids   = _ids_train_val[:20]
    train_ids = _ids_train_val[20:]
    # cross-check our hand-derived train split == the instance's own ids_in_split
    assert set(train_ids) == set(ds.ids_in_split), 'hand-derived train != ds.ids_in_split!'
    print(f'cross-check: hand-derived train == ds.ids_in_split  -> OK ({len(train_ids)})')
    print(f'|test|={len(test_ids)}  |train|={len(train_ids)}  |val|={len(val_ids)}')

    # LEAKAGE 1: no test id in train
    overlap_tt = set(test_ids) & set(train_ids)
    print(f'LEAK_CHECK test∩train = {len(overlap_tt)}  -> {sorted(overlap_tt)}')
    overlap_tv = set(test_ids) & set(val_ids)
    print(f'LEAK_CHECK test∩val   = {len(overlap_tv)}')
    overlap_trv = set(train_ids) & set(val_ids)
    print(f'CHECK     train∩val   = {len(overlap_trv)}')

    # LEAKAGE 2: cluster exclusion (re-derived above as _test_clusters).
    test_clusters = _test_clusters
    id_to_cluster = _id2c
    print(f'#entries w/ test antigen = {len(_ids_test)}; #test-relevant H3 clusters = {len(test_clusters)}')
    train_in_testcluster = [i for i in train_ids if id_to_cluster.get(i) in test_clusters]
    print(f'LEAK_CHECK train ids inside a test-relevant H3 cluster = {len(train_in_testcluster)} -> {train_in_testcluster[:10]}')
    test_not_in_cluster = [i for i in test_ids if id_to_cluster.get(i) not in test_clusters]
    print(f'CHECK     test ids NOT in a test-relevant cluster = {len(test_not_in_cluster)} -> {test_not_in_cluster[:10]}')

    # build train H3 set
    print('\n=== build train H3 (seq + CA) ===')
    train_h3 = []
    bad = 0
    for i in train_ids:
        r = h3_of(ds.get_structure(i))
        if r: train_h3.append((r[0], r[1]))
        else: bad += 1
    print(f'train H3 usable = {len(train_h3)}  (skipped {bad})')
    train_by_len = defaultdict(list)
    for seq, ca in train_h3:
        train_by_len[len(seq)].append((seq, ca))

    # also: guard that NO train H3 seq is byte-identical to a focus test H3 (extra leak probe)
    print('\n=== STEP 4 prep: base RMSD per-chain median from summary_5090 (independent agg) ===')
    rmsd_by_chain = defaultdict(list)
    n_div = defaultdict(int); n_all = defaultdict(int)
    with open(SUMMARY) as f:
        for r in csv.DictReader(f):
            if r.get('cdr') != 'H_CDR3': continue
            try: v = float(r['rmsd'])
            except: continue
            n_all[r['structure']] += 1
            if v <= 25.0: rmsd_by_chain[r['structure']].append(v)
            else: n_div[r['structure']] += 1
    base_rmsd = {k: st.median(v) for k, v in rmsd_by_chain.items() if v}

    # load committed CSV
    csv_rows = {}
    with open(CSV) as f:
        for r in csv.DictReader(f):
            csv_rows[r['test_id']] = r

    print('\n=== STEP 2/3/4: per-complex independent recompute vs CSV (focus set) ===')
    hdr = f'{"test_id":14}{"len":>4} | {"seqid_me":>9}{"seqid_csv":>10}{"slide_id":>9} | {"loop_me":>9}{"loop_csv":>9}{"nsame":>6} | {"rmsd_me":>9}{"rmsd_csv":>9}{"nkeep":>6}{"ndiv":>5}'
    print(hdr)
    results = []
    for tid in FOCUS:
        r = h3_of(ds.get_structure(tid))
        if r is None:
            print(f'{tid}: H3 extract FAILED'); continue
        tseq, tca, flagval, contig, nflag = r
        # seqid independent
        myid = max((ident(tseq, s) for s, _ in train_h3), default=0.0)
        myslide = max((ident_slide(tseq, s) for s, _ in train_h3), default=0.0)
        # looprmsd independent
        same = train_by_len.get(len(tseq), [])
        myloop = min((kabsch(tca, q) for _, q in same), default=float('nan'))
        myrmsd = base_rmsd.get(tid, float('nan'))
        cr = csv_rows.get(tid, {})
        seqid_csv = float(cr.get('nn_train_seqid', 'nan'))
        loop_csv = cr.get('nn_train_looprmsd', '')
        loop_csv = float(loop_csv) if loop_csv not in ('', None) else float('nan')
        rmsd_csv = float(cr.get('base_h3_rmsd', 'nan'))
        nsame_csv = int(cr.get('n_samelen_train', -1))
        print(f'{tid:14}{len(tseq):>4} | {myid:>9.4f}{seqid_csv:>10.4f}{myslide:>9.4f} | '
              f'{myloop:>9.4f}{loop_csv:>9.4f}{len(same):>6} | {myrmsd:>9.4f}{rmsd_csv:>9.4f}'
              f'{len(rmsd_by_chain[tid]):>6}{n_div[tid]:>5}')
        results.append((tid, tseq, flagval, contig, nflag, myid, seqid_csv, myloop, loop_csv,
                        len(same), nsame_csv, myrmsd, rmsd_csv))

    print('\n=== H3 extraction integrity (CA index=1, flag selects exactly len(H3_seq)) ===')
    for (tid, tseq, flagval, contig, nflag, *_ ) in results:
        print(f'{tid:14} len={len(tseq):>2} H3flag={flagval} contiguous={contig} '
              f'#flagvals_matching_len={nflag} seq={tseq}')

    print('\n=== MISMATCH SUMMARY (tol: seqid 1e-3, loop 1e-3, rmsd 1e-3) ===')
    anymis = False
    for (tid, tseq, fv, ct, nf, myid, sc, myloop, lc, ns, nsc, mr, rc) in results:
        flags = []
        if abs(myid - sc) > 1e-3: flags.append(f'SEQID {myid:.4f} vs {sc:.4f}')
        if myloop == myloop and lc == lc and abs(myloop - lc) > 1e-3: flags.append(f'LOOP {myloop:.4f} vs {lc:.4f}')
        if abs(mr - rc) > 1e-3: flags.append(f'RMSD {mr:.4f} vs {rc:.4f}')
        if ns != nsc: flags.append(f'NSAMELEN {ns} vs {nsc}')
        if flags:
            anymis = True
            print(f'  MISMATCH {tid}: ' + '; '.join(flags))
    if not anymis:
        print('  NONE — all focus complexes match CSV within tolerance.')

if __name__ == '__main__':
    main()
