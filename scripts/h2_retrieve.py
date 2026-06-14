#!/usr/bin/env python
"""
H2 step 1 (CPU): sequence-BLIND structural retrieval + CDR-graft template build.
For each temporal test loop, find the nearest anchor-alignable EQUAL-LENGTH train
H3 (structural, NOT by sequence), then graft: superpose the neighbor's anchor (the
+/-2 framework residues flanking H3) onto the test's anchor, apply to the neighbor's
H3 CA -> a deployable template in the test's native frame (no native H3 used).
Output per-test-id template CA coords + the realized graft-to-native RMSD (sanity).
Integrity: retrieval pool = 2022 TRAIN only; selection uses ONLY anchor geometry +
loop shape, never the test H3 or any sequence.
"""
import os, sys, csv, pickle
import numpy as np
from collections import defaultdict
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'baseline_diffab'))
sys.path.insert(0, os.getcwd())
import lmdb
from diffab.datasets.sabdab import SAbDabDataset
CA = 1
ANCHOR_K = 2  # flanking residues each side

def parts(structure):
    """Return (h3_ca [Lx3], anchor_ca [<=2K x3], res_nb-sorted) for heavy H3 + flanks."""
    h = structure.get('heavy')
    if h is None or not h.get('H3_seq'): return None
    seq=h['H3_seq']
    cdr=np.asarray(h['cdr_flag']); pos=np.asarray(h['pos_heavyatom']); resnb=np.asarray(h['res_nb'])
    idx=np.where(cdr==3)[0]
    if len(idx)!=len(seq) or len(seq)==0: return None
    order=idx[np.argsort(resnb[idx])]
    h3=pos[order,CA,:]
    # anchors: ANCHOR_K residues before first and after last H3 (by position in array)
    lo,hi=order.min(),order.max()
    pre=list(range(max(0,lo-ANCHOR_K),lo)); post=list(range(hi+1,min(len(cdr),hi+1+ANCHOR_K)))
    anc=pre+post
    if len(anc)<3: return None
    return h3, pos[anc,CA,:], seq

def kabsch_transform(P,Q):
    """Rotation+translation mapping P onto Q (both Nx3). Returns (R,tP,tQ)."""
    cP=P.mean(0); cQ=Q.mean(0); H=(P-cP).T@(Q-cQ)
    V,S,Wt=np.linalg.svd(H); d=np.sign(np.linalg.det(Wt.T@V.T))
    R=Wt.T@np.diag([1,1,d])@V.T
    return R,cP,cQ
def apply_T(X,R,cP,cQ): return (X-cP)@R.T+cQ
def rmsd(A,B): return float(np.sqrt(((A-B)**2).sum()/len(A)))

def main():
    ds=SAbDabDataset(split='train', processed_dir='./data/processed')
    # train pool: equal-length buckets of (h3_ca, anchor_ca)
    train_by_len=defaultdict(list)
    for i in ds.ids_in_split:
        r=parts(ds.get_structure(i))
        if r: train_by_len[len(r[2])].append((r[0],r[1],i))
    print('train loops with anchors:', sum(len(v) for v in train_by_len.values()))

    # temporal test loops
    tcache='./data/processed_temporal/structures.lmdb'
    tids=pickle.load(open(tcache+'-ids','rb'))
    tdb=lmdb.open(tcache, map_size=32*(1024**3), create=False, subdir=False, readonly=True, lock=False)
    def tget(i):
        with tdb.begin() as txn: return pickle.loads(txn.get(i.encode()))
    sel=[r['test_id'] for r in csv.DictReader(open('../tier1_selected.csv'))]

    templates={}; rows=[]
    for tid in sel:
        r=parts(tget(tid))
        if r is None: continue
        th3, tanc, tseq = r
        best=None
        for nh3,nanc,nid in train_by_len.get(len(tseq),[]):
            if nanc.shape!=tanc.shape: continue
            # align neighbor anchors -> test anchors (sequence-blind, anchor-only)
            R,cP,cQ=kabsch_transform(nanc,tanc)
            anc_fit=rmsd(apply_T(nanc,R,cP,cQ),tanc)           # how well anchors superpose
            graft=apply_T(nh3,R,cP,cQ)                          # neighbor H3 in test frame
            shape=rmsd(graft - graft.mean(0), th3 - th3.mean(0)) if False else None
            # selection score = anchor-fit (deployable; no native H3). Tie-break by loop self-dist.
            score=anc_fit
            if best is None or score<best[0]:
                best=(score, graft, nid, rmsd(graft,th3))      # last = graft-vs-native (sanity only)
        if best is None: continue
        templates[tid]=best[1].astype(np.float32)
        rows.append({'test_id':tid,'h3_len':len(tseq),'neighbor':best[2],
                     'anchor_fit_rmsd':round(best[0],3),'graft_vs_native_rmsd':round(best[3],3)})
    pickle.dump(templates, open('../h2_templates.pkl','wb'))
    with open('../h2_retrieve.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0].keys())); w.writeheader()
        for r in rows: w.writerow(r)
    print(f'built {len(templates)} grafted templates -> h2_templates.pkl')
    gn=[r['graft_vs_native_rmsd'] for r in rows]; af=[r['anchor_fit_rmsd'] for r in rows]
    import statistics as st
    print(f'anchor-fit RMSD: median {st.median(af):.2f}A (good superposition if small)')
    print(f'graft-vs-native H3 RMSD: median {st.median(gn):.2f}A, range [{min(gn):.2f},{max(gn):.2f}]')
    print('  (sanity: the template is a real structural guess; not equal to native, by design)')

if __name__=='__main__': main()
