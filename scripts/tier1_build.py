#!/usr/bin/env python
"""
Tier-1 T1.0 (CPU): preprocess post-cutoff (>2022-09-28) SAbDab structures into a
temporal-holdout LMDB, then compute each temporal-test H3's proximity to the 2022
TRAIN set the frozen DiffAb actually saw. Output a full temporal pool table.
No GPU. Proximity defined exactly as M1a (nn seqid + nn equal-length loop CA-RMSD).
"""
import os, sys, csv, datetime, pickle, subprocess
import numpy as np
from collections import defaultdict
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'baseline_diffab'))
sys.path.insert(0, os.getcwd())
import lmdb, joblib
from diffab.datasets.sabdab import (SAbDabDataset, preprocess_sabdab_structure,
    ALLOWED_AG_TYPES, RESOLUTION_THRESHOLD, nan_to_empty_string, nan_to_none,
    split_sabdab_delimited_str, parse_sabdab_resolution)

CUTOFF = datetime.datetime(2022,9,28)
CA = 1
TPROC = './data/processed_temporal'
os.makedirs(TPROC, exist_ok=True)
on_disk = set(f[:-4] for f in os.listdir('./data/all_structures/chothia') if f.endswith('.pdb'))

# 1. parse current summary, keep post-cutoff entries whose PDB is on disk + passes filters
entries=[]
with open('./data/sabdab_summary_current.tsv') as f:
    for row in csv.DictReader(f, delimiter='\t'):
        d=row.get('date','').strip(); pdb=row.get('pdb','').strip()
        if not d or not pdb or pdb not in on_disk: continue
        try: dt=datetime.datetime.strptime(d,'%m/%d/%y')
        except: continue
        if dt<=CUTOFF: continue
        res=parse_sabdab_resolution(row['resolution'])
        agt=nan_to_none(row['antigen_type'])
        if not ((agt in ALLOWED_AG_TYPES or agt is None) and res is not None and res<=RESOLUTION_THRESHOLD):
            continue
        eid="{}_{}_{}_{}".format(pdb, nan_to_empty_string(row['Hchain']),
            nan_to_empty_string(row['Lchain']),
            ''.join(split_sabdab_delimited_str(nan_to_empty_string(row['antigen_chain']))))
        entries.append({'id':eid,'pdbcode':pdb,'H_chain':nan_to_none(row['Hchain']),
            'L_chain':nan_to_none(row['Lchain']),
            'ag_chains':split_sabdab_delimited_str(nan_to_empty_string(row['antigen_chain'])),
            'ag_type':agt,'ag_name':nan_to_none(row['antigen_name']),'date':dt,
            'resolution':res,'method':row['method'],'scfv':row.get('scfv','')})
print(f'post-cutoff filtered entries: {len(entries)}')

# 2. preprocess into temporal LMDB (reuse DiffAb's per-structure preprocessing)
cache=os.path.join(TPROC,'structures.lmdb')
if not os.path.exists(cache):
    tasks=[{'id':e['id'],'entry':e,'pdb_path':os.path.join('./data/all_structures/chothia',e['pdbcode']+'.pdb')}
           for e in entries if os.path.exists(os.path.join('./data/all_structures/chothia',e['pdbcode']+'.pdb'))]
    print(f'preprocessing {len(tasks)} structures...')
    data_list=joblib.Parallel(n_jobs=max(joblib.cpu_count()//2,1))(
        joblib.delayed(preprocess_sabdab_structure)(t) for t in tasks)
    db=lmdb.open(cache, map_size=32*(1024**3), create=True, subdir=False, readonly=False)
    ids=[]
    with db.begin(write=True) as txn:
        for d in data_list:
            if d is None: continue
            ids.append(d['id']); txn.put(d['id'].encode(), pickle.dumps(d))
    pickle.dump(ids, open(cache+'-ids','wb'))
    print(f'temporal LMDB written: {len(ids)} structures')

tids=pickle.load(open(cache+'-ids','rb'))
tdb=lmdb.open(cache, map_size=32*(1024**3), create=False, subdir=False, readonly=True, lock=False)
def tget(i):
    with tdb.begin() as txn: return pickle.loads(txn.get(i.encode()))

def h3(s):
    h=s.get('heavy')
    if h is None or not h.get('H3_seq'): return None
    seq=h['H3_seq']; cdr=np.asarray(h['cdr_flag']); pos=np.asarray(h['pos_heavyatom'])
    idx=np.where(cdr==3)[0]
    if len(idx)!=len(seq) or len(seq)==0: return None
    return seq, pos[idx,CA,:]

# 3. TRAIN set = the 2022 train split the frozen model saw
ds_tr=SAbDabDataset(split='train', processed_dir='./data/processed')
train_h3=[]
for i in ds_tr.ids_in_split:
    r=h3(ds_tr.get_structure(i))
    if r: train_h3.append(r)
train_by_len=defaultdict(list)
for seq,ca in train_h3: train_by_len[len(seq)].append(ca)
print(f'train H3s (2022, model-saw): {len(train_h3)}')

def seqid(a,b):
    la,lb=len(a),len(b)
    if la==0 or lb==0: return 0.0
    dp=[[0]*(lb+1) for _ in range(la+1)]
    for i in range(1,la+1):
        ai=a[i-1]; row=dp[i]; pr=dp[i-1]
        for j in range(1,lb+1): row[j]=max(pr[j-1]+(1 if ai==b[j-1] else 0),pr[j],row[j-1])
    return dp[la][lb]/max(la,lb)
def kabsch(P,Q):
    Pc=P-P.mean(0); Qc=Q-Q.mean(0); H=Pc.T@Qc
    V,S,Wt=np.linalg.svd(H); d=np.sign(np.linalg.det(Wt.T@V.T))
    U=Wt.T@np.diag([1,1,d])@V.T; return float(np.sqrt(((Pc@U.T-Qc)**2).sum()/len(P)))

# 4. proximity for every temporal test H3
rows=[]
for tid in tids:
    r=h3(tget(tid))
    if r is None: continue
    tseq,tca=r
    mid=max((seqid(tseq,s) for s,_ in train_h3), default=0.0)
    sl=train_by_len.get(len(tseq),[])
    mr=min((kabsch(tca,q) for q in sl), default=float('nan'))
    rows.append({'test_id':tid,'h3_len':len(tseq),'h3_seq':tseq,
                 'nn_train_seqid':round(mid,4),
                 'nn_train_looprmsd':round(mr,4) if mr==mr else '',
                 'n_samelen_train':len(sl)})
out='../tier1_temporal_pool.csv'
with open(out,'w',newline='') as f:
    w=csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader()
    for r in rows: w.writerow(r)
print(f'\nTemporal pool: {len(rows)} distinct test complexes -> {out}')
# quick adequacy read
import statistics as st
distinct=set(r['h3_seq'] for r in rows)
def binname(L): return 'short' if L<=10 else 'med' if L<=15 else 'long' if L<=20 else 'vlong'
bin_loops=defaultdict(set)
for r in rows: bin_loops[binname(r['h3_len'])].add(r['h3_seq'])
print('distinct loops:', len(distinct))
print('per-bin distinct loops:', {b:len(bin_loops[b]) for b in ['short','med','long','vlong']})
sid=[r['nn_train_seqid'] for r in rows]
print(f'seqid range: [{min(sid):.3f},{max(sid):.3f}]; below 0.56: {sum(1 for x in sid if x<0.56)}; below 0.4: {sum(1 for x in sid if x<0.4)}')
