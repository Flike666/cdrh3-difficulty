#!/usr/bin/env python
"""Task 3 (composition confounds) + Task 5 (leakage/validity) using local sabdab_summary_all.tsv."""
import csv, datetime
import numpy as np
from scipy import stats
from collections import defaultdict

RES = "./repro/results/"
TSV = "./repro/results/test_pdb_meta_current.tsv"
CUTOFF = datetime.datetime(2022, 9, 28)

# ---- rebuild analysis rows (same as independent) ----
pool = {}
for r in csv.DictReader(open(RES+"tier1_temporal_pool.csv")):
    pool[r['test_id']] = dict(L=int(r['h3_len']), seqid=float(r['nn_train_seqid']),
        loop=float(r['nn_train_looprmsd']) if r['nn_train_looprmsd'] else np.nan,
        pool=int(r['n_samelen_train']))
from collections import defaultdict as dd
rm = dd(list)
for r in csv.DictReader(open(RES+"summary_tier1.csv")):
    if r.get('cdr') != 'H_CDR3': continue
    try: v=float(r['rmsd'])
    except: continue
    if v>25.0: continue
    rm[r['structure']].append(v)
rows=[]
for tid in rm:
    if tid in pool and rm[tid]:
        parts=tid.split('_'); p=pool[tid]
        rows.append(dict(id=tid, pdb=parts[0].lower(),
            hchain=parts[1] if len(parts)>1 else '',
            lchain_id=parts[2] if len(parts)>2 else '', L=p['L'],
            seqid=p['seqid'], loop=p['loop'], pool=p['pool'], rmsd=float(np.median(rm[tid]))))

# ---- index summary by (pdb, Hchain) and by pdb ----
meta = defaultdict(list)
meta_hc = {}
for r in csv.DictReader(open(TSV), delimiter='\t'):
    pdb=r['pdb'].strip().lower(); meta[pdb].append(r)
    meta_hc[(pdb, (r.get('Hchain','') or '').strip())]=r

def parse_res(x):
    try: return float(str(x).split(',')[0])
    except: return np.nan
def parse_date(x):
    for fmt in ('%m/%d/%y','%Y-%m-%d','%m/%d/%Y'):
        try: return datetime.datetime.strptime(x.strip(), fmt)
        except: pass
    return None

# attach metadata; for date/resolution take the row for this pdb (they share)
matched=0; post=0; pre=[]
for r in rows:
    m = meta_hc.get((r['pdb'], r['hchain']))
    if m is None:
        ms = meta.get(r['pdb'], [])
        m = ms[0] if ms else None
    if m is None:
        r['date']=None; r['res']=np.nan; r['agtype']=''; r['scfv']=''; r['method']=''
        continue
    matched+=1
    d=parse_date(m.get('date',''))
    r['date']=d
    r['res']=parse_res(m.get('resolution',''))
    r['agtype']=(m.get('antigen_type','') or '').strip().lower()
    r['scfv']=(m.get('scfv','') or '').strip().lower()
    r['method']=(m.get('method','') or '').strip()
    r['lchain']=(m.get('Lchain','') or '').strip()
    if d is not None:
        if d > CUTOFF: post+=1
        else: pre.append((r['pdb'], d))

print(f"=== TASK 5: leakage/validity ===")
print(f"rows: {len(rows)}; matched in summary_all: {matched}")
print(f"post-cutoff (>2022-09-28): {post}; pre-or-equal cutoff: {len(pre)}")
if pre:
    print("  PRE-CUTOFF offenders (potential leakage):", pre[:10])
else:
    print("  all dated test PDBs are post-cutoff (no leakage by date)")
# date range
dts=[r['date'] for r in rows if r.get('date')]
if dts:
    print(f"  date range: {min(dts).date()} .. {max(dts).date()}")
# spot check 3
print("  spot-check 3 PDBs:")
for r in rows[:3]:
    print(f"    {r['id']}  pdb={r['pdb']} date={r['date'].date() if r.get('date') else 'NA'} res={r['res']} agtype='{r['agtype']}' scfv='{r['scfv']}' Lchain='{r.get('lchain','')}'")

# ---- nanobody check: nanobody = no light chain ----
nb = [r for r in rows if r.get('lchain','')=='' ]
print(f"\n  putative nanobodies (no Lchain in summary): {len(nb)}  ids: {[r['id'] for r in nb][:10]}")

print("\n=== TASK 3: composition confounds ===")
R=np.array([r['rmsd'] for r in rows]); L=np.array([r['L'] for r in rows],float)
LP=np.array([r['loop'] for r in rows])

def partial_spearman(x,y,*covs):
    rx=stats.rankdata(x); ry=stats.rankdata(y)
    Z=np.column_stack([np.ones(len(x))]+[stats.rankdata(c) for c in covs])
    bx=np.linalg.lstsq(Z,rx,rcond=None)[0]; by=np.linalg.lstsq(Z,ry,rcond=None)[0]
    return stats.pearsonr(rx-Z@bx, ry-Z@by)[0]

# (a) resolution
mask=np.array([np.isfinite(r['res']) for r in rows])
res=np.array([r['res'] for r in rows])
print(f"(a) resolution: available for {mask.sum()}/{len(rows)}")
if mask.sum()>10:
    print(f"    Spearman(loop, res)            : {stats.spearmanr(LP[mask], res[mask]).statistic:+.3f}")
    print(f"    Spearman(RMSD, res | length)   : {partial_spearman(R[mask], res[mask], L[mask]):+.3f}")
    print(f"    partial(RMSD, loop | length,res): {partial_spearman(R[mask], LP[mask], L[mask], res[mask]):+.3f}")

# (d) deposition year (continuous days since cutoff)
yr=np.array([ (r['date']-CUTOFF).days if r.get('date') else np.nan for r in rows])
mask=np.isfinite(yr)
print(f"(d) deposition recency: available for {mask.sum()}")
if mask.sum()>10:
    print(f"    Spearman(loop, days_since_cutoff): {stats.spearmanr(LP[mask], yr[mask]).statistic:+.3f}")
    print(f"    partial(RMSD, loop | length,date): {partial_spearman(R[mask], LP[mask], L[mask], yr[mask]):+.3f}")

# (b) nanobody indicator
nbflag=np.array([1.0 if r.get('lchain','')=='' else 0.0 for r in rows])
print(f"(b) nanobody indicator: n_nb={int(nbflag.sum())}")
if 0 < nbflag.sum() < len(rows):
    print(f"    Spearman(loop, nb)             : {stats.spearmanr(LP, nbflag).statistic:+.3f}")
    print(f"    partial(RMSD, loop | length,nb): {partial_spearman(R, LP, L, nbflag):+.3f}")
    # also drop nanobodies
    keep=nbflag==0
    print(f"    drop nanobodies (n={int(keep.sum())}): partial(RMSD,loop|length)={partial_spearman(R[keep],LP[keep],L[keep]):+.3f}")

# (c) antigen type
ags=defaultdict(int)
for r in rows: ags[r.get('agtype','')]+=1
print(f"(c) antigen_type distribution: {dict(ags)}")
prot=np.array([1.0 if 'protein' in r.get('agtype','') else 0.0 for r in rows])
if 0 < prot.sum() < len(rows):
    print(f"    Spearman(loop, is_protein_ag)        : {stats.spearmanr(LP, prot).statistic:+.3f}")
    print(f"    partial(RMSD, loop | length,proteinAg): {partial_spearman(R, LP, L, prot):+.3f}")
