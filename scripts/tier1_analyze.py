#!/usr/bin/env python
"""
Tier-1 analysis: join the 100-loop temporal sampling RMSD with the proximity pool,
then run the prereg H1 residual test — length-controlled partial Spearman, the
within-length-bin analysis (now identifiable), and bootstrap CIs over distinct loops.
Independence unit = distinct H3 loop (the temporal set is 1 chain per loop by construction).
"""
import csv, math, random, statistics as st, argparse
from collections import defaultdict
random.seed(2022)

def binname(L):
    if L<=10: return 'short'
    if L<=15: return 'med'
    if L<=20: return 'long'
    return 'vlong'
def rank(v):
    n=len(v); o=sorted(range(n),key=lambda i:v[i]); r=[0.0]*n; i=0
    while i<n:
        j=i
        while j+1<n and v[o[j+1]]==v[o[i]]: j+=1
        a=(i+j)/2+1
        for k in range(i,j+1): r[o[k]]=a
        i=j+1
    return r
def pear(x,y):
    n=len(x); 
    if n<2: return float('nan')
    mx=sum(x)/n; my=sum(y)/n
    nu=sum((x[i]-mx)*(y[i]-my) for i in range(n)); de=math.sqrt(sum((a-mx)**2 for a in x)*sum((b-my)**2 for b in y))
    return nu/de if de else 0.0
def sp(x,y): return pear(rank(x),rank(y))
def partial(x,y,z):
    rx,ry,rz=rank(x),rank(y),rank(z); rxy,rxz,ryz=pear(rx,ry),pear(rx,rz),pear(ry,rz)
    d=(1-rxz**2)*(1-ryz**2)
    return (rxy-rxz*ryz)/math.sqrt(d) if d>0 else float('nan')
def boot_partial(x,y,z,B=3000):
    n=len(x); vals=[]
    for _ in range(B):
        idx=[random.randrange(n) for _ in range(n)]
        try:
            v=partial([x[i] for i in idx],[y[i] for i in idx],[z[i] for i in idx])
            if v==v: vals.append(v)
        except: pass
    vals.sort()
    lo=vals[int(0.025*len(vals))]; hi=vals[int(0.975*len(vals))]
    return lo,hi

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--summary', required=True)
    ap.add_argument('--pool', default='tier1_temporal_pool.csv')
    args=ap.parse_args()
    # proximity by test_id
    prox={}
    for r in csv.DictReader(open(args.pool)):
        prox[r['test_id']]={'len':int(r['h3_len']),'seq':r['h3_seq'],
            'seqid':float(r['nn_train_seqid']),
            'loop':float(r['nn_train_looprmsd']) if r['nn_train_looprmsd'] else float('nan')}
    # per-chain median RMSD (divergent>25 excluded)
    rm=defaultdict(list)
    for r in csv.DictReader(open(args.summary)):
        if r.get('cdr')!='H_CDR3': continue
        try: v=float(r['rmsd'])
        except: continue
        if v<=25.0: rm[r['structure']].append(v)
    rows=[]
    for tid,vs in rm.items():
        if tid in prox and vs:
            p=prox[tid]; rows.append({'id':tid,'len':p['len'],'seq':p['seq'],
                'seqid':p['seqid'],'loop':p['loop'],'rmsd':st.median(vs),'ndiv':sum(1 for r in rm[tid] if r>25)})
    print(f'Tier-1 analyzed complexes: {len(rows)} (distinct loops: {len(set(r["seq"] for r in rows))})')
    L=[r['len'] for r in rows]; S=[r['seqid'] for r in rows]; LP=[r['loop'] for r in rows]; R=[r['rmsd'] for r in rows]
    print('\n=== Length & raw proximity ===')
    print(f'  RMSD vs length:    {sp(R,L):+.3f}')
    print(f'  RMSD vs seqid:     {sp(R,S):+.3f}   (raw)')
    print(f'  RMSD vs loopRMSD:  {sp(R,LP):+.3f}   (raw)')
    print(f'  length vs seqid:   {sp(L,S):+.3f}   (decorrelated by design; Tier-0 was -0.77)')
    print('\n=== H1 residual test: length-controlled partial Spearman (n=%d distinct loops) ===' % len(rows))
    ps=partial(R,S,L); lo,hi=boot_partial(R,S,L)
    print(f'  RMSD vs seqid | length    = {ps:+.3f}  95%CI [{lo:+.3f},{hi:+.3f}]  {"EXCLUDES 0" if lo*hi>0 else "spans 0"}')
    pl=partial(R,LP,L); lo2,hi2=boot_partial(R,LP,L)
    print(f'  RMSD vs loopRMSD | length = {pl:+.3f}  95%CI [{lo2:+.3f},{hi2:+.3f}]  {"EXCLUDES 0" if lo2*hi2>0 else "spans 0"}')
    print('\n=== Within-length-bin proximity (the prereg test; now identifiable) ===')
    bins=defaultdict(list)
    for r in rows: bins[binname(r['len'])].append(r)
    for b in ['short','med','long','vlong']:
        it=bins[b]
        if len(it)<5: 
            print(f'  {b:6}: n={len(it)} (<5, descriptive only)'); continue
        rs=[x['rmsd'] for x in it]; ss=[x['seqid'] for x in it]; ll=[x['loop'] for x in it]
        print(f'  {b:6}: n={len(it):3d}  RMSDvsSeqid={sp(rs,ss):+.3f}  RMSDvsLoop={sp(rs,ll):+.3f}  seqid[{min(ss):.2f},{max(ss):.2f}]')
    print('\nNOTE: expected signs if proximity matters — seqid NEGATIVE (closer->lower RMSD), loopRMSD POSITIVE.')

if __name__=='__main__':
    main()
