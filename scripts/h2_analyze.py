#!/usr/bin/env python
"""
H2 analysis: paired comparison of DiffAb baseline vs the structural-template prior
on the 100 temporal loops, at partial_t in {30,15}. Tests whether the train-free
structural prior recovers RMSD specifically for loops where a good structural
neighbor exists in training — the CAUSAL complement to the +0.34 structural-
proximity correlation (M1c).

Inputs (all local, repro/results/):
  summary_tier1.csv        baseline (100 samples/struct)
  h2_full_pt30.csv         H2 partial_t=30
  h2_full_pt15.csv         H2 partial_t=15
  h2_retrieve.csv          per-struct template quality (graft_vs_native, anchor_fit)
  tier1_temporal_pool.csv  per-struct proximity (nn_train_looprmsd, h3_len)
"""
import csv, math, statistics as st
from collections import defaultdict
R='repro/results/'

def med_by_struct(path):
    d=defaultdict(list)
    for r in csv.DictReader(open(path)):
        if r['cdr']=='H_CDR3':
            try: v=float(r['rmsd'])
            except: continue
            if v<=25: d[r['structure']].append(v)
    return {k:st.median(v) for k,v in d.items() if v}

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
    n=len(x)
    if n<3: return float('nan')
    mx=sum(x)/n; my=sum(y)/n
    nu=sum((x[i]-mx)*(y[i]-my) for i in range(n)); de=math.sqrt(sum((a-mx)**2 for a in x)*sum((b-my)**2 for b in y))
    return nu/de if de else float('nan')
def sp(x,y): return pear(rank(x),rank(y))

def main():
    base=med_by_struct(R+'summary_tier1.csv')
    graft={r['test_id']:float(r['graft_vs_native_rmsd']) for r in csv.DictReader(open(R+'h2_retrieve.csv'))}
    prox={r['test_id']:{'loop':float(r['nn_train_looprmsd']) if r['nn_train_looprmsd'] else float('nan'),
                        'len':int(r['h3_len'])}
          for r in csv.DictReader(open(R+'tier1_temporal_pool.csv'))}
    for pt in (30,15):
        h2=med_by_struct(R+f'h2_full_pt{pt}.csv')
        ids=[i for i in base if i in h2 and i in graft]
        print(f'\n########## partial_t={pt}  (n={len(ids)}) ##########')
        impr=[base[i]-h2[i] for i in ids]   # positive = H2 better
        print(f'  net median improvement (baseline - H2): {st.median(impr):+.3f} A  (mean {sum(impr)/len(impr):+.3f})')
        print(f'  structures improved >0.5A: {sum(1 for x in impr if x>0.5)}; worsened >0.5A: {sum(1 for x in impr if x<-0.5)}')
        # stratify by template quality
        gq=[graft[i] for i in ids]
        print(f'  Spearman(improvement, template graft_vs_native) = {sp(impr,gq):+.3f}  (NEGATIVE expected: good template -> more improvement)')
        # among GOOD templates only
        good=[i for i in ids if graft[i]<2.0]
        if good:
            gi=[base[i]-h2[i] for i in good]
            print(f'  GOOD-template subset (graft<2A, n={len(good)}): net median improvement {st.median(gi):+.3f} A; '
                  f'improved>0.5: {sum(1 for x in gi if x>0.5)}')
        bad=[i for i in ids if graft[i]>=2.0]
        if bad:
            bi=[base[i]-h2[i] for i in bad]
            print(f'  bad-template subset  (graft>=2A, n={len(bad)}): net median improvement {st.median(bi):+.3f} A')
        # GATED (oracle gate = apply only to good templates, else baseline)
        gated=[ (h2[i] if graft[i]<2.0 else base[i]) for i in ids]
        gated_impr=st.median([base[i]-gated[k] for k,i in enumerate(ids)])
        print(f'  ORACLE-GATED net median improvement (apply only if graft<2A): {gated_impr:+.3f} A '
              f'(upper bound; deployable gate is future work)')

if __name__=='__main__':
    main()
