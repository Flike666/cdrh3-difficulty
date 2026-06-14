import csv, math
from collections import defaultdict

BASE='./repro/results/'

def load_per_sample(fn):
    d=defaultdict(list)
    with open(BASE+fn) as f:
        for r in csv.DictReader(f):
            d[r['structure']].append(float(r['rmsd']))
    return d

def median(xs):
    s=sorted(xs); n=len(s)
    if n==0: return float('nan')
    if n%2: return s[n//2]
    return 0.5*(s[n//2-1]+s[n//2])

base=load_per_sample('summary_tier1.csv')
pt30=load_per_sample('h2_full_pt30.csv')
pt15=load_per_sample('h2_full_pt15.csv')

# medians per structure
bmed={k:median(v) for k,v in base.items()}
m30={k:median(v) for k,v in pt30.items()}
m15={k:median(v) for k,v in pt15.items()}

def analyze(hm, name):
    keys=[k for k in bmed if k in hm]
    imps=[]  # improvement = baseline - h2 (positive=better)
    pairs={}
    for k in keys:
        imp=bmed[k]-hm[k]
        imps.append(imp)
        pairs[k]=imp
    net_med=median(imps)
    improved=sum(1 for k in keys if pairs[k]>0.5)
    worsened=sum(1 for k in keys if pairs[k]<-0.5)
    print(f'\n=== {name} ===  n={len(keys)}')
    print(f'  net MEDIAN improvement (base-h2): {net_med:+.3f}  (negative=worse)')
    print(f'  mean improvement: {sum(imps)/len(imps):+.3f}')
    print(f'  improved >0.5A: {improved}   worsened >0.5A: {worsened}')
    # also median of baseline medians vs h2 medians directly
    print(f'  median(base medians)={median([bmed[k] for k in keys]):.3f}  median(h2 medians)={median([hm[k] for k in keys]):.3f}')
    return pairs

p30=analyze(m30,'pt30')
p15=analyze(m15,'pt15')

# load retrieve & proximity
graft={}
with open(BASE+'h2_retrieve.csv') as f:
    for r in csv.DictReader(f):
        graft[r['test_id']]=float(r['graft_vs_native_rmsd'])
prox={}
with open(BASE+'tier1_temporal_pool.csv') as f:
    for r in csv.DictReader(f):
        prox[r['test_id']]=float(r['nn_train_looprmsd'])

def spearman(xs,ys):
    n=len(xs)
    def rank(a):
        order=sorted(range(n), key=lambda i:a[i])
        rk=[0.0]*n; i=0
        while i<n:
            j=i
            while j+1<n and a[order[j+1]]==a[order[i]]: j+=1
            avg=(i+j)/2.0+1
            for t in range(i,j+1): rk[order[t]]=avg
            i=j+1
        return rk
    rx=rank(xs); ry=rank(ys)
    mx=sum(rx)/n; my=sum(ry)/n
    num=sum((rx[i]-mx)*(ry[i]-my) for i in range(n))
    dx=math.sqrt(sum((rx[i]-mx)**2 for i in range(n)))
    dy=math.sqrt(sum((ry[i]-my)**2 for i in range(n)))
    return num/(dx*dy)

def corr(pairs,name):
    print(f'\n--- correlations {name} ---')
    for var,vd in [('graft_vs_native',graft),('nn_train_looprmsd',prox)]:
        ks=[k for k in pairs if k in vd]
        xs=[pairs[k] for k in ks]; ys=[vd[k] for k in ks]
        print(f'  Spearman(improvement, {var}) = {spearman(xs,ys):+.3f}  (n={len(ks)})')

corr(p30,'pt30')
corr(p15,'pt15')

# BIG WINS
print('\n=== BIG WIN verification ===')
for sid in ['9d3d_H_L_CBA','8suo_I_M_A']:
    b=base.get(sid); h=pt15.get(sid)
    if b: print(f'  {sid}: base n={len(b)} median={median(b):.3f} min={min(b):.3f} max={max(b):.3f}')
    if h: print(f'  {sid}: pt15 n={len(h)} median={median(h):.3f} min={min(h):.3f} max={max(h):.3f}')
    if sid in graft: print(f'     graft_vs_native={graft[sid]:.3f}  improvement(base-h2)={median(b)-median(h):+.3f}')
# 9nw0
for sid in [k for k in base if k.startswith('9nw0')]:
    b=base[sid]; h=pt15.get(sid)
    hm=median(h) if h else float('nan')
    print(f'  {sid}: base med={median(b):.3f} pt15 med={hm:.3f} graft={graft.get(sid)}')

# ARTIFACT: divergence rate >25A
print('\n=== ARTIFACT: divergence rate (samples >25A) ===')
def divrate(d):
    tot=0; div=0
    for k,v in d.items():
        tot+=len(v); div+=sum(1 for x in v if x>25)
    return div,tot
for nm,d in [('base',base),('pt30',pt30),('pt15',pt15)]:
    dv,tt=divrate(d)
    print(f'  {nm}: {dv}/{tt} samples >25A = {100*dv/tt:.2f}%')

# ARTIFACT: for bad-template loops does h2 median approach graft?
print('\n=== ARTIFACT: bad-template loops, h2 median vs graft_vs_native ===')
bad=sorted([k for k in p15 if k in graft], key=lambda k:-graft[k])[:12]
print('  (worst templates by graft) sid  graft  base_med  h2pt15_med  imp')
for k in bad:
    print(f'  {k}  graft={graft[k]:.2f}  base={bmed[k]:.2f}  h2={m15[k]:.2f}  imp={bmed[k]-m15[k]:+.2f}')

# DOSE RESPONSE quartiles pt15 by graft quartile
print('\n=== DOSE-RESPONSE pt15 by graft quartile ===')
ks=[k for k in p15 if k in graft]
ks.sort(key=lambda k:graft[k])
n=len(ks);
q=[ks[:n//4], ks[n//4:n//2], ks[n//2:3*n//4], ks[3*n//4:]]
for i,grp in enumerate(q,1):
    imps=[bmed[k]-m15[k] for k in grp]
    gr=[graft[k] for k in grp]
    print(f'  Q{i}: graft[{min(gr):.2f}-{max(gr):.2f}] n={len(grp)} median_imp={median(imps):+.3f} max_imp={max(imps):+.3f} min_imp={min(imps):+.3f}')
