#!/usr/bin/env python
"""
Tier-1 T1.1 (CPU): from the temporal pool, construct a length-stratified,
proximity-DECORRELATED test subset, and run the HARD data-adequacy GATE that
decides whether GPU sampling is justified (prereg D-10/D-11).

GATE (all must pass): >=3 length bins, each with >=N_MIN distinct H3 loops,
seqid span >=0.3, and |Spearman(length, proximity)| < 0.4 on the selected subset.
Selection strategy: within each length bin, bucket by proximity (seqid) and sample
across buckets to flatten the length-proximity correlation and populate low-id.
Deterministic (seeded); one row per DISTINCT H3 loop (independence unit).
"""
import csv, math, random, statistics as st, argparse
from collections import defaultdict
random.seed(2022)

def binname(L):
    if L<=10: return 'short(<=10)'
    if L<=15: return 'med(11-15)'
    if L<=20: return 'long(16-20)'
    return 'vlong(>20)'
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
    n=len(x); mx=sum(x)/n; my=sum(y)/n
    nu=sum((x[i]-mx)*(y[i]-my) for i in range(n)); de=math.sqrt(sum((a-mx)**2 for a in x)*sum((b-my)**2 for b in y))
    return nu/de if de else 0.0
def sp(x,y): return pear(rank(x),rank(y))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--pool', default='tier1_temporal_pool.csv')
    ap.add_argument('--out', default='tier1_selected.csv')
    ap.add_argument('--per_bin', type=int, default=25, help='target distinct loops per length bin')
    ap.add_argument('--n_min', type=int, default=3)
    args=ap.parse_args()

    rows=list(csv.DictReader(open(args.pool)))
    # collapse to DISTINCT H3 loops (independence unit); keep the lowest-proximity representative
    by_seq={}
    for r in rows:
        q=r['h3_seq']; sid=float(r['nn_train_seqid'])
        if q not in by_seq or sid<float(by_seq[q]['nn_train_seqid']):
            by_seq[q]=r
    uniq=list(by_seq.values())
    for r in uniq:
        r['h3_len']=int(r['h3_len']); r['nn_train_seqid']=float(r['nn_train_seqid'])
        r['nn_train_looprmsd']=float(r['nn_train_looprmsd']) if r['nn_train_looprmsd'] else float('nan')
    print(f'temporal pool: {len(rows)} complexes -> {len(uniq)} distinct H3 loops')

    # bin by length, and within each bin sample across proximity buckets to flatten len-prox corr
    bins=defaultdict(list)
    for r in uniq: bins[binname(r['h3_len'])].append(r)
    selected=[]
    for b in ['short(<=10)','med(11-15)','long(16-20)','vlong(>20)']:
        items=sorted(bins[b], key=lambda r: r['nn_train_seqid'])
        if not items: continue
        # stratified pick across seqid quartiles so each bin spans the proximity range
        n=min(args.per_bin, len(items))
        # pick evenly across the sorted-by-seqid list
        idxs=[round(i*(len(items)-1)/(n-1)) for i in range(n)] if n>1 else [0]
        picks=[items[i] for i in sorted(set(idxs))]
        selected.extend(picks)
        sids=[r['nn_train_seqid'] for r in picks]
        print(f"  {b:14}: pool {len(items)} distinct -> selected {len(picks)}; seqid [{min(sids):.2f},{max(sids):.2f}]")

    # write selection
    with open(args.out,'w',newline='') as f:
        w=csv.DictWriter(f, fieldnames=['test_id','h3_len','h3_seq','nn_train_seqid','nn_train_looprmsd','n_samelen_train'])
        w.writeheader()
        for r in selected: w.writerow({k:r[k] for k in w.fieldnames})

    # GATE evaluation
    L=[r['h3_len'] for r in selected]; S=[r['nn_train_seqid'] for r in selected]
    bin_distinct=defaultdict(set)
    for r in selected: bin_distinct[binname(r['h3_len'])].add(r['h3_seq'])
    bins_ok=[b for b,s in bin_distinct.items() if len(s)>=args.n_min]
    lp_corr=abs(sp(L,S))
    span=max(S)-min(S)
    print('\n=== HARD data-adequacy GATE ===')
    print(f'  selected distinct loops: {len(selected)}')
    c1 = len(bins_ok)>=3
    print(f'  [{"PASS" if c1 else "FAIL"}] >=3 length bins with >={args.n_min} distinct loops: {len(bins_ok)} bins {sorted(bins_ok)}')
    c2 = span>=0.3
    print(f'  [{"PASS" if c2 else "FAIL"}] seqid span >=0.3: span={span:.3f} (range [{min(S):.3f},{max(S):.3f}])')
    c3 = lp_corr<0.4
    print(f'  [{"PASS" if c3 else "FAIL"}] |Spearman(length, seqid)| <0.4: {lp_corr:.3f}  (Tier-0 was 0.77)')
    nlow=sum(1 for x in S if x<0.56)
    print(f'  (info) loops below Tier-0 floor 0.56 seqid: {nlow}; below 0.4: {sum(1 for x in S if x<0.4)}')
    GATE = c1 and c2 and c3
    print(f'\n  >>> GATE {"PASSED — GPU sampling justified" if GATE else "FAILED — ship M1a standalone, do NOT spend GPU"} <<<')
    print(f'  selected set written to {args.out} ({len(selected)} structures for sampling)')

if __name__=='__main__':
    main()
