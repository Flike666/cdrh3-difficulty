#!/usr/bin/env python
"""
Tier-1 feasibility exploration (CPU, no GPU). Before implementing the holdout split,
characterize the SAbDab H3 length x cluster joint distribution to judge whether a
length-decorrelated, low-identity-populated test set is even constructible.
Reuses the cached LMDB + the existing 50%-mmseqs cluster TSV; also re-clusters H3 at
{0.4,0.6,0.8} to size the regimes.
"""
import os, sys, subprocess, csv
from collections import defaultdict, Counter
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'baseline_diffab'))
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'baseline_diffab'))
from diffab.datasets.sabdab import SAbDabDataset, TEST_ANTIGENS

ds = SAbDabDataset(split='train', processed_dir='./data/processed')  # one instance; LMDB has ALL ids
# gather all usable heavy-H3 entries (id -> (H3_seq, len, ag_name))
def h3seq(structure):
    h = structure.get('heavy')
    if h is None or not h.get('H3_seq'): return None
    return h['H3_seq']

all_ids = list(ds.db_ids)
h3 = {}
for i in all_ids:
    s = ds.get_structure(i)
    q = h3seq(s)
    if q: h3[i] = q
print(f'total cached ids: {len(all_ids)}; with heavy H3: {len(h3)}')

# length distribution over DISTINCT H3 sequences (the real unit)
distinct = set(h3.values())
len_to_distinct = defaultdict(set)
for q in distinct:
    len_to_distinct[len(q)].add(q)
print('\n=== distinct-H3 count per length bin (whole SAbDab) ===')
def binname(L):
    if L<=10: return 'short(<=10)'
    if L<=15: return 'med(11-15)'
    if L<=20: return 'long(16-20)'
    return 'vlong(>20)'
binc = defaultdict(set)
for L, qs in len_to_distinct.items():
    binc[binname(L)] |= qs
for b in ['short(<=10)','med(11-15)','long(16-20)','vlong(>20)']:
    print(f'  {b:14}: {len(binc[b])} distinct H3 loops')

# cluster H3 at multiple identities to size the holdout regimes
import Bio.SeqIO as SeqIO
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord
recs = [SeqRecord(Seq(q), id=f's{k}', description='') for k,q in enumerate(distinct)]
fa = './data/processed/_t1_distinct.fasta'
SeqIO.write(recs, fa, 'fasta')
print('\n=== mmseqs H3 clustering of DISTINCT loops at varying identity ===')
for mid in ['0.4','0.6','0.8']:
    subprocess.run(['mmseqs','easy-cluster',os.path.realpath(fa),f'_t1c{mid}',f'_t1tmp{mid}',
                    '--min-seq-id',mid,'-c','0.8','--cov-mode','1'],
                   cwd='./data/processed', check=True, capture_output=True)
    cl = defaultdict(list)
    with open(f'./data/processed/_t1c{mid}_cluster.tsv') as f:
        for line in f:
            rep, mem = line.split()
            cl[rep].append(mem)
    nclust = len(cl)
    # per-length-bin distinct-cluster counts
    rep_of = {}
    for rep, mems in cl.items():
        for m in mems: rep_of[m]=rep
    # map s{k} back to seq/len
    idx_seq = {f's{k}':q for k,q in enumerate(distinct)}
    bin_clusters = defaultdict(set)
    for sid, rep in rep_of.items():
        bin_clusters[binname(len(idx_seq[sid]))].add(rep)
    print(f'  id={mid}: {nclust} H3 clusters total | per-bin distinct clusters: '
          + ', '.join(f"{b.split('(')[0]}={len(bin_clusters[b])}" for b in ['short(<=10)','med(11-15)','long(16-20)','vlong(>20)']))

print('\n=== adequacy read ===')
print('A length-decorrelated Tier-1 needs >=3 length bins each with >=3 distinct holdable H3 CLUSTERS')
print('at a low-ish identity (0.4) so held-out test loops are genuinely novel. The per-bin cluster')
print('counts above tell us if that is constructible.')
