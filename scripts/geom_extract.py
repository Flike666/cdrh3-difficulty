import csv, subprocess, os, numpy as np
from Bio.PDB import PDBParser
AA3={'ALA':'A','ARG':'R','ASN':'N','ASP':'D','CYS':'C','GLN':'Q','GLU':'E','GLY':'G','HIS':'H','ILE':'I','LEU':'L','LYS':'K','MET':'M','PHE':'F','PRO':'P','SER':'S','THR':'T','TRP':'W','TYR':'Y','VAL':'V'}
base='.'
sel=list(csv.DictReader(open(base+'/paper/figdata/tier1_perloop.csv')))
pool={r['test_id']:r for r in csv.DictReader(open(base+'/repro/results/tier1_temporal_pool.csv'))}
parser=PDBParser(QUIET=True)
def geom(tid):
    pdb=tid.split('_')[0]; hchain=tid.split('_')[1]; h3=pool[tid]['h3_seq']
    fn=f'/tmp/pdbcache/{pdb}.pdb'
    if not os.path.exists(fn) or os.path.getsize(fn)<1000:
        subprocess.run(['curl','-sL','-m','30','-o',fn,f'https://files.rcsb.org/download/{pdb}.pdb'],check=False)
    try: s=parser.get_structure(pdb, fn)[0]
    except: return None
    if hchain not in s: return None
    seq='';cas=[]
    for res in s[hchain]:
        r3=res.get_resname()
        if r3 in AA3 and 'CA' in res: seq+=AA3[r3]; cas.append(res['CA'].get_coord())
    i=seq.find(h3)
    if i<0: return None
    ca=np.array(cas[i:i+len(h3)]);n=len(ca)
    rg=float(np.sqrt(((ca-ca.mean(0))**2).sum(1).mean()))
    e2e=float(np.linalg.norm(ca[0]-ca[-1]))
    cnt=0;co=0
    for a in range(n):
        for b in range(a+2,n):
            if np.linalg.norm(ca[a]-ca[b])<8.0: co+=(b-a);cnt+=1
    co=co/cnt/n if cnt else 0.0
    return rg,e2e,co
rows=[]; fail=0
for r in sel:
    tid=r['test_id']; g=geom(tid)
    if g is None: fail+=1; continue
    rows.append({'test_id':tid,'h3_len':pool[tid]['h3_len'],'rg':round(g[0],3),'e2e':round(g[1],3),'co':round(g[2],4),
                 'nn_train_looprmsd':pool[tid]['nn_train_looprmsd'],'base_rmsd':r['base_rmsd']})
import csv as c
with open(base+'/paper/figdata/tier1_geometry.csv','w',newline='') as f:
    w=c.DictWriter(f,fieldnames=list(rows[0].keys())); w.writeheader()
    [w.writerow(x) for x in rows]
print(f'extracted geometry for {len(rows)}/100 loops ({fail} failed)')
