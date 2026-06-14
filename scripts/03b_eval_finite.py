#!/usr/bin/env python
"""
Finite, energy-free evaluation driver for DiffAb reproduction.

Reuses DiffAb's OWN metric code (diffab.tools.eval.base.TaskScanner +
diffab.tools.eval.similarity.eval_similarity) so the rmsd / seqid(=AAR)
definitions exactly match the paper. Unlike diffab/tools/eval/run.py this:
  - runs once and exits (no `while True` daemon loop),
  - uses no Ray,
  - computes NO interface energy (no PyRosetta) — sidesteps repo issue #25.

Output: a CSV with columns method,structure,cdr,filename,rmsd,seqid.
"""
import os
import sys
import csv
import argparse

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--diffab', default=os.path.join(os.path.dirname(__file__), '..', 'baseline_diffab'),
                    help='path to the cloned diffab repo (for imports)')
    ap.add_argument('--root', required=True, help='results dir to scan, e.g. results/codesign_single')
    ap.add_argument('--out', default=None, help='output CSV (default: <root>/summary.csv)')
    args = ap.parse_args()

    diffab_dir = os.path.abspath(args.diffab)
    sys.path.insert(0, diffab_dir)
    from diffab.tools.eval.base import TaskScanner
    from diffab.tools.eval.similarity import eval_similarity

    out = args.out or os.path.join(args.root, 'summary.csv')
    scanner = TaskScanner(root=args.root, postfix=None, db=None)  # raw generated PDBs vs REF1.pdb
    tasks = scanner.scan()
    print(f'Found {len(tasks)} generated samples to score under {args.root}')

    rows, n_fail = [], 0
    for i, task in enumerate(tasks):
        try:
            task = eval_similarity(task)   # adds task.scores['rmsd'], ['seqid']
            rows.append(task.to_report_dict())
        except Exception as e:
            n_fail += 1
            print(f'  [skip] {task.in_path}: {e}')
        if (i + 1) % 200 == 0:
            print(f'  scored {i+1}/{len(tasks)}')

    if not rows:
        print('ERROR: no samples scored. Check that sampling produced numbered PDBs + REF1.pdb + metadata.json.')
        sys.exit(2)

    fields = ['method', 'structure', 'cdr', 'filename', 'rmsd', 'seqid']
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, '') for k in fields})
    print(f'Wrote {len(rows)} rows to {out} ({n_fail} failed).')

if __name__ == '__main__':
    main()
