#!/usr/bin/env python
"""
Apply a minimal, attributable delta to diffab/datasets/sabdab.py:
add split_mode='idlist' so split='test' returns exactly the ids in a file
(for the temporal Tier-1 selected set). Default split_mode='antigen' is the
EXACT original behavior -> Tier-0 g* split is byte-identical (OFF-switch invariant).
Idempotent.
"""
import re
f='diffab/datasets/sabdab.py'
s=open(f).read()
if 'split_mode' in s:
    print('already patched'); raise SystemExit

# 1. add split_mode + id_list_path to __init__ signature
s=s.replace(
    "        split = 'train',\n        split_seed = 2022,\n        transform = None,\n        reset = False,\n    ):",
    "        split = 'train',\n        split_seed = 2022,\n        split_mode = 'antigen',\n        id_list_path = None,\n        transform = None,\n        reset = False,\n    ):")
s=s.replace(
    "        self.summary_path = summary_path\n",
    "        self.summary_path = summary_path\n        self.split_mode = split_mode\n        self.id_list_path = id_list_path\n")

# 2. branch _load_split for idlist mode (test = ids in file; train/val = remainder)
old_split_head = "    def _load_split(self, split, split_seed):\n        assert split in ('train', 'val', 'test')\n"
new_split_head = ("    def _load_split(self, split, split_seed):\n"
    "        assert split in ('train', 'val', 'test')\n"
    "        if self.split_mode == 'idlist':\n"
    "            import csv as _csv\n"
    "            want = []\n"
    "            with open(self.id_list_path) as _f:\n"
    "                for _row in _csv.DictReader(_f):\n"
    "                    want.append(_row['test_id'])\n"
    "            avail = set(self.db_ids)\n"
    "            ids_test = [i for i in want if i in avail]\n"
    "            if split == 'test':\n"
    "                self.ids_in_split = ids_test\n"
    "            else:\n"
    "                wset = set(ids_test)\n"
    "                self.ids_in_split = [e['id'] for e in self.sabdab_entries if e['id'] not in wset]\n"
    "            return\n")
s=s.replace(old_split_head, new_split_head)

# 3. thread cfg through the registered factory
s=s.replace(
    "        split = cfg.split,\n        split_seed = cfg.get('split_seed', 2022),\n        transform = transform,\n    )",
    "        split = cfg.split,\n        split_seed = cfg.get('split_seed', 2022),\n        split_mode = cfg.get('split_mode', 'antigen'),\n        id_list_path = cfg.get('id_list_path', None),\n        transform = transform,\n    )")

open(f,'w').write(s)
print('patched sabdab.py: split_mode idlist added (default antigen = original g* behavior)')
