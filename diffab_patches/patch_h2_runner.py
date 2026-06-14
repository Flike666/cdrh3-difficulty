#!/usr/bin/env python
import os
f='diffab/tools/runner/design_for_testset.py'
s=open(f).read()
if 'H2_TEMPLATES' in s:
    print('already patched'); raise SystemExit
s=s.replace(
"    # Load configs\n    config, config_name = load_config(args.config)\n    seed_all(args.seed if args.seed is not None else config.sampling.seed)",
"""    # Load configs
    config, config_name = load_config(args.config)
    seed_all(args.seed if args.seed is not None else config.sampling.seed)

    # H2 template prior (env-gated; unset -> original behavior)
    import pickle as _pickle
    _h2_tmpl = None; _h2_partial_t = None
    if os.environ.get('H2_TEMPLATES'):
        _h2_tmpl = _pickle.load(open(os.environ['H2_TEMPLATES'], 'rb'))
        _h2_partial_t = int(os.environ['H2_PARTIAL_T'])""")
old_call = """            else:
                # De novo design
                traj_batch = model.sample(batch, sample_opt={
                    'pbar': True,
                    'sample_structure': config.sampling.sample_structure,
                    'sample_sequence': config.sampling.sample_sequence,
                })"""
new_call = """            else:
                # De novo design
                _sopt = {
                    'pbar': True,
                    'sample_structure': config.sampling.sample_structure,
                    'sample_sequence': config.sampling.sample_sequence,
                }
                if _h2_tmpl is not None and structure_id in _h2_tmpl:
                    import torch as _torch
                    _tmpl = _torch.tensor(_h2_tmpl[structure_id], dtype=_torch.float, device=args.device)
                    _gen = batch['generate_flag']; _origin = batch['origin']
                    _N, _L = _gen.shape
                    _ptmpl = _torch.zeros(_N, _L, 3, device=args.device)
                    _ok = True
                    for _n in range(_N):
                        _idx = _gen[_n].nonzero(as_tuple=True)[0]
                        if _idx.numel() == _tmpl.shape[0]:
                            _ptmpl[_n, _idx] = _tmpl - _origin[_n].view(1, 3)
                        else:
                            _ok = False
                    if _ok:
                        _sopt['p_tmpl'] = _ptmpl; _sopt['partial_t'] = _h2_partial_t
                traj_batch = model.sample(batch, sample_opt=_sopt)"""
assert old_call in s, "sample call STILL not found"
s=s.replace(old_call, new_call)
open(f,'w').write(s)
print('patched design_for_testset.py: env-gated H2 template prior threaded')
