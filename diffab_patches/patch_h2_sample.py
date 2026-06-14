#!/usr/bin/env python
"""
H2 step 2: add a template partial-diffusion prior to FullDPM.sample().
- New optional args: p_tmpl (N,L,3 template positions for generated residues, native frame),
  partial_t (int start timestep). When BOTH given, generated positions init from the
  template noised to partial_t (q_sample via trans_pos.add_noise) and the reverse loop
  starts at partial_t. Sequence stays random (sequence-BLIND).
- OFF-switch invariant: RNG draws (v_rand,p_rand,s_rand) happen FIRST, in the original
  order, unconditionally; when p_tmpl is None the code path + loop range are byte-identical
  to the original. Idempotent.
"""
import re
f='diffab/modules/diffusion/dpm_full.py'
s=open(f).read()
if 'p_tmpl' in s:
    print('already patched'); raise SystemExit

# 1. extend the sample() signature
s=s.replace(
"""    def sample(
        self, 
        v, p, s, 
        res_feat, pair_feat, 
        mask_generate, mask_res, 
        sample_structure=True, sample_sequence=True,
        pbar=False,
    ):""",
"""    def sample(
        self, 
        v, p, s, 
        res_feat, pair_feat, 
        mask_generate, mask_res, 
        sample_structure=True, sample_sequence=True,
        pbar=False,
        p_tmpl=None, partial_t=None,
    ):""")

# 2. replace the init block: keep RNG draws first (unchanged order); branch ONLY p_init
old_init = """        if sample_structure:
            v_rand = random_uniform_so3([N, L], device=self._dummy.device)
            p_rand = torch.randn_like(p)
            v_init = torch.where(mask_generate[:, :, None].expand_as(v), v_rand, v)
            p_init = torch.where(mask_generate[:, :, None].expand_as(p), p_rand, p)
        else:
            v_init, p_init = v, p

        if sample_sequence:
            s_rand = torch.randint_like(s, low=0, high=19)
            s_init = torch.where(mask_generate, s_rand, s)
        else:
            s_init = s

        traj = {self.num_steps: (v_init, self._unnormalize_position(p_init), s_init)}"""
new_init = """        if sample_structure:
            v_rand = random_uniform_so3([N, L], device=self._dummy.device)
            p_rand = torch.randn_like(p)
            v_init = torch.where(mask_generate[:, :, None].expand_as(v), v_rand, v)
            p_init = torch.where(mask_generate[:, :, None].expand_as(p), p_rand, p)
        else:
            v_init, p_init = v, p

        if sample_sequence:
            s_rand = torch.randint_like(s, low=0, high=19)
            s_init = torch.where(mask_generate, s_rand, s)
        else:
            s_init = s

        # H2 template partial-diffusion prior (OFF-switch: None -> original behavior)
        use_tmpl = (p_tmpl is not None) and (partial_t is not None) and sample_structure
        start_t = self.num_steps
        if use_tmpl:
            start_t = int(partial_t)
            p_tmpl_n = self._normalize_position(p_tmpl)
            p_tmpl_full = torch.where(mask_generate[:, :, None].expand_as(p), p_tmpl_n, p)
            t_arr = torch.full([N, ], fill_value=start_t, dtype=torch.long, device=self._dummy.device)
            p_noisy, _ = self.trans_pos.add_noise(p_tmpl_full, mask_generate, t_arr)
            p_init = torch.where(mask_generate[:, :, None].expand_as(p), p_noisy, p)

        traj = {start_t: (v_init, self._unnormalize_position(p_init), s_init)}"""
assert old_init in s, "init block not found"
s=s.replace(old_init, new_init)

# 3. loop from start_t instead of hardcoded num_steps
s=s.replace(
"        for t in pbar(range(self.num_steps, 0, -1)):",
"        for t in pbar(range(start_t, 0, -1)):")
# 3b. pbar total must match start_t (cosmetic)
s=s.replace(
"            pbar = functools.partial(tqdm, total=self.num_steps, desc='Sampling')",
"            pbar = functools.partial(tqdm, total=start_t, desc='Sampling')")

open(f,'w').write(s)
print('patched dpm_full.py sample(): template partial-diffusion prior added (OFF=original)')
