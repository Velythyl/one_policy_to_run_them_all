# ModuMorph on the URMA MJX/Warp env (branch modumorph-port)

Goal (user, 2026-11-27 / 2026-12-01): ModuMorph rows in the URMA-16 + Unimal-100 (campaign 6 setup) experiment, with the
port matching EXACTLY how the user trained ModuMorph, and ModuMorph's own budget (100M env steps), not URMA's 3.2B.

## Source of truth
The resolved yacs config of the user's ModuMorph runs (Velythyl/ModuMorph, /home/mila/c/charlie.gauthier/ModuMorph,
main.py actual_main -> tools/train_ppo.prep_config_and_dirs), dumped per arm by
/network/scratch/c/charlie.gauthier/urma_context/mjx/modumorph/yacs_dump/dump_yacs.py (torch-free; the ModuMorph venv's torch
does not import on the current Mila OS image, libffi.so.6) into yacs_dump/<vma>__<fixargs>.yaml.
Reference Unimal ModuMorph run log: /network/scratch/c/charlie.gauthier/modumorph/multirun/2026-04-13_23-49-36/submitit/9264614_0/9264614_0_0_log.out

## Arms (user 2026-12-01; VME = VMA, renamed)
| our --context_arm | row | ModuMorph hydra vma | fixargs |
|---|---|---|---|
| urma | Stock | nothing_p | mila_16 |
| dk | D+K | gt_p | mila_16 |
| vme_sa | VME | vma_only_p | mila_16 (resnet_new_decoder-L16-WTrue-notest) |
| vmestar_sa | VME* | vma_only_p | mila_targetonly_16 (..._TargetOnly) |

## Files
- `algorithms/uni_ppo/ppo/modumorph.py` - ModuMorphActorCritic (HYPERNET + FIX_ATTENTION, d 128, 2 heads, 5 layers, FF 1024,
  no positional embedding, key padding masks, mu_net 2 outputs per limb, v_net mean over real limbs, fixed std 0.9).
  Speed-only switches: MODUMORPH_HN_IMPL=gemm, MODUMORPH_DTYPE=bfloat16 (A/B microbench: 1.1-1.4x, outputs equal up to TF32 rounding).
- `mjx/modumorph_tokens.py` - per-limb proprio/context exactly as agent.py + node-centric wrapper + VMA wrapper (docstring).
- `mjx/mjx_env.py` - `obs_mode="modumorph"`, `mm_fields(dr)`.
- `mjx/train_modumorph.py` - ModuMorph PPO recipe + VecNormalize (docstring lists every setting).
- `train_mjx.py --model modumorph` is retired (it used URMA's PPO; ~45 days/run at 3.2B steps).

## Deviations (all user-approved 2026-12-01 unless noted)
1. Task/env/robots are URMA's (velocity commands, URMA reward, DR, obs noise/dropout on joint signals); the 3-d command is
   appended to every limb's proprio.
2. Rollout shape: 81,920 env steps per update (= ModuMorph's 32 x 2560) as 5,120 worlds x 16 steps
   (16 URMA robots x 160 worlds + 100 Unimals x 25-26 worlds); 1,220 updates = 1e8 steps. ModuMorph's balanced_replay_buffer
   robot sampling is not reproducible (fixed worlds per robot type in Warp).
3. Running obs/return statistics are updated group by group within a step (grouped compilation of 116 robot types).
4. Context min-max bounds: refit to the URMA robots (user, 2026-11-17) instead of ModuMorph's Unimal bounds; body_parent keeps
   ModuMorph's [0, 32].
5. Limbs = trunk + bodies with controlled joints (identical to ModuMorph for Unimals, where every body is jointed).
6. Evaluation = the URMA rows' protocol (stochastic policy, first episode per env, 50 envs), with frozen obs statistics.
7. (2026-12-02, fix for the latent-arm collapse) `--latent_ctx_norm minmax`: the CONTEXT copy of the VME latent is min-max
   normalised to [-1, 1] with bounds from the training robots, like every other context field (ModuMorph appends the raw
   z-scored latent; ours reach |x| 18 for VME*). With raw latents, 5/12 latent seeds hit the KL early stop after one minibatch
   from iteration 1 on (campaign 8); with minmax the same seeds take 128/128 steps at KL 0.010-0.018 (A/B in
   /network/scratch/c/charlie.gauthier/urma_context/mjx/modumorph/fix9). Proprio copy stays raw (VecNormalize).
8. (2026-12-18, campaign 10) `--curriculum_scale 0.03125`: URMA's reward curriculum ramps penalties in over
   reward.curriculum_steps env steps PER ROBOT TYPE (12M-200M, sized for URMA's 3.2B-step budget), and evaluation always uses
   the full penalties. With ModuMorph's 1e8 budget the URMA robots reached only 16% and the Unimals 1% of the penalties, so
   campaign 9 policies scored 0.00 on every Unimal at eval (also the 4 train Unimals duplicated in the test set) while training
   returns were 8-16. Scaling curriculum_steps by the budget ratio 1e8 / 3.2e9 gives every robot the same penalty schedule as a
   fraction of training as the URMA c6 rows (URMA robots: full at 20% of training; Unimals: 0.31 at the end; c6: 0.32).
