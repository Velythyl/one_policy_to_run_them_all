# ModuMorph in the URMA MJX/Warp trainer (branch modumorph-port)

Goal (user, 2026-11-27): ModuMorph rows next to the URMA rows in the URMA-16 (campaign 3/4 setup) and
URMA-16 + Unimal-100 (campaign 6 setup) experiments, same Warp env, same PPO, same step budget.
Target: ModuMorph + VME above URMA + stock at equal steps.

## Usage
`train_mjx.py --model modumorph --context_arm {urma|dk|vme_sa|vmestar_sa|...}` (default `--model urma` = unchanged URMA).
The env gets `obs_mode="modumorph"`; the URMA obs path is untouched (new branch only).

## Files
- `algorithms/uni_ppo/ppo/modumorph.py` - Flax port of Velythyl/ModuMorph `metamorph/algos/ppo/model.py`
  TransformerModel with HYPERNET + FIX_ATTENTION (d 128, 2 heads, 5 layers, FF 1024, ctx embed 128, HN ctx layers 1,
  fixed-attention ctx MLP 2 layers, learnt PE (randn), x sqrt(d), pre-LN residual layers, hypernet embed/decoder with the
  ModuMorph inits, torch-default Linear inits). Value = mean of per-limb values (ActorCritic.v_net).
- `mjx/modumorph_tokens.py` - per-limb tokens (see the module docstring for every feature).
- `mjx/mjx_env.py` - `obs_mode` field, token build, `_observation` branch. `mjx/train_mjx.py` - `--model`.
- `mjx/mm_bench.sbatch` - throughput smoke on Mila long.

## Design decisions (recipe delegated to the agent by the user, 2026-11-27)
User choices: context arms stock / dk / VME / VME*; tokens = ModuMorph-native per-limb obs rebuilt in the Warp env.
Agent choices:
1. URMA PPO hyperparameters, step budget, reward, DR, noise: unchanged (same trainer). Only the networks and obs differ.
2. Limbs = trunk + bodies with controlled joints (MuJoCo body order); <= 2 joint slots per limb (Unimals: 2 hinges;
   URMA robots: 1). Feet attached to the nearest limb ancestor (sea_snake's geom-less dummy_foot: none).
3. Per-limb state follows MetaMorph get_limb_obs/get_joint_obs (body xpos/xquat/xvelp/xvelr, qpos normalised by range, qvel)
   with these deviations, all forced by URMA's yaw-randomised velocity-command task:
   - positions/velocities/orientations in the trunk heading frame (MetaMorph: world frame, x relative to the torso),
   - velocity command on every token, previous action per joint slot, foot contact + air timer on the foot's limb
     (URMA observes all three; its reward uses them),
   - fixed scaling instead of VecNormalize (velocities /5, /20, qvel /35, action /10; clipped to +-5).
4. Context per limb = the arm's per-joint description rows in the joint slots + foot description + robot-global G + trunk flag,
   so the arm alone decides the morphology information (dk ~ ModuMorph's own D+K fields). As in ModuMorph the context is
   also part of the proprioceptive input of the hypernet embedding.
5. Action std: the hypernet decoder emits mean and log-std per joint slot (clipped to URMA's [1e-8, 2.0]); ModuMorph's fixed
   std 0.9 does not carry over to URMA's action scaling and learned-std PPO. Init std ~0.8-1.4.
6. Embedding dropout off (as in the user's ModuMorph runs).

## Verification so far
- Static token build: all 218 configs (20 URMA + 198 Unimal) OK; 5-28 tokens.
- CPU (MJX-jax) forward + env step finite: unitree_a1, cassie, sea_snake, hexapod, 3 Unimals (vme_sa arm). Policy 3.94M,
  critic 3.89M params. Robots with cylinder-box pairs (badger, h1, atlas, ...) only load in Warp (GPU smoke).
- GPU throughput smoke: job 11935743 (Mila long, L40S), see /network/scratch/c/charlie.gauthier/urma_context/mjx/modumorph/.
