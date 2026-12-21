"""Campaign 14 check (--latent_critic_only): the policy input of the vme_sa arm with the critic-only latent is
BITWISE identical to the urma (Stock) arm's policy input, on the real MJX envs, over reset + several env steps
(DR resampling included), and the critic input carries the full vme_sa description.

    python check_vme_reg.py <latent_dir> [impl] [robots...]

Per robot: env_u (context urma) and env_v (context vme_sa), same spec, same reset key, same actions.
At every step: policy view of env_v's obs (jd[..., :STOCK_WIDTH], js, fd, fs, gp; the slice train_mjx.pol uses)
== env_u's obs (jd, js, fd, fs, gp) bitwise; critic inputs differ only by the extra columns; LAT columns == the
latent file; Policy(init with the same key) gives identical outputs on both inputs.
"""
import sys
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp

from one_policy_to_run_them_all.mjx.robot_spec import load_spec
from one_policy_to_run_them_all.mjx.mjx_env import MJXRobotEnv
from one_policy_to_run_them_all.mjx.train_mjx import Policy
from one_policy_to_run_them_all.context import limb_context as lc

latent_dir = sys.argv[1]
impl = sys.argv[2] if len(sys.argv) > 2 else "jax"
robots = sys.argv[3:] or ["unitree_a1", "unitree_h1", "hexapod", "honey_badger"]
B, STEPS, SW = 4, 16, lc.STOCK_WIDTH
policy = Policy(1.0, 1.0, 0.015, 1e-8, 10.0, 1e-8, 2.0)
for r in robots:
    sp = load_spec(r)
    env_u = MJXRobotEnv(sp, context_arm="urma", impl=impl, nr_envs_per_type=B)
    env_v = MJXRobotEnv(sp, context_arm="vme_sa", latent_dir=latent_dir, impl=impl, nr_envs_per_type=B)
    assert env_u.layout.width == SW and env_v.layout.width == SW + 16 + 1, (env_u.layout.width, env_v.layout.width)
    ls, le = env_v.extras_layout.block_columns("LAT")[[0, -1]]
    reset_u = jax.jit(lambda k: env_u.batch_reset(k, B))
    reset_v = jax.jit(lambda k: env_v.batch_reset(k, B))
    step_v = jax.jit(env_v.batch_step)
    # Warp physics is not bitwise deterministic across two env instances (contact atomics), so after the reset the urma
    # arm's observation is computed from the vme_sa env's OWN state with the urma env's observation function
    # (_observation is a pure function of (key, data, DR, goal, action, timers, foot contact); the arm only enters via
    # descriptions(DR)). Every 4th step the DR is also resampled for all worlds (descriptions depend on DR).
    def both_obs(s, k):
        foot = env_v.contact_masks(s.data, B)[0]
        ks = jax.random.split(k, B)
        args = (ks, s.data, s.dr, s.goal, s.current_action, s.timers, foot)
        return jax.vmap(env_u._observation)(*args), jax.vmap(env_v._observation)(*args)
    both_obs = jax.jit(both_obs)
    desc_v = jax.jit(jax.vmap(lambda d: env_v.descriptions(d)[0]))
    resample = jax.jit(lambda k, dr: jax.vmap(env_v._sample_dr)(jax.random.split(k, B), dr))
    su, sv = reset_u(jax.random.PRNGKey(3)), reset_v(jax.random.PRNGKey(3))
    pp = None
    key = jax.random.PRNGKey(11)
    n_eq = 0
    lat = np.asarray(env_v.latents, np.float32)
    for t in range(STEPS + 1):
        if t == 0:  # real reset observations of the two envs
            ou, ov = jax.device_get(su.obs), jax.device_get(sv.obs)
        else:
            key, k = jax.random.split(key)
            ou, ov = jax.device_get(both_obs(sv, k))
            # the vme_sa env's stored training observation uses exactly this description function
            assert np.array_equal(np.asarray(sv.obs["jd"]), np.asarray(desc_v(sv.dr))), (r, t, "stored jd != descriptions(dr)")
        pol_v = {"jd": ov["jd"][..., :SW], **{k: ov[k] for k in ("js", "fd", "fs", "gp")}}  # = train_mjx.pol slice
        for k in ("jd", "js", "fd", "fs", "gp"):
            ref = ou[k]
            assert pol_v[k].shape == ref.shape and np.array_equal(pol_v[k], ref), (r, t, k, "policy input differs")
            n_eq += ref.size
        assert np.array_equal(ov["gc"], ou["gc"]) and np.array_equal(ov["fd"], ou["fd"]), (r, t, "critic general/foot")
        assert np.array_equal(ov["jd"][..., ls:le + 1], np.broadcast_to(lat, ov["jd"][..., ls:le + 1].shape)), (r, t, "LAT")
        assert ov["jd"].shape[-1] == SW + 17 and np.any(ov["jd"][..., SW:] != 0), (r, t, "critic description lacks extras")
        if pp is None:
            pp = policy.init(jax.random.PRNGKey(0), ou["jd"][:2], ou["js"][:2], ou["fd"][:2], ou["fs"][:2], ou["gp"][:2])
            pa = jax.jit(policy.apply)
        mu_u = pa(pp, ou["jd"], ou["js"], ou["fd"], ou["fs"], ou["gp"])
        mu_v = pa(pp, pol_v["jd"], pol_v["js"], pol_v["fd"], pol_v["fs"], pol_v["gp"])
        assert all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(mu_u, mu_v)), (r, t, "policy output")
        if t == STEPS:
            break
        key, k, kd = jax.random.split(key, 3)
        act = 0.5 * jax.random.normal(k, (B, env_u.nu))
        if t % 4 == 3:
            sv = sv.replace(dr=resample(kd, sv.dr))
        sv, iv = step_v(sv, act)
    print(f"{r:40s} OK  limbs={env_u.n:2d} feet={env_u.nf} steps={STEPS} policy-input values compared={n_eq} "
          f"(bitwise equal), widths policy {SW} / critic {ov['jd'].shape[-1]}, LAT cols {ls}:{le + 1}", flush=True)
print("ALL POLICY-INPUT CHECKS PASSED")
