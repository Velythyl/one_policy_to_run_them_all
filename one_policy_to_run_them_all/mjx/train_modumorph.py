"""ModuMorph trained on the URMA MJX/Warp env with ModuMorph's own PPO recipe and budget (see mjx/MODUMORPH_PORT.md).

Recipe = the resolved yacs config of the user's ModuMorph Unimal runs (Velythyl/ModuMorph; dumps in
/network/scratch/c/charlie.gauthier/urma_context/mjx/modumorph/yacs_dump/), metamorph/algos/ppo/{ppo,buffer}.py and
metamorph/envs/vec_env/vec_normalize.py:
  PPO.MAX_STATE_ACTION_PAIRS 1e8, batch 81,920 env steps per update (ModuMorph: 32 envs x 2560 steps),
  EPOCHS 8, BATCH_SIZE 5120 (random minibatches, drop_last), KL early stop: the whole update stops at the first minibatch
  whose approx_kl = mean(logp_old - logp) > KL_TARGET_COEF(5) * 0.01, before its step;
  CLIP_EPS 0.2 (policy and clipped value loss), VALUE_COEF 0.5, ENTROPY_COEF 0, GAMMA 0.99, GAE_LAMBDA 0.95 with ModuMorph's
  mask/timeout GAE; advantages normalised once over the buffer (eps 1e-5);
  one Adam(lr, eps 1e-5) over actor + critic, clip_grad_norm 0.5, lr = 3e-4 * cosine(iter / MAX_ITERS) with a 5-iteration
  linear warmup from 0.1x; action std fixed 0.9;
  VecNormalize: running mean/var of the (padded) proprioceptive obs per position, updated with every step's batch before
  normalising, clip +-10, eps 1e-8; rewards / sqrt(var of the discounted return) clipped +-10, return reset on done.
Deviations (user decisions 2026-12-01): URMA task/robots/env (velocity command added to every limb's proprio); each update's
81,920 steps come from many worlds x a short rollout (fixed worlds per robot type: the Warp env cannot swap robots per
episode, so ModuMorph's balanced_replay_buffer robot sampling is not reproduced); running stats are updated group by group
within a step (grouped compilation); evaluation = the URMA rows' protocol (stochastic policy, first episode per env).
"""
import argparse
import fnmatch
import importlib.util
import json
import math
import os
import pickle
import signal
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from one_policy_to_run_them_all.mjx.robot_spec import load_spec
from one_policy_to_run_them_all.mjx.mjx_env import MJXRobotEnv, WARP_FFI_CONFIG
from one_policy_to_run_them_all.mjx.wandb_logger import WandbLogger, build_config
from one_policy_to_run_them_all.mjx import modumorph_tokens as mmt

_spec = importlib.util.spec_from_file_location(
    "modumorph_model", Path(__file__).resolve().parents[1] / "algorithms" / "uni_ppo" / "ppo" / "modumorph.py")
MM = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(MM)

KL_STOP = 5.0 * 0.01
CLIP = 0.2
LOG_STD = float(np.log(MM.ACTION_STD))


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--robots", required=True); p.add_argument("--eval_robots", default=""); p.add_argument("--final_eval_robots", default="")
    p.add_argument("--context_arm", required=True, choices=list(mmt.MM_ARM)); p.add_argument("--latent_dir", default="")
    p.add_argument("--out", required=True); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--nr_envs", type=int, default=160, help="worlds per robot type")
    p.add_argument("--nr_envs_override", default="", help="comma list pattern=N (fnmatch, first match wins) or @file")
    p.add_argument("--nr_steps", type=int, default=16, help="rollout length per update")
    p.add_argument("--total_steps", type=float, default=1e8, help="PPO.MAX_STATE_ACTION_PAIRS")
    p.add_argument("--epochs", type=int, default=8); p.add_argument("--batch_size", type=int, default=5120)
    p.add_argument("--lr", type=float, default=3e-4); p.add_argument("--warmup_iters", type=int, default=5)
    p.add_argument("--grad_chunks", type=int, default=4, help="minibatch gradient computed in this many equal chunks and summed "
                   "(identical maths: the loss is a mean over equal-sized chunks); memory only")
    p.add_argument("--group_size", type=int, default=8, help="robot types per compiled rollout program")
    p.add_argument("--eval_every", type=int, default=0, help="iterations between evals (0 = ~17.2M env steps)")
    p.add_argument("--eval_envs", type=int, default=50); p.add_argument("--eval_group_size", type=int, default=4)
    p.add_argument("--max_wall_s", type=float, default=0); p.add_argument("--save_every", type=int, default=1)
    p.add_argument("--bench_iters", type=int, default=0)
    p.add_argument("--impl", default="warp"); p.add_argument("--model_variant", default="native")
    p.add_argument("--contacts_per_env", type=int, default=64); p.add_argument("--solimp_dmax_clamp", type=float, default=0.99)
    p.add_argument("--friction_tangential_floor", type=float, default=0.0)
    p.add_argument("--physics_overrides", default='{"impratio_adapt_mu0": 0.3}')
    p.add_argument("--train_set", default="")
    p.add_argument("--curriculum_scale", type=float, default=1.0,
                   help="multiplies each robot's reward.curriculum_steps (12M-200M, sized for URMA's 3.2B-step budget); ModuMorph's "
                        "1e8 budget uses 1e8 / 3.2e9 = 0.03125 so penalties ramp over the same fraction of training as the URMA c6 rows")
    p.add_argument("--eval_std", type=float, default=-1.0,
                   help="action std used in evaluation only (-1 = the training std 0.9; 0 = deterministic mean action, ModuMorph "
                        "tools/evaluate.py --deterministic)")
    p.add_argument("--eval_only", default="",
                   help="tag: load <out>/checkpoint.pkl, run the final eval only, write <out>/final_eval_<tag>.json, exit")
    p.add_argument("--std_init", type=float, default=1.0, help="--std learn: initial std (ModuMorph: 1.0)")
    p.add_argument("--logstd_mult", type=float, default=1.0,
                   help="--std learn: log_std = log(std_init) + mult * raw (Adam is scale-invariant, so mult = effective lr multiplier)")
    p.add_argument("--std_start", type=float, default=0.9); p.add_argument("--std_end", type=float, default=0.1)
    p.add_argument("--std_anneal_steps", type=float, default=5e8, help="--std sched: linear std_start -> std_end over these env steps")
    p.add_argument("--std", default="fixed", choices=["fixed", "learn", "sched"],
                   help="fixed = ModuMorph default (0.9); learn = ModuMorph MODEL.ACTION_STD_FIXED False (per-action-slot log-std "
                        "parameter, init 0 -> std 1)")
    p.add_argument("--lr_policy", default="cosine", choices=["cosine", "constant"], help="ModuMorph PPO.LR_POLICY")
    p.add_argument("--lr_std_scale", type=int, default=0,
                   help="--std sched: lr x (std_now / std_start), so one Adam step moves the policy by a ~constant KL as the std shrinks "
                        "(KL of a mean shift ~ dmu^2 / std^2; a fixed lr at std 0.1 gave KL ~14 per step and a collapse, probe B7)")
    p.add_argument("--kl_std_scale_cap", type=float, default=0.0,
                   help="--std sched: KL stop threshold x min(cap, (std_start / std_now)^2) so the stop limits the mean-action move "
                        "in absolute units as the std shrinks (KL of a Gaussian mean shift ~ dmu^2 / std^2); 0 = off")
    p.add_argument("--kl_coef", type=float, default=5.0, help="ModuMorph PPO.KL_TARGET_COEF (stop at coef * 0.01); <=0 disables")
    p.add_argument("--fast", type=int, default=0,
                   help="1 = speed-only rollout (same maths up to float rounding): robots grouped by limb count, ONE policy forward per "
                        "env step per group on the concatenated worlds, tokens trimmed to the group's max limbs (padded tokens are "
                        "masked keys and per-token ops, so real-token outputs are unchanged), stored batch trimmed to the training "
                        "robots' max limbs; running obs stats still updated on the full L_PAD obs (all robots of the group before "
                        "normalising, as ModuMorph's VecNormalize does for its whole batch)")
    p.add_argument("--latent_ctx_norm", default="raw", choices=["raw", "minmax"],
                   help="context copy of the VME latent: raw (ModuMorph) or min-max to [-1, 1] with training-robot bounds")
    a = p.parse_args()
    a.model = "modumorph"
    return a


def robot_list(s):
    if s.startswith("@"):
        return [l.split("#")[0].strip() for l in open(s[1:]) if l.split("#")[0].strip()]
    return [r for r in s.split(",") if r]


# ------------------------------------------------------------------ VecNormalize (RunningMeanStd, parallel update)
def rms_init(shape):
    return {"mean": jnp.zeros(shape), "var": jnp.ones(shape), "count": jnp.asarray(1e-4)}


def rms_update(r, x):
    bm, bv, bc = x.mean(0), x.var(0), x.shape[0]
    d = bm - r["mean"]; tot = r["count"] + bc
    mean = r["mean"] + d * bc / tot
    m2 = r["var"] * r["count"] + bv * bc + d ** 2 * r["count"] * bc / tot
    return {"mean": mean, "var": m2 / tot, "count": tot}


def obfilt(r, x):
    return jnp.clip((x - r["mean"]) / jnp.sqrt(r["var"] + 1e-8), -10.0, 10.0)


def lr_at(it, nr_iters, a):
    lr = a.lr if a.lr_policy == "constant" else 0.5 * (1.0 + math.cos(math.pi * it / nr_iters)) * a.lr
    if it < a.warmup_iters:
        al = it / a.warmup_iters
        lr *= 0.1 * (1.0 - al) + al
    return lr


def main():
    a = parse()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    robots = robot_list(a.robots); R = len(robots); T = a.nr_steps
    ov_s = open(a.nr_envs_override[1:]).read().strip() if a.nr_envs_override.startswith("@") else a.nr_envs_override
    ovr = [(x.split("=")[0], int(x.split("=")[1])) for x in ov_s.split(",") if x]
    Ns = [next((n for pat, n in ovr if fnmatch.fnmatch(r, pat)), a.nr_envs) for r in robots]
    lat_bounds = []  # (lo, hi) once computed from the training robots

    def mk_env(r, n, ev=False):
        e = mk_env_raw(r, n, ev)
        if lat_bounds:
            mmt.set_latent_ctx_bounds(e, *lat_bounds[0])
        return e
    mk_env_raw = lambda r, n, ev=False: MJXRobotEnv(load_spec(r), context_arm=a.context_arm, latent_dir=a.latent_dir, impl=a.impl,
                                                nr_envs_per_type=n, model_variant=a.model_variant, eval_mode=ev,
                                                contacts_per_env=a.contacts_per_env, solimp_dmax_clamp=a.solimp_dmax_clamp,
                                                friction_tangential_floor=a.friction_tangential_floor,
                                                physics_overrides=a.physics_overrides, obs_mode="modumorph",
                                                curriculum_scale=a.curriculum_scale)
    envs = [mk_env(r, n) for r, n in zip(robots, Ns)]
    if a.latent_ctx_norm == "minmax" and envs[0].mm_tokens.get("lat") is not None:
        lat_bounds.append(mmt.latent_ctx_bounds(envs))
        for e in envs:
            mmt.set_latent_ctx_bounds(e, *lat_bounds[0])
        print(json.dumps({"latent_ctx_bounds": [np.round(lat_bounds[0][0], 3).tolist(), np.round(lat_bounds[0][1], 3).tolist()]}), flush=True)
    eval_robots = robot_list(a.eval_robots); final_eval_robots = robot_list(a.final_eval_robots)
    eval_envs = [mk_env(r, a.eval_envs, True) for r in eval_robots]
    W = sum(Ns); batch = W * T
    assert batch >= a.batch_size
    nr_iters = int(a.total_steps) // batch
    nmb = batch // a.batch_size  # drop_last
    print(json.dumps({"robots": R, "worlds": W, "batch": batch, "iters": nr_iters, "minibatches_per_epoch": nmb,
                      "arm": a.context_arm, "mm_arm": envs[0].mm_arm, "gpu": jax.devices()[0].device_kind}), flush=True)
    deviations = {"solimp_dmax_clamp": a.solimp_dmax_clamp, "friction_tangential_floor": a.friction_tangential_floor,
                  "physics_overrides": a.physics_overrides}
    (out / f"config-{os.environ.get('SLURM_JOB_ID', 'local')}.json").write_text(json.dumps({"args": vars(a), "recipe_deviations_gpu": deviations}, indent=1))
    wcfg = build_config(a, robots, eval_robots, deviations, WARP_FFI_CONFIG, jax.devices()[0].device_kind, batch, nr_iters,
                        Path(__file__).resolve().parents[2], out.name)
    wcfg["modumorph"] = {"mm_arm": envs[0].mm_arm, "recipe": "ModuMorph PPO (yacs dump)", "batch": batch, "nr_iters": nr_iters}
    wlog = WandbLogger(out, wcfg, out.name, robots, eval_robots) if a.bench_iters == 0 and not a.eval_only else None

    ac = MM.ModuMorphActorCritic()
    key = jax.random.PRNGKey(a.seed)
    key, kp, *ke = jax.random.split(key, 2 + R)
    t0 = time.time()
    states = [jax.jit(lambda k, e=e, n=n: e.batch_reset(k, n))(k) for e, k, n in zip(envs, ke, Ns)]
    o0 = states[0].obs
    Fp = o0["mm_p"].shape[-1]
    params = ac.init(kp, o0["mm_p"][:2], o0["mm_c"][:2], o0["mm_pad"][:2])
    if a.std in ("learn", "sched"):
        params = {"params": params["params"], "log_std": jnp.zeros(mmt.L_PAD * MM.J_SLOTS)}
    print(json.dumps({"params": int(sum(x.size for x in jax.tree_util.tree_leaves(params))), "Fp": Fp,
                      "Fc": int(o0["mm_c"].shape[-1])}), flush=True)
    tx = optax.chain(optax.clip_by_global_norm(0.5), optax.inject_hyperparams(optax.adam)(learning_rate=a.lr, eps=1e-5))
    opt = tx.init(params)
    rms = rms_init((mmt.L_PAD, Fp)); ret_rms = rms_init(())
    rets = [jnp.zeros(n) for n in Ns]
    start_iter = 0
    ckpt = out / "checkpoint.pkl"
    if ckpt.is_file():
        ck = pickle.load(open(ckpt, "rb"))
        params, opt, rms, ret_rms, start_iter, key = ck["params"], ck["opt"], ck["rms"], ck["ret_rms"], ck["iter"], ck["key"]
        states = [s.replace(steps_done=jnp.full_like(s.steps_done, start_iter * T)) for s in states]
        print(f"resumed from iter {start_iter}", flush=True)

    def net(params):
        return {"params": params["params"]}

    def lstd(params, n):
        if a.std == "learn":
            return math.log(a.std_init) + a.logstd_mult * params["log_std"][:n]
        if a.std == "sched":  # host-set value (set_sched_std), no gradient
            return jax.lax.stop_gradient(params["log_std"][:n])
        return jnp.full((n,), LOG_STD)

    def sched_std(env_steps):
        f = min(1.0, env_steps / a.std_anneal_steps)
        return a.std_start + f * (a.std_end - a.std_start)

    def logprob(act, mean, ls, live):
        return jnp.where(live, -0.5 * ((act - mean) / jnp.exp(ls)) ** 2 - 0.5 * jnp.log(2 * jnp.pi) - ls, 0.0).sum(-1)

    def policy(params, rms, o, k):
        p = obfilt(rms, o["mm_p"])
        mean, val = ac.apply(net(params), p, o["mm_c"], o["mm_pad"])
        ls = lstd(params, mean.shape[-1])
        act = mean + jnp.exp(ls) * jax.random.normal(k, mean.shape)
        logp = logprob(act, mean, ls, ~o["mm_act_pad"])
        return p, act, logp, val

    # ------------------------------------------------------------------ grouped rollout (one jitted program per group)
    Ls = [e.mm_tokens["L"] for e in envs]
    L_TR = max(Ls) if a.fast else mmt.L_PAD
    order = sorted(range(R), key=lambda i: (Ls[i], i)) if a.fast else list(range(R))
    groups = [order[i:i + a.group_size] for i in range(0, R, a.group_size)]
    zero_pol = os.environ.get("MM_ZERO_POLICY") == "1"  # profiling only: env cost without the model
    print(json.dumps({"fast": a.fast, "L_train": L_TR, "group_L": [max(Ls[i] for i in g) for g in groups]}), flush=True)

    def step_fast(genvs, Lg, params, rms, ret_rms, states, rets, key):
        """One env step for a group with one policy forward on all its worlds (tokens trimmed to Lg)."""
        os_ = [s.obs for s in states]
        for o in os_:
            rms = rms_update(rms, o["mm_p"])
        ns = [o["mm_p"].shape[0] for o in os_]
        cat = lambda k_, L: jnp.concatenate([o[k_][:, :L] for o in os_], 0)
        p_tr = jnp.concatenate([obfilt({"mean": rms["mean"][:L_TR], "var": rms["var"][:L_TR]}, o["mm_p"][:, :L_TR]) for o in os_], 0)
        if zero_pol:
            mean = jnp.zeros((p_tr.shape[0], Lg * MM.J_SLOTS)); val = jnp.zeros(p_tr.shape[0])
        else:
            mean, val = ac.apply(net(params), p_tr[:, :Lg], cat("mm_c", Lg), cat("mm_pad", Lg))
        key, k = jax.random.split(key)
        ls = lstd(params, mean.shape[-1])
        act = mean + jnp.exp(ls) * jax.random.normal(k, mean.shape)
        apad = cat("mm_act_pad", Lg * MM.J_SLOTS)
        logp = logprob(act, mean, ls, ~apad)
        act_tr = jnp.pad(act, ((0, 0), (0, (L_TR - Lg) * MM.J_SLOTS)))
        off = np.cumsum([0] + ns)
        out = []
        for i, (e, o) in enumerate(zip(genvs, os_)):
            sl = slice(off[i], off[i + 1])
            out.append(dict(p=p_tr[sl], c=o["mm_c"][:, :L_TR], pad=o["mm_pad"][:, :L_TR], apad=o["mm_act_pad"][:, :L_TR * MM.J_SLOTS],
                            act=act_tr[sl], logp=logp[sl], val=val[sl], act_env=act[sl]))
        return out, rms, key

    def value_fast(params, rms, obs):
        p = obfilt({"mean": rms["mean"][:L_TR], "var": rms["var"][:L_TR]}, obs["mm_p"][:, :L_TR])
        if zero_pol:
            return jnp.zeros(p.shape[0])
        return ac.apply(net(params), p, obs["mm_c"][:, :L_TR], obs["mm_pad"][:, :L_TR])[1]

    def make_rollout(ix):
        genvs = [envs[i] for i in ix]
        Lg = max(Ls[i] for i in ix)

        def rollout_g(params, rms, ret_rms, states, rets, key):
            def body(c, _):
                states, rms, ret_rms, rets, key = c
                tr_all, new_s, new_r = [], [], []
                if a.fast:
                    fo, rms, key = step_fast(genvs, Lg, params, rms, ret_rms, states, rets, key)
                for i, e in enumerate(genvs):
                    o = states[i].obs
                    if a.fast:
                        f_ = fo[i]; p, act, logp, val = f_["p"], f_["act"], f_["logp"], f_["val"]
                        s2, info = e.batch_step(states[i], jnp.take_along_axis(f_["act_env"], o["mm_jtok"], axis=-1))
                    else:
                        key, k = jax.random.split(key)
                        rms = rms_update(rms, o["mm_p"])
                        p, act, logp, val = policy(params, rms, o, k)
                        s2, info = e.batch_step(states[i], jnp.take_along_axis(act, o["mm_jtok"], axis=-1))
                    r = info["reward"]; done = info["done"]
                    ret = rets[i] * 0.99 + r
                    ret_rms = rms_update(ret_rms, ret)
                    rn = jnp.clip(r / jnp.sqrt(ret_rms["var"] + 1e-8), -10.0, 10.0)
                    new_r.append(jnp.where(done, 0.0, ret)); new_s.append(s2)
                    trunc = done & ~info["terminated"]
                    cpa = (f_["c"], f_["pad"], f_["apad"]) if a.fast else (o["mm_c"], o["mm_pad"], o["mm_act_pad"])
                    tr_all.append(dict(p=p, c=cpa[0], pad=cpa[1], apad=cpa[2], act=act, logp=logp, val=val, rew=rn,
                                       mask=1.0 - done.astype(jnp.float32), timeout=1.0 - trunc.astype(jnp.float32),
                                       done=done, ep_ret=info["episode_return"], ep_len=info["episode_length"],
                                       eps_track=info["eps_track_perf_perc"], unstable=info["sim_unstable"].astype(jnp.float32)))
                return (new_s, rms, ret_rms, new_r, key), tr_all
            (states, rms, ret_rms, rets, key), traj = jax.lax.scan(body, (states, rms, ret_rms, rets, key), None, length=T)
            flat, stats = [], []
            for i, (e, tr) in enumerate(zip(genvs, traj)):
                key, k = jax.random.split(key)
                nv = value_fast(params, rms, states[i].obs) if a.fast else policy(params, rms, states[i].obs, k)[3]
                val = jnp.concatenate([tr["val"], nv[None]], 0)

                def f(gae, x):
                    rew, v, v1, m, to = x
                    delta = (rew + 0.99 * v1 * m - v) * to
                    gae = delta + 0.99 * 0.95 * m * gae
                    return gae, gae + v
                _, ret = jax.lax.scan(f, jnp.zeros_like(nv), (tr["rew"], val[:-1], val[1:], tr["mask"], tr["timeout"]), reverse=True)
                n_ = tr["val"].shape[1]
                fl = lambda x: x.reshape((T * n_,) + x.shape[2:])
                flat.append({k_: fl(tr[k_]) for k_ in ("p", "c", "pad", "apad", "act", "logp", "val")} | {"ret": fl(ret)})
                dn = tr["done"].astype(jnp.float32); cnt = dn.sum()
                avg = lambda x: jnp.where(cnt > 0, (x * dn).sum() / jnp.maximum(cnt, 1), jnp.nan)
                stats.append({"episodes": cnt, "ep_return": avg(tr["ep_ret"]), "ep_length": avg(tr["ep_len"]),
                              "eps_track_perf": avg(tr["eps_track"]), "step_reward": tr["rew"].mean(), "sim_unstable": tr["unstable"].sum()})
            return states, rms, ret_rms, rets, key, flat, stats
        return jax.jit(rollout_g)

    rollouts = [make_rollout(ix) for ix in groups]

    # ------------------------------------------------------------------ PPO update (ModuMorph train_on_batch)
    def loss_fn(params, b):
        mean, val = ac.apply(net(params), b["p"], b["c"], b["pad"])
        live = ~b["apad"]
        logp = logprob(b["act"], mean, lstd(params, mean.shape[-1]), live)
        ratio = jnp.exp(logp - b["logp"])
        approx_kl = (b["logp"] - logp).mean()
        s1 = ratio * b["adv"]; s2 = jnp.clip(ratio, 1 - CLIP, 1 + CLIP) * b["adv"]
        pi_loss = -jnp.minimum(s1, s2).mean()
        vclip = b["val"] + jnp.clip(val - b["val"], -CLIP, CLIP)
        val_loss = 0.5 * jnp.maximum((val - b["ret"]) ** 2, (vclip - b["ret"]) ** 2).mean()
        return val_loss * 0.5 + pi_loss, {"approx_kl": approx_kl, "pg_loss": pi_loss, "critic_loss": val_loss,
                                         "clip_frac": (jnp.abs(ratio - 1) > CLIP).mean()}

    assert a.batch_size % a.grad_chunks == 0

    @jax.jit
    def mb_step(params, opt, data, idx):
        def chunk(acc, ix):  # mean over the minibatch = mean of equal-sized chunk means
            b = jax.tree_util.tree_map(lambda x: x[ix], data)
            (_, m), g = jax.value_and_grad(loss_fn, has_aux=True)(params, b)
            return jax.tree_util.tree_map(lambda u, v: u + v / a.grad_chunks, acc, (g, m)), None
        zero = jax.tree_util.tree_map(jnp.zeros_like, params)
        zm = {k_: jnp.zeros(()) for k_ in ("approx_kl", "pg_loss", "critic_loss", "clip_frac")}
        (g, m), _ = jax.lax.scan(chunk, (zero, zm), idx.reshape(a.grad_chunks, -1))
        m["policy_grad_norm"] = optax.global_norm(g)
        upd, opt2 = tx.update(g, opt, params)
        return optax.apply_updates(params, upd), opt2, m

    @jax.jit
    def prep(flats):
        data = jax.tree_util.tree_map(lambda *x: jnp.concatenate(x, 0), *flats)
        adv = data["ret"] - data["val"]
        data["adv"] = (adv - adv.mean()) / (adv.std() + 1e-5)
        ev = 1 - jnp.var(data["ret"] - data["val"]) / (jnp.var(data["ret"]) + 1e-8)
        return data, ev

    # ------------------------------------------------------------------ evaluation (URMA rows' protocol)
    def make_eval(names, evs):
        def ev_g(params, rms, key):
            st = {}
            for r, e in zip(names, evs):
                key, kr, kl = jax.random.split(key, 3)
                s0 = e.batch_reset(kr, a.eval_envs)

                def body(c, _, e=e):
                    s, k, seen, ret, ln, trk = c
                    k, ka = jax.random.split(k)
                    if a.eval_std >= 0:
                        mean_e, _ = ac.apply(net(params), obfilt(rms, s.obs["mm_p"]), s.obs["mm_c"], s.obs["mm_pad"])
                        act = mean_e + a.eval_std * jax.random.normal(ka, mean_e.shape)
                    else:
                        _, act, _, _ = policy(params, rms, s.obs, ka)
                    s, info = e.batch_step(s, jnp.take_along_axis(act, s.obs["mm_jtok"], axis=-1))
                    first = info["done"] & ~seen
                    ret = jnp.where(first, info["episode_return"], ret)
                    ln = jnp.where(first, info["episode_length"], ln)
                    trk = jnp.where(first, info["eps_track_perf_perc"], trk)
                    return (s, k, seen | info["done"], ret, ln, trk), None
                z = jnp.zeros(a.eval_envs)
                (s, _, seen, ret, ln, trk), _ = jax.lax.scan(body, (s0, kl, jnp.zeros(a.eval_envs, bool), z, z, z), None, length=e.horizon)
                cnt = jnp.maximum(seen.sum(), 1)
                st[r] = {"ep_return": (ret * seen).sum() / cnt, "ep_length": (ln * seen).sum() / cnt,
                         "eps_track_perf": (trk * seen).sum() / cnt, "episodes": seen.sum()}
            return st
        return jax.jit(ev_g)

    eval_fns = [make_eval(eval_robots[i:i + a.eval_group_size], eval_envs[i:i + a.eval_group_size])
                for i in range(0, len(eval_robots), a.eval_group_size)]
    eval_every = a.eval_every or max(1, -(-17233920 // batch))

    stop = {"flag": False}
    signal.signal(signal.SIGUSR1, lambda *_: stop.update(flag=True))

    def save_ckpt(it_done):
        tmp = out / "checkpoint.pkl.tmp"
        with open(tmp, "wb") as f:
            pickle.dump({"params": jax.device_get(params), "opt": jax.device_get(opt), "rms": jax.device_get(rms),
                         "ret_rms": jax.device_get(ret_rms), "iter": it_done, "key": jax.device_get(key), "args": vars(a)}, f)
        os.replace(tmp, ckpt)

    if a.eval_only:
        tf = time.time(); fe = {}
        for i in range(0, len(final_eval_robots), a.eval_group_size):
            names = final_eval_robots[i:i + a.eval_group_size]
            fn = make_eval(names, [mk_env(r, a.eval_envs, True) for r in names])
            kf = jax.random.fold_in(jax.random.PRNGKey(a.seed + 7919), i)
            fe.update({r: {k_: float(v) for k_, v in d_.items()} for r, d_ in jax.device_get(fn(params, rms, kf)).items()})
            print(json.dumps({"final_eval_done": len(fe), "of": len(final_eval_robots), "s": round(time.time() - tf, 1)}), flush=True)
        (out / f"final_eval_{a.eval_only}.json").write_text(json.dumps({"iter": start_iter, "eval_envs": a.eval_envs, "eval_std": a.eval_std,
                                                                     "robots": fe, "wall_s": round(time.time() - tf, 1)}, indent=1))
        print("EVAL_ONLY DONE", flush=True)
        return
    log = open(out / "log.jsonl", "a")
    n_run = a.bench_iters if a.bench_iters > 0 else nr_iters
    for it in range(start_iter, n_run):
        ti = time.time()
        lr_now = lr_at(it, nr_iters, a) * ((sched_std(it * batch) / a.std_start) if (a.std == "sched" and a.lr_std_scale) else 1.0)
        opt[1].hyperparams["learning_rate"] = jnp.asarray(lr_now)
        if a.std == "sched":
            params = {**params, "log_std": jnp.full_like(params["log_std"], math.log(sched_std(it * batch)))}
        flats, stats = [None] * R, {}
        for g, fn in zip(groups, rollouts):
            key, k = jax.random.split(key)
            st_g, rms, ret_rms, rt_g, _, fl_g, sts = fn(params, rms, ret_rms, [states[i] for i in g], [rets[i] for i in g], k)
            for n_, i in enumerate(g):
                states[i], rets[i], flats[i] = st_g[n_], rt_g[n_], fl_g[n_]
                stats[robots[i]] = sts[n_]
        data, ev = prep(flats)
        jax.block_until_ready(data); t_r = time.time()
        mets, steps, stopped = [], 0, None
        kl_thr = a.kl_coef * 0.01
        if a.std == "sched" and a.kl_std_scale_cap > 0:
            kl_thr *= min(a.kl_std_scale_cap, (a.std_start / sched_std(it * batch)) ** 2)
        for ep in range(a.epochs):
            key, k = jax.random.split(key)
            perm = jax.random.permutation(k, batch)
            for j in range(nmb):
                idx = perm[j * a.batch_size:(j + 1) * a.batch_size]
                new_params, new_opt, m = mb_step(params, opt, data, idx)
                if os.environ.get("MM_DEBUG_KL") == "1":
                    print(json.dumps({"dbg_iter": it + 1, "epoch": ep + 1, "mb": j + 1, "kl_before_step": float(m["approx_kl"]),
                                      "grad_norm": float(m["policy_grad_norm"])}), flush=True)
                if a.kl_coef > 0 and float(m["approx_kl"]) > kl_thr:
                    stopped = (ep + 1, j + 1); mets.append(m); break
                params, opt = new_params, new_opt; mets.append(m); steps += 1
            if stopped:
                break
        met = {k_: float(np.mean([float(m[k_]) for m in mets])) for k_ in mets[0]}
        met.update({"explained_var": float(ev), "std": float(jnp.exp(lstd(params, mmt.L_PAD * MM.J_SLOTS)).mean()), "mb_steps": steps, "kl_stop": 0 if stopped is None else 1,
                    "lr": lr_now, "kl_thr": kl_thr, "time/rollout_s": t_r - ti, "time/update_s": time.time() - t_r,
                    "ret_rms_std": float(jnp.sqrt(ret_rms["var"]))})
        dt = time.time() - ti
        if it == start_iter:
            print(json.dumps({"first_iter_s_incl_compile": round(time.time() - t0, 1)}), flush=True)
        rec = {"iter": it + 1, "env_steps": (it + 1) * batch, "steps_per_robot": (it + 1) * max(Ns) * T,
               "sps": round(batch / dt), "iter_s": round(dt, 2), "wall_s": round(time.time() - t0, 1), **met,
               **{f"{r}/{k_}": float(v) for r, s_ in stats.items() for k_, v in s_.items()}}
        if eval_fns and a.bench_iters == 0 and ((it + 1) % eval_every == 0 or it + 1 == nr_iters):
            te = time.time()
            for fn in eval_fns:
                key, k = jax.random.split(key)
                rec.update({f"eval/{r}/{k_}": float(v) for r, s_ in jax.device_get(fn(params, rms, k)).items() for k_, v in s_.items()})
            rec["eval_s"] = round(time.time() - te, 1)
        log.write(json.dumps(rec) + "\n"); log.flush()
        if wlog is not None:
            wlog.log(rec)
        if it < start_iter + 3 or (it + 1) % 10 == 0:
            print(json.dumps({k_: (round(v, 4) if isinstance(v, float) else v) for k_, v in rec.items() if "/" not in k_ or k_.startswith("time/")}), flush=True)
        timeout = a.max_wall_s > 0 and time.time() - t0 > a.max_wall_s
        if a.bench_iters == 0 and ((it + 1) % a.save_every == 0 or it + 1 == nr_iters or stop["flag"] or timeout):
            save_ckpt(it + 1)
        if a.bench_iters == 0 and (stop["flag"] or timeout) and it + 1 < nr_iters:
            print(f"CHECKPOINTED at iter {it + 1}/{nr_iters}; exiting for the next chained job", flush=True)
            if wlog is not None:
                wlog.finish(0)
            sys.exit(3)
    if a.bench_iters == 0 and final_eval_robots and not (out / "final_eval.json").is_file():
        tf = time.time(); fe = {}
        for i in range(0, len(final_eval_robots), a.eval_group_size):
            names = final_eval_robots[i:i + a.eval_group_size]
            fn = make_eval(names, [mk_env(r, a.eval_envs, True) for r in names])
            kf = jax.random.fold_in(jax.random.PRNGKey(a.seed + 7919), i)
            fe.update({r: {k_: float(v) for k_, v in d_.items()} for r, d_ in jax.device_get(fn(params, rms, kf)).items()})
            print(json.dumps({"final_eval_done": len(fe), "of": len(final_eval_robots), "s": round(time.time() - tf, 1)}), flush=True)
            if stop["flag"] or (a.max_wall_s > 0 and time.time() - t0 > a.max_wall_s):
                print("final eval interrupted (time); the next chained job redoes it", flush=True)
                if wlog is not None:
                    wlog.finish(0)
                sys.exit(3)
        (out / "final_eval.json").write_text(json.dumps({"iter": nr_iters, "eval_envs": a.eval_envs, "robots": fe,
                                                         "wall_s": round(time.time() - tf, 1)}, indent=1))
        if wlog is not None:
            wlog.log_final_eval(fe, step=nr_iters + 1)
    if a.bench_iters == 0:
        (out / "DONE").write_text(str(nr_iters))
    if wlog is not None:
        wlog.finish(0)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
