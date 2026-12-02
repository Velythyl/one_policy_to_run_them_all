"""ModuMorph-exact per-limb observations for MJXRobotEnv (obs_mode="modumorph"). See mjx/MODUMORPH_PORT.md.

Reproduces the resolved yacs config of the user's ModuMorph Unimal runs (hydraconfig model=modumorph, vma=nothing_p | gt_p |
vma_only_p; dumps in /network/scratch/c/charlie.gauthier/urma_context/mjx/modumorph/yacs_dump/), built by
metamorph/envs/modules/agent.py (get_limb_obs, get_joint_obs, get_context, combine_limb_joint_obs) +
MultiUnimalNodeCentricObservation (zero padding + masks) + vmawrappers (latent per limb):

  proprio (raw; normalised later by VecNormalize, per padded position) per limb, in cfg order:
    body_xpos (x minus torso x; world), body_xvelp, body_xvelr (world, at the body origin), body_xquat (world),
    [gt_p: body_pos, body_ipos, body_iquat, geom_quat], body_mass, [gt_p: body_shape],
    2 joint slots x (qpos normalised to [0,1] by range, qvel, jnt_pos, joint_range, joint_axis, gear), zero-padded,
    [vma_only_p: 16-d latent]
    (body_parent is listed in the _p proprio types but get_limb_obs never produces it -> absent, as in ModuMorph)
  context (fixed min-max to [-1, 1]) per limb:
    body_parent (MuJoCo body_parentid, bounds [0, 32]), [gt_p: body_pos, body_ipos, body_iquat, geom_quat], body_mass,
    [gt_p: body_shape], 2 joint slots x (jnt_pos, joint_range, joint_axis, gear), [vma_only_p: latent]
  Static morphology fields come from the robot config / env DR (limb_context, ModuMorph field definitions, min-max bounds
  refit to the URMA robots, user decision 2026-11-17); in proprio this is an affine change of the raw ModuMorph features,
  which the per-position running normalisation removes.

Deviations forced by the URMA task (user decisions 2026-12-01): the 3-d velocity command is appended to every limb's proprio;
joint qpos/qvel carry the URMA env's observation noise/dropout. Limbs = trunk + bodies with controlled joints, MuJoCo body
order (Unimals: every body, as in ModuMorph). Tokens are zero-padded to L_PAD with ModuMorph's masks.
"""
import jax.numpy as jnp
import mujoco
import numpy as np

from one_policy_to_run_them_all.context import limb_context as lc

J_SLOTS = 2
L_PAD = 28  # >= every robot's limb count (atlas 28); ModuMorph MAX_LIMBS = 12 for Unimals only
# our context arm -> ModuMorph vma arm (user 2026-12-01: Stock = nothing_p, D+K = gt_p, VME / VME* = vma_only_p)
MM_ARM = {"urma": "nothing_p", "dk": "gt_p", "vme_sa": "vma_only_p", "vmestar_sa": "vma_only_p"}
K_LIMB = ("body_pos", "body_ipos", "body_iquat", "geom_quat")  # before body_mass
JOINT_CTX = ("jnt_pos", "joint_range", "joint_axis", "gear")
PARENT_BOUNDS = (0.0, 32.0)


def widths(mm_arm, lat_dim):
    gt, vma = mm_arm == "gt_p", mm_arm == "vma_only_p"
    jslot_p, jslot_c = 2 + 9, 9
    fp = 13 + (14 if gt else 0) + 1 + (2 if gt else 0) + J_SLOTS * jslot_p + (lat_dim if vma else 0) + 3
    fc = 1 + (14 if gt else 0) + 1 + (2 if gt else 0) + J_SLOTS * jslot_c + (lat_dim if vma else 0)
    return fp, fc


def _mm(field, x):
    return lc.mm_normalise(field, np.asarray(x, dtype=np.float64))


def build_tokens(env):
    """Static token structure + static trunk fields for one robot (numpy, once)."""
    m, c = env.mj_model, env.spec.cfg
    root = 1
    assert m.body_parentid[root] == 0 and m.jnt_type[0] == 0, f"{env.spec.name}: body 1 must be the free-floating trunk"
    jbody = [int(b) for b in c["context"]["limb_bodies"]]
    limbs = [root] + sorted(set(jbody))
    L = len(limbs)
    assert L <= L_PAD, f"{env.spec.name}: {L} limbs > L_PAD {L_PAD}"
    lidx = {b: i for i, b in enumerate(limbs)}
    joint_limb = np.array([lidx[b] for b in jbody], dtype=np.int32)
    joint_slot = np.zeros(env.n, dtype=np.int32)
    seen = {}
    for j, l in enumerate(joint_limb):
        joint_slot[j] = seen.get(l, 0)
        seen[l] = joint_slot[j] + 1
    assert joint_slot.max() < J_SLOTS, f"{env.spec.name}: > {J_SLOTS} joints on one limb"
    slot_joint = -np.ones((L_PAD, J_SLOTS), dtype=np.int32)
    slot_joint[joint_limb, joint_slot] = np.arange(env.n)
    pad = np.ones(L_PAD, dtype=bool); pad[:L] = False
    act_pad = (slot_joint < 0).reshape(-1)
    # body_parent (MuJoCo ids, ModuMorph bounds [0, 32])
    lo, hi = PARENT_BOUNDS
    parent = np.zeros(L_PAD); parent[:L] = -1.0 + 2.0 * (m.body_parentid[limbs] - lo) / (hi - lo + 1e-8)
    # trunk static K/D fields (the joint-limb rows come from the config, see limb_fields)
    quat, shape, _, has_geom = lc.capsule_features(m, root)
    trunk = {"body_pos": _mm("body_pos", m.body_pos[root]), "body_ipos": _mm("body_ipos", m.body_ipos[root]),
             "body_iquat": _mm("body_iquat", m.body_iquat[root]), "geom_quat": _mm("geom_quat", quat),
             "body_shape": _mm("body_shape", shape)}
    # latents (vma_only_p): one per limb; ModuMorph keeps the limby render when a limb has limbx + limby
    lat = None
    if getattr(env, "mm_latents_raw", None) is not None:
        R = env.mm_latents_raw
        jn = c["joint_names"]
        names = c["context"]["body_names"]
        rows = [R["trunk"] if "trunk" in R else R[mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, root)]]
        for b in limbs[1:]:
            js = [j for j in range(env.n) if jbody[j] == b]
            jk = ["joint:" + jn[j] for j in js]
            if all(k in R for k in jk):  # Unimal per-joint renders
                ys = [k for k in jk if "limby" in k]
                rows.append(R[ys[0] if ys else jk[0]])
            else:
                rows.append(R[names[js[0]]])
        lat = np.zeros((L_PAD, len(rows[0]))); lat[:L] = np.asarray(rows)
    return dict(limbs=np.array(limbs, dtype=np.int32), L=L, root=root, slot_joint=slot_joint, pad=pad, act_pad=act_pad,
                parent=parent, trunk=trunk, lat=lat, jtok=(joint_limb * J_SLOTS + joint_slot).astype(np.int32))


def latent_ctx_bounds(envs):
    """Per-dim min/max of the latents over the real limbs of these (training) robots."""
    rows = np.concatenate([e.mm_tokens["lat"][:e.mm_tokens["L"]] for e in envs], 0)
    return rows.min(0), rows.max(0)


def set_latent_ctx_bounds(env, lo, hi):
    """Context copy of the latent min-max normalised to [-1, 1] with fixed bounds (as every other ModuMorph context field);
    the proprio copy stays raw (VecNormalize). Must be called before the env's observation is traced."""
    tk = env.mm_tokens
    if tk.get("lat") is None:
        return
    L = tk["L"]
    lat_c = np.zeros_like(tk["lat"])
    lat_c[:L] = -1.0 + 2.0 * (tk["lat"][:L] - lo) / (hi - lo + 1e-8)
    tk["lat_c"] = lat_c


def _slots(sj, x):
    """(n, w) per-joint rows -> (L_PAD, J*w), zero for empty slots."""
    x = jnp.asarray(x).reshape(x.shape[0], -1)
    g = jnp.where(sj[..., None] >= 0, x[jnp.maximum(sj, 0)], 0.0)
    return g.reshape(sj.shape[0], -1)


def _limb_rows(tk, f, key):
    """Per-limb static row for a body field: trunk from build_tokens, joint limbs from their (first) joint's row."""
    sj = tk["slot_joint"]
    first = jnp.maximum(sj[:, 0], 0)
    rows = jnp.where((sj[:, 0] >= 0)[:, None], jnp.asarray(f[key])[first], 0.0)
    return rows.at[0].set(jnp.asarray(tk["trunk"][key], jnp.float32) if key in tk["trunk"] else rows[0])


def observation(env, d, f, trunk_mass, goal, qn, qv):
    """d: per-world Data; f: env.mm_fields (per-joint ModuMorph-normalised fields); trunk_mass: normalised seen trunk mass;
    goal (3,) URMA command; qn (n,) qpos normalised by range; qv (n,) qvel (both with URMA's obs noise/dropout)."""
    tk, arm = env.mm_tokens, env.mm_arm
    gt, vma = arm == "gt_p", arm == "vma_only_p"
    limbs, root, L = tk["limbs"], tk["root"], tk["L"]
    padl = lambda x: jnp.zeros((L_PAD,) + x.shape[1:], jnp.float32).at[:L].set(x)
    xpos = d.xpos[limbs]
    bx = xpos.at[:, 0].add(-d.xpos[root, 0])
    cv = d.cvel[limbs]  # (rot, lin) about subtree_com[root]
    xvelr = cv[:, :3]
    xvelp = cv[:, 3:] + jnp.cross(xvelr, xpos - d.subtree_com[root])
    xquat = d.xquat[limbs]
    dyn = padl(jnp.concatenate([bx, xvelp, xvelr, xquat], axis=-1))
    sj = tk["slot_joint"]
    mass = _limb_rows(tk, f, "body_mass").at[0].set(jnp.reshape(trunk_mass, (1,)))
    kf = [_limb_rows(tk, f, k) for k in K_LIMB] if gt else []
    shape = [_limb_rows(tk, f, "body_shape")] if gt else []
    jctx = [jnp.asarray(f[k]).reshape(env.n, -1) for k in JOINT_CTX]
    jp = _slots(sj, jnp.concatenate([qn[:, None], qv[:, None]] + jctx, axis=-1))
    jc = _slots(sj, jnp.concatenate(jctx, axis=-1))
    latp = [jnp.asarray(tk["lat"], jnp.float32)] if vma else []
    # context copy of the latent: raw (ModuMorph) or min-max normalised like every other context field (set_latent_ctx_bounds)
    latc = [jnp.asarray(tk.get("lat_c", tk["lat"]), jnp.float32)] if vma else []
    cmd = jnp.broadcast_to(goal, (L_PAD, 3))
    real = (~jnp.asarray(tk["pad"]))[:, None]
    p = jnp.concatenate([dyn] + kf + [mass] + shape + [jp] + latp + [cmd * real], axis=-1) * real
    c = jnp.concatenate([jnp.asarray(tk["parent"], jnp.float32)[:, None]] + kf + [mass] + shape + [jc] + latc, axis=-1) * real
    return {"mm_p": p, "mm_c": c, "mm_pad": jnp.asarray(tk["pad"]), "mm_act_pad": jnp.asarray(tk["act_pad"]),
            "mm_jtok": jnp.asarray(tk["jtok"])}
