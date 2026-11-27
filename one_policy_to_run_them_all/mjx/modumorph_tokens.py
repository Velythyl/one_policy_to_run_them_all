"""ModuMorph-native per-limb observations for MJXRobotEnv (obs_mode="modumorph"). See mjx/MODUMORPH_PORT.md.

Limbs (tokens), as in MetaMorph/ModuMorph Unimal envs: token 0 = trunk (root body), then every body that carries at
least one controlled joint, in MuJoCo body order. A limb holds up to J_SLOTS=2 joints (Unimals: 2 hinges per limb;
URMA robots: always 1). Feet are attached to the nearest limb ancestor of the foot geoms' body.

Per-token state `ls` (width LS_WIDTH):
  pos(3)   body origin, xy relative to the trunk, z absolute, in the trunk HEADING frame (yaw removed)   [MetaMorph body_xpos]
  quat(4)  body orientation in the heading frame, w >= 0                                                [body_xquat]
  linv(3)  linear velocity of the body origin, heading frame, /5                                        [body_xvelp]
  angv(3)  angular velocity, heading frame, /20                                                         [body_xvelr]
  2 x joint slot (4): qpos normalised to [0,1] over the (DR-seen) range [MetaMorph], qvel/35, prev action/10, present
  foot (3): contact (URMA scaling), air timer (URMA scaling), has-foot flag
  goal(3)  velocity command (URMA scaling), same on every token
  is_trunk(1)
URMA's joint noise and dynamic dropout are applied to qpos/qvel/prev action exactly as in the URMA observation.

Per-token context `lc`: 2 x (arm joint description row + present flag) | foot description (10) + has-foot |
robot-global G vector (7) | is_trunk. The arm (urma/dk/vme_sa/...) decides what the description rows hold.
`jtok` (n,) int32: joint j -> flat index limb*J_SLOTS + slot of the policy output.
"""
import jax.numpy as jnp
import numpy as np

J_SLOTS = 2
JOINT_SLOT_W = 4
LS_WIDTH = 3 + 4 + 3 + 3 + J_SLOTS * JOINT_SLOT_W + 3 + 3 + 1


def build_tokens(env):
    """Static token structure for one robot (numpy, computed once)."""
    m, c = env.mj_model, env.spec.cfg
    root = 1
    assert m.body_parentid[root] == 0 and m.jnt_type[0] == 0, f"{env.spec.name}: body 1 must be the free-floating trunk"
    jbody = [int(b) for b in c["context"]["limb_bodies"]]
    assert len(jbody) == env.n
    limbs = [root] + sorted(set(jbody))
    assert len(limbs) <= 32, f"{env.spec.name}: {len(limbs)} limbs > MAX_LIMBS"
    lidx = {b: i for i, b in enumerate(limbs)}
    joint_limb = np.array([lidx[b] for b in jbody], dtype=np.int32)
    joint_slot = np.zeros(env.n, dtype=np.int32)
    seen = {}
    for j, l in enumerate(joint_limb):
        joint_slot[j] = seen.get(l, 0)
        seen[l] = joint_slot[j] + 1
    assert joint_slot.max() < J_SLOTS, f"{env.spec.name}: > {J_SLOTS} joints on one limb"
    slot_joint = -np.ones((len(limbs), J_SLOTS), dtype=np.int32)
    slot_joint[joint_limb, joint_slot] = np.arange(env.n)
    # feet -> nearest limb ancestor of the foot geoms' body
    foot_limb = -np.ones(env.nf, dtype=np.int32)
    for i, fn in enumerate(c["foot_names"]):
        geoms = c["collision_groups"].get(fn, [])
        if not geoms:  # sea_snake "dummy_foot": placeholder, its foot obs are never written -> no token
            continue
        b = int(m.geom_bodyid[geoms[0]])
        while b not in lidx:
            b = int(m.body_parentid[b])
            assert b != 0, f"{env.spec.name}: foot {fn} not under a limb"
        foot_limb[i] = lidx[b]
    limb_foot = -np.ones(len(limbs), dtype=np.int32)
    for i, l in enumerate(foot_limb):
        if l < 0:
            continue
        assert limb_foot[l] == -1, f"{env.spec.name}: 2 feet on limb {l}"
        limb_foot[l] = i
    return dict(limbs=np.array(limbs, dtype=np.int32), root=root, slot_joint=slot_joint, limb_foot=limb_foot,
                jtok=(joint_limb * J_SLOTS + joint_slot).astype(np.int32))


def _yaw_quat_inv(q):
    w, x, y, z = q[0], q[1], q[2], q[3]
    yaw = jnp.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    c, s = jnp.cos(yaw), jnp.sin(yaw)
    Rinv = jnp.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
    qinv = jnp.array([jnp.cos(yaw / 2), 0.0, 0.0, -jnp.sin(yaw / 2)])
    return Rinv, qinv


def _quat_mul(a, b):  # (w, x, y, z), broadcast over leading dims of b
    aw, ax, ay, az = a[0], a[1], a[2], a[3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return jnp.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                      aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], axis=-1)


def observation(env, d, dr, goal, qn, jv, pa, fstate, jd, fd, gvec):
    """qn (n,) normalised qpos in [0,1] (noise + dropout applied), jv (n,) qvel and pa (n,) previous action (noise +
    dropout applied, unscaled), fstate (nf, 2) URMA-scaled foot obs; jd/fd/gvec from env.descriptions."""
    tk = env.mm_tokens
    limbs, root = tk["limbs"], tk["root"]
    L = len(limbs)
    Rinv, qinv = _yaw_quat_inv(d.qpos[3:7])
    xpos = d.xpos[limbs]
    rel = xpos - jnp.array([1.0, 1.0, 0.0]) * d.xpos[root]
    pos = rel @ Rinv.T
    quat = _quat_mul(qinv, d.xquat[limbs])
    quat = quat * jnp.where(quat[:, :1] < 0, -1.0, 1.0)
    cv = d.cvel[limbs]  # (rot, lin) at subtree_com[root]
    ang = cv[:, :3]
    lin = cv[:, 3:] + jnp.cross(ang, xpos - d.subtree_com[root])
    linv = jnp.clip((lin @ Rinv.T) / 5.0, -5.0, 5.0)
    angv = jnp.clip((ang @ Rinv.T) / 20.0, -5.0, 5.0)
    sj = tk["slot_joint"]
    present = (sj >= 0).astype(jnp.float32)
    g = lambda x: jnp.where(sj >= 0, x[jnp.maximum(sj, 0)], 0.0)  # (L, J)
    jslots = jnp.stack([g(qn), g(jv / 35.0), g(pa / 10.0), present], axis=-1).reshape(L, J_SLOTS * JOINT_SLOT_W)
    lf = tk["limb_foot"]
    has_foot = (lf >= 0).astype(jnp.float32)[:, None]
    fslot = jnp.where(lf[:, None] >= 0, fstate[jnp.maximum(lf, 0)], 0.0)
    trunk = (jnp.arange(L) == 0).astype(jnp.float32)[:, None]
    ls = jnp.concatenate([pos, quat, linv, angv, jslots, fslot, has_foot, jnp.broadcast_to(goal, (L, 3)), trunk], axis=-1)
    jdl = jnp.where(sj[..., None] >= 0, jd[jnp.maximum(sj, 0)], 0.0)  # (L, J, W)
    jdl = jnp.concatenate([jdl, present[..., None]], axis=-1).reshape(L, -1)
    fdl = jnp.where(lf[:, None] >= 0, fd[jnp.maximum(lf, 0)], 0.0)
    lc = jnp.concatenate([jdl, fdl, has_foot, jnp.broadcast_to(gvec, (L, gvec.shape[0])), trunk], axis=-1)
    return {"ls": ls, "lc": lc, "jtok": jnp.asarray(tk["jtok"])}
