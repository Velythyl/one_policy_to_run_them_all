"""ModuMorph (Xiong et al. 2023, "Universal Morphology Control via Contextual Modulation") in Flax.

Port of Velythyl/ModuMorph metamorph/algos/ppo/model.py TransformerModel with the ModuMorph settings
(MODEL.TRANSFORMER.HYPERNET True, FIX_ATTENTION True, defaults otherwise):
  - context embedding for the hypernet: Linear(C,128) [uniform +-HN_EMBED_INIT] -> ReLU -> (Linear(128,128) -> ReLU) x HN_CONTEXT_LAYER_NUM(1)
  - context embedding for fixed attention: Linear(C,128) [uniform +-EMBED_INIT] -> ReLU -> (Linear -> ReLU) x LINEAR_CONTEXT_LAYER(2)
  - hypernet limb embedding: W = Linear(128, P*128)(ctx_hn) [weight 0, bias U(+-EMBED_INIT)], b = Linear(128,128) [0, 0]
  - x = (proprio @ W + b) * sqrt(d_model) + learnt PE (randn)
  - NLAYERS(5) pre-LN residual layers, fixed attention: Q = K = LayerNorm(ctx_attn), V = LayerNorm(x); ReLU FFN 1024
  - hypernet decoder (DECODER_DIMS = []): W = Linear(128, 128*out)(ctx_hn) [0, U(+-DECODER_INIT)], b = Linear(128,out) [0, 0]
  - EMBEDDING_DROPOUT off (as in the user's ModuMorph runs), no SWAT PE/RE, no hfield.
Differences forced by URMA's trainer (documented in mjx/MODUMORPH_PORT.md): the actor decoder emits a mean AND a log-std
per joint slot (URMA learns a per-joint std; ModuMorph uses a fixed 0.9), clipped like URMA's Policy; batch-first layout.

Inputs (leading batch dims arbitrary):
  ls   (..., L, S) per-limb state      lc (..., L, C) per-limb context      jtok (..., n) int: joint j -> flat index l*J + slot
Proprioceptive input = concat(ls, lc) (ModuMorph keeps the morphology fields in the proprioceptive obs too).
"""
import math
import os

import jax
import jax.numpy as jnp
import numpy as np
import flax.linen as nn

D_MODEL = 128
NHEAD = 2
DIM_FF = 1024
NLAYERS = 5
CTX_EMBED = 128
EMBED_INIT = 0.1
DECODER_INIT = 0.01
HN_EMBED_INIT = 0.1
HN_CONTEXT_LAYER_NUM = 1
LINEAR_CONTEXT_LAYER = 2
MAX_LIMBS = 32
J_SLOTS = 2
# Matmul input dtype (env MODUMORPH_DTYPE): float32 (default) or bfloat16. Accumulation and every activation stay float32
# (preferred_element_type); LayerNorm/softmax in float32. bfloat16 = tensor-core throughput only.
MM_DT = {"float32": jnp.float32, "bfloat16": jnp.bfloat16}[os.environ.get("MODUMORPH_DTYPE", "float32")]


def mm(x, k):
    return jnp.matmul(x.astype(MM_DT), k.astype(MM_DT), preferred_element_type=jnp.float32)


def es(spec, a, b):
    return jnp.einsum(spec, a.astype(MM_DT), b.astype(MM_DT), preferred_element_type=jnp.float32)


def _uniform(r):
    return lambda key, shape, dtype=jnp.float32: jax.random.uniform(key, shape, dtype, -r, r)


def _torch_kernel(key, shape, dtype=jnp.float32):  # nn.Linear default: U(+-1/sqrt(fan_in))
    return jax.random.uniform(key, shape, dtype, -1.0, 1.0) / math.sqrt(shape[0])


class TorchDense(nn.Module):
    """nn.Linear with torch's default init: kernel and bias U(+-1/sqrt(fan_in))."""
    features: int

    @nn.compact
    def __call__(self, x):
        fan_in = x.shape[-1]
        k = self.param("kernel", _torch_kernel, (fan_in, self.features))
        b = self.param("bias", _uniform(1.0 / math.sqrt(fan_in)), (self.features,))
        return mm(x, k) + b


class CustomDense(nn.Module):
    features: int
    kernel_init: callable
    bias_init: callable

    @nn.compact
    def __call__(self, x):
        k = self.param("kernel", self.kernel_init, (x.shape[-1], self.features))
        b = self.param("bias", self.bias_init, (self.features,))
        return mm(x, k) + b


class MultiheadAttention(nn.Module):
    """torch.nn.MultiheadAttention (batch-first here): xavier_uniform in-proj, zero in-proj bias, zero out-proj bias."""
    d_model: int
    nhead: int

    @nn.compact
    def __call__(self, q, k, v):
        d, h = self.d_model, self.nhead
        w_in = self.param("in_proj_weight", nn.initializers.xavier_uniform(), (d, 3 * d))
        b_in = self.param("in_proj_bias", nn.initializers.zeros, (3 * d,))
        q = mm(q, w_in[:, :d]) + b_in[:d]
        k = mm(k, w_in[:, d:2 * d]) + b_in[d:2 * d]
        v = mm(v, w_in[:, 2 * d:]) + b_in[2 * d:]
        split = lambda x: x.reshape(x.shape[:-1] + (h, d // h))
        q, k, v = split(q), split(k), split(v)
        att = es("...qhd,...khd->...hqk", q, k) / math.sqrt(d // h)
        att = jax.nn.softmax(att, axis=-1)
        o = es("...hqk,...khd->...qhd", att, v).reshape(v.shape[:-2] + (d,))
        w_out = self.param("out_proj_kernel", _torch_kernel, (d, d))
        b_out = self.param("out_proj_bias", nn.initializers.zeros, (d,))
        return mm(o, w_out) + b_out


class FixedAttentionLayer(nn.Module):
    """TransformerEncoderLayerResidual with context (fixed attention)."""

    @nn.compact
    def __call__(self, x, ctx):
        ln = lambda name: nn.LayerNorm(epsilon=1e-5, name=name)
        src2 = ln("norm1")(x)
        c = ln("norm_context")(ctx)
        src2 = MultiheadAttention(D_MODEL, NHEAD, name="self_attn")(c, c, src2)
        x = x + src2
        src2 = ln("norm2")(x)
        src2 = TorchDense(D_MODEL, name="linear2")(nn.relu(TorchDense(DIM_FF, name="linear1")(src2)))
        return x + src2


class ModuMorphNet(nn.Module):
    """One ModuMorph TransformerModel: returns (..., L, out_dim)."""
    out_dim: int

    @nn.compact
    def __call__(self, ls, lc):
        proprio = jnp.concatenate([ls, lc], axis=-1)
        L, P = proprio.shape[-2], proprio.shape[-1]
        # fixed-attention context encoder (MLP, the default choice)
        ca = CustomDense(CTX_EMBED, _uniform(EMBED_INIT), _uniform(1.0 / math.sqrt(lc.shape[-1])), name="context_embed_attention")(lc)
        ca = nn.relu(ca)
        for i in range(LINEAR_CONTEXT_LAYER):
            ca = nn.relu(TorchDense(CTX_EMBED, name=f"context_encoder_attention_{i}")(ca))
        # hypernet context encoder (linear)
        ch = CustomDense(CTX_EMBED, _uniform(HN_EMBED_INIT), _uniform(1.0 / math.sqrt(lc.shape[-1])), name="context_embed_HN")(lc)
        ch = nn.relu(ch)
        for i in range(HN_CONTEXT_LAYER_NUM):
            ch = nn.relu(TorchDense(CTX_EMBED, name=f"context_encoder_HN_{i}")(ch))
        # hypernet limb embedding
        ew = CustomDense(P * D_MODEL, nn.initializers.zeros, _uniform(EMBED_INIT), name="hnet_embed_weight")(ch)
        eb = CustomDense(D_MODEL, nn.initializers.zeros, nn.initializers.zeros, name="hnet_embed_bias")(ch)
        x = es("...lp,...lpd->...ld", proprio, ew.reshape(ew.shape[:-1] + (P, D_MODEL))) + eb
        x = x * math.sqrt(D_MODEL)
        pe = self.param("pos_embedding", nn.initializers.normal(1.0), (MAX_LIMBS, D_MODEL))
        x = x + pe[:L]
        for i in range(NLAYERS):
            x = FixedAttentionLayer(name=f"layer_{i}")(x, ca)
        # hypernet decoder (single layer)
        dw = CustomDense(D_MODEL * self.out_dim, nn.initializers.zeros, _uniform(DECODER_INIT), name="hnet_decoder_weight_0")(ch)
        db = CustomDense(self.out_dim, nn.initializers.zeros, nn.initializers.zeros, name="hnet_decoder_bias_0")(ch)
        return es("...ld,...ldo->...lo", x, dw.reshape(dw.shape[:-1] + (D_MODEL, self.out_dim))) + db


class ModuMorphPolicy(nn.Module):
    """Same call/return contract as URMA's Policy: per-joint (mean, logstd)."""
    policy_mean_abs_clip: float = 10.0
    policy_std_min_clip: float = 1e-8
    policy_std_max_clip: float = 2.0

    @nn.compact
    def __call__(self, ls, lc, jtok):
        out = ModuMorphNet(2 * J_SLOTS, name="mu_net")(ls, lc)  # (..., L, 2J): [mean slots | logstd slots]
        flat = lambda y: y.reshape(y.shape[:-2] + (-1,))  # (..., L*J), index l*J + slot
        mean, logstd = flat(out[..., :J_SLOTS]), flat(out[..., J_SLOTS:])
        mean = jnp.take_along_axis(mean, jtok, axis=-1)
        logstd = jnp.take_along_axis(logstd, jtok, axis=-1)
        mean = jnp.clip(mean, -self.policy_mean_abs_clip, self.policy_mean_abs_clip)
        logstd = jnp.clip(logstd, np.log(self.policy_std_min_clip), np.log(self.policy_std_max_clip))
        return mean, logstd


class ModuMorphCritic(nn.Module):
    """ActorCritic.v_net: per-limb values, averaged over the (real) limbs. Returns (..., 1) like URMA's Critic."""

    @nn.compact
    def __call__(self, ls, lc):
        v = ModuMorphNet(1, name="v_net")(ls, lc)
        return v.mean(axis=-2)
