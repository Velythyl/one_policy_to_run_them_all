"""ModuMorph (Xiong et al. 2023, "Universal Morphology Control via Contextual Modulation") in Flax, matching the resolved
config of the user's ModuMorph runs (Velythyl/ModuMorph, hydraconfig model=modumorph: HYPERNET True, FIX_ATTENTION True,
CONTEXT_ENCODER linear, POS_EMBEDDING None, EMBEDDING_DROPOUT False; dumps in
/network/scratch/c/charlie.gauthier/urma_context/mjx/modumorph/yacs_dump/). Port of metamorph/algos/ppo/model.py:
  - hypernet context encoder: Linear(C,128) [weight U(+-HN_EMBED_INIT)] -> ReLU -> (Linear(128,128) -> ReLU) x 1
  - fixed-attention context encoder: Linear(C,128) [weight U(+-EMBED_INIT)] -> ReLU -> (Linear -> ReLU) x 2
  - hypernet limb embedding: W = Linear(128, P*128)(ctx_hn) [weight 0, bias U(+-EMBED_INIT)], b = Linear(128,128) [0, 0];
    x = (proprio @ W + b) * sqrt(128); no positional embedding
  - 5 pre-LN residual layers, fixed attention Q = K = LayerNorm(ctx_attn), V = LayerNorm(x), torch key_padding_mask; ReLU FFN 1024
  - hypernet decoder (DECODER_DIMS = []): W = Linear(128, 128*out)(ctx_hn) [0, U(+-DECODER_INIT)], b = Linear(128,out) [0, 0]
  - ActorCritic: mu_net out 2 per limb (Unimal), v_net out 1 per limb averaged over real limbs; action std fixed 0.9.
Speed-only switches (identical maths): MODUMORPH_HN_IMPL=gemm, MODUMORPH_DTYPE=bfloat16 (bf16 matmul inputs, fp32 accumulate).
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
J_SLOTS = 2
# Matmul input dtype (env MODUMORPH_DTYPE): float32 (default) or bfloat16. Accumulation and every activation stay float32
# (preferred_element_type); LayerNorm/softmax in float32. bfloat16 = tensor-core throughput only.
MM_DT = {"float32": jnp.float32, "bfloat16": jnp.bfloat16}[os.environ.get("MODUMORPH_DTYPE", "float32")]


# Hypernet contraction (env MODUMORPH_HN_IMPL): "einsum" = materialise per-sample weights then batched mat-vec (as ModuMorph);
# "gemm" = identical maths, same params: sum_c,p ch_c x_p K[c, p*D+d] as one GEMM over the outer product ch (x) x.
HN_IMPL = os.environ.get("MODUMORPH_HN_IMPL", "einsum")


def hn_apply(x, ch, kernel, bias, out):
    """y[..., o] = sum_p x_p * W[..., p, o] + b[..., o], W = (ch @ kernel + bias).reshape(P, out); returns without the eb/db term."""
    P = x.shape[-1]
    if HN_IMPL == "einsum":
        w = (mm(ch, kernel) + bias).reshape(ch.shape[:-1] + (P, out))
        return es("...p,...po->...o", x, w)
    C = ch.shape[-1]
    outer = (ch[..., :, None] * x[..., None, :]).reshape(ch.shape[:-1] + (C * P,))
    return mm(outer, kernel.reshape(C * P, out)) + mm(x, bias.reshape(P, out))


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


class HNLinear(nn.Module):
    """Hypernet-generated per-token linear layer; params identical to CustomDense(P*out) (kernel (C, P*out), bias (P*out,))."""
    out: int
    bias_init: callable

    @nn.compact
    def __call__(self, x, ch):
        P = x.shape[-1]
        k = self.param("kernel", nn.initializers.zeros, (ch.shape[-1], P * self.out))
        b = self.param("bias", self.bias_init, (P * self.out,))
        return hn_apply(x, ch, k, b, self.out)


class MultiheadAttention(nn.Module):
    """torch.nn.MultiheadAttention (batch-first here): xavier_uniform in-proj, zero in-proj bias, zero out-proj bias.
    key_pad (..., L) True = padded key (torch key_padding_mask)."""
    d_model: int
    nhead: int

    @nn.compact
    def __call__(self, q, k, v, key_pad):
        d, h = self.d_model, self.nhead
        w_in = self.param("in_proj_weight", nn.initializers.xavier_uniform(), (d, 3 * d))
        b_in = self.param("in_proj_bias", nn.initializers.zeros, (3 * d,))
        q = mm(q, w_in[:, :d]) + b_in[:d]
        k = mm(k, w_in[:, d:2 * d]) + b_in[d:2 * d]
        v = mm(v, w_in[:, 2 * d:]) + b_in[2 * d:]
        split = lambda x: x.reshape(x.shape[:-1] + (h, d // h))
        q, k, v = split(q), split(k), split(v)
        att = es("...qhd,...khd->...hqk", q, k) / math.sqrt(d // h)
        att = jnp.where(key_pad[..., None, None, :], -jnp.inf, att)
        att = jax.nn.softmax(att, axis=-1)
        o = es("...hqk,...khd->...qhd", att, v).reshape(v.shape[:-2] + (d,))
        w_out = self.param("out_proj_kernel", _torch_kernel, (d, d))
        b_out = self.param("out_proj_bias", nn.initializers.zeros, (d,))
        return mm(o, w_out) + b_out


class FixedAttentionLayer(nn.Module):
    """TransformerEncoderLayerResidual with context (fixed attention): Q = K = LayerNorm(context), V = LayerNorm(x)."""

    @nn.compact
    def __call__(self, x, ctx, key_pad):
        ln = lambda name: nn.LayerNorm(epsilon=1e-5, name=name)
        src2 = ln("norm1")(x)
        c = ln("norm_context")(ctx)
        src2 = MultiheadAttention(D_MODEL, NHEAD, name="self_attn")(c, c, src2, key_pad)
        x = x + src2
        src2 = ln("norm2")(x)
        src2 = TorchDense(D_MODEL, name="linear2")(nn.relu(TorchDense(DIM_FF, name="linear1")(src2)))
        return x + src2


class ModuMorphNet(nn.Module):
    """One ModuMorph TransformerModel (HYPERNET, FIX_ATTENTION, POS_EMBEDDING None, no dropout): (..., L, out_dim)."""
    out_dim: int

    @nn.compact
    def __call__(self, proprio, context, pad):
        # fixed-attention context encoder (MLP, the default choice)
        ca = CustomDense(CTX_EMBED, _uniform(EMBED_INIT), _uniform(1.0 / math.sqrt(context.shape[-1])), name="context_embed_attention")(context)
        ca = nn.relu(ca)
        for i in range(LINEAR_CONTEXT_LAYER):
            ca = nn.relu(TorchDense(CTX_EMBED, name=f"context_encoder_attention_{i}")(ca))
        # hypernet context encoder (linear)
        ch = CustomDense(CTX_EMBED, _uniform(HN_EMBED_INIT), _uniform(1.0 / math.sqrt(context.shape[-1])), name="context_embed_HN")(context)
        ch = nn.relu(ch)
        for i in range(HN_CONTEXT_LAYER_NUM):
            ch = nn.relu(TorchDense(CTX_EMBED, name=f"context_encoder_HN_{i}")(ch))
        # hypernet limb embedding, x sqrt(d) (EMBEDDING_SCALE); no positional embedding (POS_EMBEDDING None)
        eb = CustomDense(D_MODEL, nn.initializers.zeros, nn.initializers.zeros, name="hnet_embed_bias")(ch)
        x = HNLinear(D_MODEL, _uniform(EMBED_INIT), name="hnet_embed_weight")(proprio, ch) + eb
        x = x * math.sqrt(D_MODEL)
        for i in range(NLAYERS):
            x = FixedAttentionLayer(name=f"layer_{i}")(x, ca, pad)
        # hypernet decoder (DECODER_DIMS = [] -> single layer)
        db = CustomDense(self.out_dim, nn.initializers.zeros, nn.initializers.zeros, name="hnet_decoder_bias_0")(ch)
        return HNLinear(self.out_dim, _uniform(DECODER_INIT), name="hnet_decoder_weight_0")(x, ch) + db


ACTION_STD = 0.9  # MODEL.ACTION_STD, ACTION_STD_FIXED True


class ModuMorphActorCritic(nn.Module):
    """ActorCritic: mu_net (2 action slots per limb, Unimal) and v_net (1 value per limb, averaged over real limbs).
    Inputs: proprio (..., L, Fp) already VecNormalize'd, context (..., L, Fc), pad (..., L) bool.
    Returns mean (..., L*2) and value (...,). The action std is the fixed 0.9."""

    @nn.compact
    def __call__(self, proprio, context, pad):
        mu = ModuMorphNet(J_SLOTS, name="mu_net")(proprio, context, pad)
        v = ModuMorphNet(1, name="v_net")(proprio, context, pad)[..., 0]
        real = (~pad).astype(jnp.float32)
        val = (v * real).sum(-1) / real.sum(-1)
        return mu.reshape(mu.shape[:-2] + (-1,)), val
