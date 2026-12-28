"""Standalone mHC (manifold-constrained hyper-connection) benchmark: MAGI-2's HyperConnection vs TileKernels.

Variants, all on the same inputs (one rank's rows, num_stream residual streams of width hidden):

* magi           -- inference/model/magi2.py HyperConnection.pre / .post, eager PyTorch.
* magi_compile   -- the same two functions under torch.compile.
* magi_tile_sk   -- magi, with the 20-iteration Sinkhorn loop replaced by TileKernels' Sinkhorn kernel.
* tile_fused     -- TileKernels' fused pre (RMS scale, sigmoids, Sinkhorn, stream mix) and post kernels.

The proj GEMM ([rows, n * hidden] x [n * hidden, 2n + n^2]) is a true-fp32 F.linear in every variant: TileKernels
takes its output as input. Accuracy is measured against an fp64 evaluation of the same math.

    python mhc.py [--tokens 28717] [--hidden 6144] [--streams 4]
"""

# The TileLang kernels below are adapted from https://github.com/deepseek-ai/TileKernels
# (tile_kernels/mhc/sinkhorn_cuda.py, pre_big_fuse_cuda.py, post_cuda.py). Changes: the backward kernels are
# dropped, and the Sinkhorn loop is reordered to MAGI-2's softmax + ``repeat`` x (column norm, row norm); upstream
# counts the softmax as the first row norm and ends on a column normalization.
#
# MIT License
#
# Copyright (c) 2026 DeepSeek
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

from __future__ import annotations

import argparse
import math

import tilelang
import torch
import torch.nn.functional as F
from tilelang import language as T

SINKHORN_ITERS = 20
SINKHORN_EPS = 1e-12
RMS_EPS = 1e-6
POST_MULT = 2.0


# ---------------------------------------------------------------------------
# MAGI-2 HyperConnection (inference/model/magi2.py), single modality
# ---------------------------------------------------------------------------


def magi_pre(s: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, sinkhorn=None):
    """Streams s [T, n, c] -> (h_post [T, n], h_res [T, n, n], branch input [T, c]), all in s's dtype."""
    T_, n = s.shape[0], s.shape[1]
    x = s.flatten(1).float()
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + RMS_EPS)
    h = F.linear(x, weight) + bias
    pre, post, res = h.split([n, n, n * n], dim=-1)
    if sinkhorn is None:
        m = torch.softmax(res.view(T_, n, n), dim=-1) + SINKHORN_EPS
        for _ in range(SINKHORN_ITERS):
            m = m / (m.sum(dim=-2, keepdim=True) + SINKHORN_EPS)
            m = m / (m.sum(dim=-1, keepdim=True) + SINKHORN_EPS)
    else:
        m = sinkhorn(res.reshape(T_, n, n))
    mixed = torch.einsum("tn,tnc->tc", torch.sigmoid(pre).to(s.dtype).float(), s.float())
    return (2 * torch.sigmoid(post)).to(s.dtype), m.to(s.dtype), mixed.to(s.dtype)


def magi_post(s: torch.Tensor, out: torch.Tensor, h_post: torch.Tensor, h_res: torch.Tensor) -> torch.Tensor:
    spread = torch.einsum("tn,tc->tnc", h_post.float(), out.float())
    return (torch.einsum("tij,tjc->tic", h_res.float(), s.float()) + spread).to(s.dtype)


@torch.no_grad()
def golden(s, weight, bias, out):
    """fp64 evaluation of the same math, no intermediate rounding."""
    T_, n = s.shape[0], s.shape[1]
    s64 = s.double()
    x = s64.flatten(1)
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + RMS_EPS)
    h = x @ weight.double().T + bias.double()
    pre, post, res = h.split([n, n, n * n], dim=-1)
    m = torch.softmax(res.view(T_, n, n), dim=-1) + SINKHORN_EPS
    for _ in range(SINKHORN_ITERS):
        m = m / (m.sum(dim=-2, keepdim=True) + SINKHORN_EPS)
        m = m / (m.sum(dim=-1, keepdim=True) + SINKHORN_EPS)
    h_post = POST_MULT * torch.sigmoid(post)
    mixed = torch.einsum("tn,tnc->tc", torch.sigmoid(pre), s64)
    new = torch.einsum("tij,tjc->tic", m, s64) + torch.einsum("tn,tc->tnc", h_post, out.double())
    return h_post, m, mixed, new


# ---------------------------------------------------------------------------
# TileKernels (TileLang) kernels
# ---------------------------------------------------------------------------

_SINKHORN_PASS_CONFIGS = {tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True}
_FUSED_PASS_CONFIGS = {
    tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    tilelang.PassConfigKey.TL_PTXAS_REGISTER_USAGE_LEVEL: 10,
    tilelang.PassConfigKey.TL_DISABLE_VECTORIZE_256: True,
}


@tilelang.jit(pass_configs=_SINKHORN_PASS_CONFIGS)
def mhc_sinkhorn_fwd_cuda(
    comb_res_mix,
    comb_res_mix_out,
    repeat: int,
    eps: float,
    token_block_size: int = 1,
    use_pdl: bool = False,
):
    num_tokens = T.dynamic('num_tokens')
    hidden_size = T.const('hidden_size')

    comb_res_mix: T.Tensor[(num_tokens, hidden_size, hidden_size), T.float32]
    comb_res_mix_out: T.Tensor[(num_tokens, hidden_size, hidden_size), T.float32]

    with T.Kernel(T.ceildiv(num_tokens, token_block_size)) as pid_x:
        if use_pdl:
            T.pdl_sync()
        comb_frag = T.alloc_fragment((token_block_size, hidden_size, hidden_size), T.float32)
        row_sum = T.alloc_fragment((token_block_size, hidden_size), T.float32)
        col_sum = T.alloc_fragment((token_block_size, hidden_size), T.float32)

        T.copy(comb_res_mix[pid_x * token_block_size, 0, 0], comb_frag)

        row_max = T.alloc_fragment((token_block_size, hidden_size), T.float32)
        T.reduce_max(comb_frag, row_max, dim=2)
        for i, j, k in T.Parallel(token_block_size, hidden_size, hidden_size):
            comb_frag[i, j, k] = T.exp(comb_frag[i, j, k] - row_max[i, j])
        T.reduce_sum(comb_frag, row_sum, dim=2)
        for i, j, k in T.Parallel(token_block_size, hidden_size, hidden_size):
            comb_frag[i, j, k] = comb_frag[i, j, k] / row_sum[i, j] + eps

        for _ in T.serial(repeat):
            T.reduce_sum(comb_frag, col_sum, dim=1)
            for i, j, k in T.Parallel(token_block_size, hidden_size, hidden_size):
                comb_frag[i, j, k] = comb_frag[i, j, k] / (col_sum[i, k] + eps)

            T.reduce_sum(comb_frag, row_sum, dim=2)
            for i, j, k in T.Parallel(token_block_size, hidden_size, hidden_size):
                comb_frag[i, j, k] = comb_frag[i, j, k] / (row_sum[i, j] + eps)

        T.copy(comb_frag, comb_res_mix_out[pid_x * token_block_size, 0, 0])
        if use_pdl:
            T.pdl_trigger()


@tilelang.jit(pass_configs=_FUSED_PASS_CONFIGS)
def mhc_pre_big_fuse_fwd_cuda(
    gemm_out_mul,
    gemm_out_sqrsum,
    mhc_scale,
    mhc_base,
    residual,
    post_mix,
    comb_mix,
    layer_input,
    rms_eps: float,
    mhc_pre_eps: float,
    mhc_sinkhorn_eps: float,
    mhc_post_mult_value: float,
    sinkhorn_repeat: int,
    hidden_block: int,
    n_splits: int = 16,
    x_dtype: T.dtype = T.bfloat16,
    use_pdl: bool = False,
):
    assert x_dtype in (T.bfloat16, T.float32)
    num_tokens = T.dynamic('num_tokens')
    mhc_mult = T.const('mhc_mult')
    mhc_mult3 = T.const('mhc_mult3')
    hidden_size = T.const('hidden_size')

    gemm_out_mul: T.Tensor[(n_splits, num_tokens, mhc_mult3), T.float32]
    gemm_out_sqrsum: T.Tensor[(n_splits, num_tokens), T.float32]
    mhc_scale: T.Tensor[(3,), T.float32]
    mhc_base: T.Tensor[(mhc_mult3,), T.float32]
    residual: T.Tensor[(num_tokens, mhc_mult, hidden_size), x_dtype]
    post_mix: T.Tensor[(num_tokens, mhc_mult), T.float32]
    comb_mix: T.Tensor[(num_tokens, mhc_mult * mhc_mult), T.float32]
    layer_input: T.Tensor[(num_tokens, hidden_size), x_dtype]

    with T.Kernel(num_tokens, threads=96) as pid:
        if use_pdl:
            T.pdl_sync()
        mixes_shared = T.alloc_shared(mhc_mult3, T.float32)
        if T.get_thread_binding() < 32:
            rms = T.alloc_fragment(1, T.float32)
            mixes = T.alloc_fragment(mhc_mult3, T.float32)
            T.clear(mixes)
            rms[0] = 0
            for i_split in T.serial(n_splits):
                rms[0] += gemm_out_sqrsum[i_split, pid]
            rms[0] = T.rsqrt(rms[0] / (mhc_mult * hidden_size) + rms_eps)
            for j in T.Parallel(mhc_mult3):
                mixes[j] = 0
                for i_split in T.serial(n_splits):
                    mixes[j] += gemm_out_mul[i_split, pid, j]
                mixes[j] *= rms[0]
            T.copy(mixes, mixes_shared, disable_tma=True)

        if T.get_thread_binding() < 32:
            cm = T.alloc_fragment((mhc_mult, mhc_mult), T.float32)
            for j in T.Parallel(mhc_mult):
                post_mix[pid, j] = T.sigmoid(mixes_shared[j + mhc_mult] * mhc_scale[1] + mhc_base[j + mhc_mult]) * mhc_post_mult_value
            for j, k in T.Parallel(mhc_mult, mhc_mult):
                cm[j, k] = mixes_shared[j * mhc_mult + k + mhc_mult * 2] * mhc_scale[2] + mhc_base[j * mhc_mult + k + mhc_mult * 2]

            row_sum = T.alloc_fragment(mhc_mult, T.float32)
            col_sum = T.alloc_fragment(mhc_mult, T.float32)

            row_max = T.alloc_fragment(mhc_mult, T.float32)
            T.reduce_max(cm, row_max, dim=1)
            for j, k in T.Parallel(mhc_mult, mhc_mult):
                cm[j, k] = T.exp(cm[j, k] - row_max[j])
            T.reduce_sum(cm, row_sum, dim=1)
            for j, k in T.Parallel(mhc_mult, mhc_mult):
                cm[j, k] = cm[j, k] / row_sum[j] + mhc_sinkhorn_eps # part of softmax

            for _ in T.serial(sinkhorn_repeat):
                T.reduce_sum(cm, col_sum, dim=0)
                for j, k in T.Parallel(mhc_mult, mhc_mult):
                    cm[j, k] = cm[j, k] / (col_sum[k] + mhc_sinkhorn_eps)

                T.reduce_sum(cm, row_sum, dim=1)
                for j, k in T.Parallel(mhc_mult, mhc_mult):
                    cm[j, k] = cm[j, k] / (row_sum[j] + mhc_sinkhorn_eps)

            for j, k in T.Parallel(mhc_mult, mhc_mult):
                comb_mix[pid, j * mhc_mult + k] = cm[j, k]
        else:
            pre_mix_shared = T.alloc_shared(mhc_mult, T.float32)
            for j in T.Parallel(mhc_mult):
                pre_mix_shared[j] = (
                    T.sigmoid(
                        mixes_shared[j] * mhc_scale[0] + mhc_base[j],
                    )
                    + mhc_pre_eps
                )
            for i0_h in T.Pipelined(hidden_size // hidden_block, num_stages=2):
                xs = T.alloc_shared((mhc_mult, hidden_block), x_dtype)
                xl = T.alloc_fragment((mhc_mult, hidden_block), T.float32)
                T.copy(residual[pid, 0, i0_h * hidden_block], xs, disable_tma=True)
                T.copy(xs, xl, disable_tma=True)

                ol = T.alloc_fragment(hidden_block, T.float32)
                T.clear(ol)

                for i_mhc in T.serial(mhc_mult):
                    pre = pre_mix_shared[i_mhc]
                    for i1_h in T.Parallel(hidden_block):
                        ol[i1_h] += pre * xl[i_mhc, i1_h]

                T.copy(ol, layer_input[pid, i0_h * hidden_block], disable_tma=True)
        if use_pdl:
            T.pdl_trigger()


@tilelang.jit(pass_configs=_FUSED_PASS_CONFIGS)
def mhc_post_fwd_cuda(
    a,
    b,
    c,
    d,
    x,
    vec: int,
    n_thr: int = 128,
    h_blk: int = 1024,
    x_dtype: T.dtype = T.bfloat16,
    use_pdl: bool = False,
):
    assert x_dtype in (T.bfloat16, T.float32)
    n = T.dynamic('n')
    mhc = T.const('mhc')
    h = T.const('h')

    a: T.Tensor[(n, mhc, mhc), T.float32]
    b: T.Tensor[(n, mhc, h), x_dtype]
    c: T.Tensor[(n, mhc), T.float32]
    d: T.Tensor[(n, h), x_dtype]
    x: T.Tensor[(n, mhc, h), x_dtype]

    with T.Kernel(n, threads=n_thr) as pid_n:
        x_frag = T.alloc_fragment((mhc, h_blk), x_dtype)
        x_acc = T.alloc_fragment((mhc, h_blk), T.float32)
        b_shared = T.alloc_shared((mhc, h_blk), x_dtype)
        d_shared = T.alloc_shared(h_blk, x_dtype)
        a_frag = T.alloc_fragment((mhc, mhc), T.float32)
        c_frag = T.alloc_fragment(mhc, T.float32)
        T.copy(a[pid_n, 0, 0], a_frag)
        T.copy(c[pid_n, 0], c_frag)
        if use_pdl:
            T.pdl_sync()
        for i0_h in T.Pipelined(T.ceildiv(h, h_blk), num_stages=2):
            T.copy(b[pid_n, 0, i0_h * h_blk], b_shared, disable_tma=True)
            T.copy(d[pid_n, i0_h * h_blk], d_shared, disable_tma=True)
            layout = T.Fragment(
                [mhc, h_blk],
                lambda i_mhco, i1_h: (i1_h // vec % n_thr, i_mhco * (h_blk // n_thr) + i1_h // vec // n_thr * vec + i1_h % vec),
            )
            T.annotate_layout({x_acc: layout, x_frag: layout})
            if x_dtype == T.bfloat16 and vec <= 2:
                for i_mhco, i1_h in T.Parallel(mhc, h_blk, loop_layout=layout):
                    x_local = T.alloc_var(T.float32)
                    x_local = T.fmul(c_frag[i_mhco], T.cast(d_shared[i1_h], T.float32))
                    for i_mhci in T.unroll(mhc):
                        x_local = T.fma(a_frag[i_mhci, i_mhco], T.cast(b_shared[i_mhci, i1_h], T.float32), x_local)
                    x_frag[i_mhco, i1_h] = x_local
            else:
                for i_mhco, i1_h in T.Parallel(mhc, h_blk, loop_layout=layout):
                    x_acc[i_mhco, i1_h] = T.fmul(c_frag[i_mhco], T.cast(d_shared[i1_h], T.float32))
                for i_mhci in T.unroll(mhc):
                    for i_mhco, i1_h in T.Parallel(mhc, h_blk, loop_layout=layout):
                        x_acc[i_mhco, i1_h] = T.fma(a_frag[i_mhci, i_mhco], T.cast(b_shared[i_mhci, i1_h], T.float32), x_acc[i_mhco, i1_h])
                T.copy(x_acc, x_frag)
            T.copy(x_frag, x[pid_n, 0, i0_h * h_blk], disable_tma=True)
        if use_pdl:
            T.pdl_trigger()


# ---------------------------------------------------------------------------
# MAGI-2 HyperConnection on the TileKernels kernels
# ---------------------------------------------------------------------------


def tile_sinkhorn(res: torch.Tensor) -> torch.Tensor:
    """softmax(-1) + eps, then MAGI-2's 20 x (column, row) normalizations, of res [T, n, n] fp32."""
    res = res.float().contiguous()
    out = torch.empty_like(res)
    mhc_sinkhorn_fwd_cuda(res, out, SINKHORN_ITERS, SINKHORN_EPS, token_block_size=8)
    return out


def tile_pre(
    s: torch.Tensor,
    weight: torch.Tensor,
    sizes,
    bias: torch.Tensor,
    scale: torch.Tensor,
    gemm=F.linear,
    chunk_rows: int = 16384,
):
    """Same outputs as :func:`magi_pre`, but h_post / h_res stay fp32 (TileKernels' interface). ``weight``
    [E * (2n + n^2), n * c] fp32 holds one block per modality, applied to the modality-sorted rows by ``sizes`` (all
    rows when E = 1); ``gemm(x, w)`` is ``x @ w.T`` on the un-normalized fp32 streams (the kernel applies the RMS
    factor). The fp32 copy of the streams is made ``chunk_rows`` rows at a time, never whole."""
    T_, n, c = s.shape
    w = weight.view(-1, bias.shape[0], n * c)
    rows = s.view(T_, n * c)
    gemm_out = torch.empty(1, T_, bias.shape[0], dtype=torch.float32, device=s.device)
    sqrsum = torch.empty(1, T_, dtype=torch.float32, device=s.device)
    start = 0
    for e, size in enumerate([T_] if w.shape[0] == 1 else sizes):
        for lo in range(start, start + size, chunk_rows):
            hi = min(lo + chunk_rows, start + size)
            x = rows[lo:hi].float()
            gemm_out[0, lo:hi] = gemm(x, w[e])
            sqrsum[0, lo:hi] = torch.linalg.vector_norm(x, dim=-1).square_()
        start += size
    post_mix = torch.empty(T_, n, dtype=torch.float32, device=s.device)
    comb_mix = torch.empty(T_, n * n, dtype=torch.float32, device=s.device)
    layer_input = torch.empty(T_, c, dtype=s.dtype, device=s.device)
    mhc_pre_big_fuse_fwd_cuda(
        gemm_out, sqrsum, scale, bias, s, post_mix, comb_mix, layer_input,
        RMS_EPS, 0.0, SINKHORN_EPS, POST_MULT, SINKHORN_ITERS,
        hidden_block=min(math.gcd(512, c), 512 if s.dtype == torch.bfloat16 else 256),
        n_splits=1, x_dtype=T.dtype(s.dtype),
    )
    return post_mix, comb_mix.view(T_, n, n), layer_input


def tile_post(s: torch.Tensor, out: torch.Tensor, h_post: torch.Tensor, h_res: torch.Tensor) -> torch.Tensor:
    """new[o] = h_post[o] * out + sum_i h_res[o, i] * s[i]; TileKernels indexes the mix as a[i, o]."""
    c = s.shape[-1]
    h_blk = math.gcd(c, 1024)
    new = torch.empty_like(s)
    mhc_post_fwd_cuda(
        h_res.float().transpose(1, 2).contiguous(), s, h_post.float().contiguous(), out, new,
        vec=math.gcd(8, h_blk // 128), n_thr=128, h_blk=h_blk, x_dtype=T.dtype(s.dtype),
    )
    return new


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------


def cuda_time_us(fn, warmup: int = 3, iters: int = 20) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) * 1e3)
    return sorted(times)[len(times) // 2]


def errors(got: torch.Tensor, ref: torch.Tensor) -> str:
    got, ref = got.double(), ref.double()
    rel_l2 = ((got - ref).norm() / ref.norm()).item()
    max_abs = (got - ref).abs().max().item()
    return f"rel_l2 {rel_l2:.2e}  max_abs {max_abs:.2e}"


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", type=int, default=28717, help="rows per rank (10 s 720p on 8 GPUs: 28717)")
    p.add_argument("--hidden", type=int, default=6144)
    p.add_argument("--streams", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(args.seed)

    dev, n, c, T_ = "cuda", args.streams, args.hidden, args.tokens
    s = torch.randn(T_, n, c, device=dev, dtype=torch.bfloat16)
    out = torch.randn(T_, c, device=dev, dtype=torch.bfloat16)
    weight = torch.randn(2 * n + n * n, n * c, device=dev) * (n * c) ** -0.5
    bias = torch.randn(2 * n + n * n, device=dev)
    scale = torch.ones(3, device=dev)

    magi_pre_c, magi_post_c = torch.compile(magi_pre), torch.compile(magi_post)
    variants = {
        "magi": (lambda: magi_pre(s, weight, bias), magi_post),
        "magi_compile": (lambda: magi_pre_c(s, weight, bias), magi_post_c),
        "magi_tile_sk": (lambda: magi_pre(s, weight, bias, sinkhorn=tile_sinkhorn), magi_post),
        "tile_fused": (lambda: tile_pre(s, weight, None, bias, scale), tile_post),
    }

    g_post, g_res, g_mixed, g_new = golden(s, weight, bias, out)
    print(f"tokens {T_}, streams {n}, hidden {c}  ({torch.cuda.get_device_name()})")
    print("\naccuracy vs fp64 (each variant runs its own pre, then its own post)")
    results = {}
    for name, (pre, post) in variants.items():
        h_post, h_res, mixed = pre()
        new = post(s, out, h_post, h_res)
        results[name] = (h_post, h_res, mixed, new)
        print(f"  {name:13s} h_post: {errors(h_post, g_post)} | h_res: {errors(h_res, g_res)}")
        print(f"  {'':13s} mixed:  {errors(mixed, g_mixed)} | post out: {errors(new, g_new)}")

    print("\ntile_fused vs magi:", " | ".join(
        f"{k}: {errors(a, b)}" for k, a, b in zip(("h_post", "h_res", "mixed", "post"), results["tile_fused"], results["magi"])))

    print("\nspeed (median of 20, us)            pre       post      total    vs magi")
    base = None
    for name, (pre, post) in variants.items():
        h_post, h_res, _ = pre()
        t_pre = cuda_time_us(pre)
        t_post = cuda_time_us(lambda: post(s, out, h_post, h_res))
        total = t_pre + t_post
        base = base or total
        print(f"  {name:30s} {t_pre:9.1f} {t_post:9.1f} {total:10.1f}    x{base / total:.2f}")

    x32 = s.view(T_, n * c).float()
    t_gemm = cuda_time_us(lambda: F.linear(x32, weight))
    print(f"\n  (fp32 proj GEMM alone, inside every pre: {t_gemm:.1f} us)")


if __name__ == "__main__":
    main()
