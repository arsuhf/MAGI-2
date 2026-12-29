"""cuDNN MXFP8 attention forward vs torch SDPA BF16 on Blackwell.

MXFP8 (cuDNN ``sdpa_mxfp8``): Q and K are E4M3 with one UE8M0 scale per 32 elements along head_dim, V is E4M3 with
one scale per 32 keys, cuDNN quantizes P itself (fixed 2^8 scale) and writes a BF16 O. Measured on one B200 at
S = 229376, 8 heads, head_dim 128, non-causal: 1.25x the speed of FA4 BF16, rel L2 5.4e-2 / cosine 0.9985 against
BF16 (vs fp32: BF16 2.3e-3, MXFP8 5.4e-2). Quantization is not in the kernel time; here it is torch.compile'd PyTorch.

Needs nvidia-cudnn-frontend >= 1.35 with a cuDNN >= 9.26 backend:

    python sdpa_mxfp8.py [--seqlens 32768 229376] [--heads 8] [--kv-heads 8] [--head-dim 128]
"""

from __future__ import annotations

import argparse
import math

import cudnn
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

SF_VEC = 32  # elements per UE8M0 scale
MAX_GRAPHS = 8  # cuDNN graphs kept per CudnnMxfp8Sdpa, one per shape
E4M3_MAX = torch.finfo(torch.float8_e4m3fn).max


# ---------------------------------------------------------------------------
# MXFP8 quantization
# ---------------------------------------------------------------------------


def mxfp8_quantize(x: torch.Tensor, dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    """x -> (E4M3 x, UE8M0 scales with the group axis at ``dim``): one power-of-two scale per 32 elements along
    ``dim`` (zero-padded last group), 2^ceil(log2(amax / 448)) so no group saturates."""
    dim = dim % x.ndim
    size = x.shape[dim]
    groups = math.ceil(size / SF_VEC)
    pad = [0, 0] * (x.ndim - 1 - dim) + [0, groups * SF_VEC - size]
    blocks = F.pad(x.float(), pad).unflatten(dim, (groups, SF_VEC))
    amax = blocks.abs().amax(dim=dim + 1, keepdim=True)
    mantissa, exponent = torch.frexp(amax)
    exponent = (exponent - 9 + (mantissa > 0.875)).clamp(-127, 127)
    exponent = torch.where(amax == 0, 0, exponent)
    x8 = (blocks / torch.exp2(exponent.float())).clamp(-E4M3_MAX, E4M3_MAX)
    x8 = x8.flatten(dim, dim + 1).narrow(dim, 0, size).to(torch.float8_e4m3fn).contiguous()
    return x8, (exponent + 127).to(torch.uint8).view(torch.float8_e8m0fnu).squeeze(dim + 1)


def to_f8_128x4(sf: torch.Tensor) -> tuple[torch.Tensor, int, int]:
    """UE8M0 scales (B, MN, H, SF_K) -> (cuDNN F8_128x4 buffer (B, H, MN/128, SF_K/4, 32, 4, 4), MN padded to 128,
    SF_K padded to 4). Byte (m, k) of a 128 x 4 tile sits at (m % 32) * 16 + (m // 32) * 4 + k."""
    batch, mn, heads, sf_k = sf.shape
    rest_m, rest_k = math.ceil(mn / 128), math.ceil(sf_k / 4)
    raw = F.pad(sf.permute(0, 2, 1, 3).view(torch.uint8), (0, 4 * rest_k - sf_k, 0, 128 * rest_m - mn))
    tiles = raw.reshape(batch, heads, rest_m, 4, 32, rest_k, 4).permute(0, 1, 2, 5, 4, 3, 6)
    return tiles.contiguous().view(sf.dtype), 128 * rest_m, 4 * rest_k


@torch.compile
def quantize_qkv(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> dict:
    """BF16 Q / K / V (B, S, H, D) -> the MXFP8 operands of :class:`CudnnMxfp8Sdpa`."""
    q8, sfq = mxfp8_quantize(q, -1)
    k8, sfk = mxfp8_quantize(k, -1)
    v8, sfv = mxfp8_quantize(v, 1)
    sfq, qm, qk = to_f8_128x4(sfq)
    sfk, km, kk = to_f8_128x4(sfk)
    sfv, vm, vk = to_f8_128x4(sfv.permute(0, 3, 2, 1))  # V: MN = head_dim, K = key groups
    return {"q": q8, "k": k8, "v": v8, "sfq": (sfq, qm, qk), "sfk": (sfk, km, kk), "sfv": (sfv, vm, vk)}


def quantize_qkv_chunked(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, rows: int) -> dict:
    """:func:`quantize_qkv` of sequences of one length, ``rows`` (a multiple of 128) at a time: its fp32 copies are
    several times the size of the result."""
    if q.shape[1] != k.shape[1] or q.shape[1] <= rows:
        return quantize_qkv(q, k, v)
    out = {name: torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=x.device) for name, x in zip("qkv", (q, k, v))}
    scales = []
    for start in range(0, q.shape[1], rows):
        part = quantize_qkv(*(x[:, start : start + rows] for x in (q, k, v)))
        for name in "qkv":
            out[name][:, start : start + rows] = part[name]
        scales.append([part[name] for name in ("sfq", "sfk", "sfv")])
    # q and k have a tile of scales per 128 rows, v one per 4 groups of 32 rows.
    for name, dim, parts in zip(("sfq", "sfk", "sfv"), (2, 2, 3), zip(*scales)):
        tiles, mn, sf_k = zip(*parts)
        out[name] = (torch.cat(tiles, dim=dim), *((sum(mn), sf_k[0]) if dim == 2 else (mn[0], sum(sf_k))))
    return out


# ---------------------------------------------------------------------------
# cuDNN MXFP8 SDPA
# ---------------------------------------------------------------------------


def _bshd(s: int, h: int, d: int) -> list[int]:
    """Strides of a (B, S, H, D) tensor seen as cuDNN's (B, H, S, D)."""
    return [s * h * d, d, h * d, 1]


class CudnnMxfp8Sdpa:
    """Non-causal MXFP8 attention forward with a BF16 (B, S, H, D) output; one cuDNN graph per shape, built on first
    use; the ``MAX_GRAPHS`` most recently used are kept. Inputs come from :func:`quantize_qkv`; K / V may have
    fewer heads than Q (GQA).

    ``sinks`` [H] are fp32 logits, one per Q head, that join every row's softmax but carry no value. Inaccurate when a
    sink dominates its row (the real tokens' probabilities round to zero in FP8); MAGI-2's sinks are close to 0."""

    def __init__(self) -> None:
        self.kernel_cache = cudnn.create_kernel_cache()
        self.handle = cudnn.create_handle()
        self.graphs: dict = {}

    def _build(self, b: int, s_q: int, s_kv: int, h: int, h_kv: int, d: int, scale: float, sink: bool, mx: dict):
        E4, E8, R = cudnn.data_type.FP8_E4M3, cudnn.data_type.FP8_E8M0, cudnn.tensor_reordering.F8_128x4
        g = cudnn.pygraph(
            io_data_type=cudnn.data_type.BFLOAT16,
            intermediate_data_type=cudnn.data_type.FLOAT,
            compute_data_type=cudnn.data_type.FLOAT,
            handle=self.handle,
            is_dynamic_shape_enabled=True,
            kernel_cache=self.kernel_cache
        )
        tq = g.tensor(dim=[b, h, s_q, d], stride=_bshd(s_q, h, d), data_type=E4, name="q")
        tk = g.tensor(dim=[b, h_kv, s_kv, d], stride=_bshd(s_kv, h_kv, d), data_type=E4, name="k")
        tv = g.tensor(dim=[b, h_kv, s_kv, d], stride=_bshd(s_kv, h_kv, d), data_type=E4, name="v")

        def sf_tensor(name, heads, rows, cols):
            stride = [heads * rows * cols, rows * cols, cols, 1]
            return g.tensor(dim=[b, heads, rows, cols], stride=stride, data_type=E8, reordering_type=R, name=name)

        (_, qm, qk), (_, km, kk), (_, vm, vk) = mx["sfq"], mx["sfk"], mx["sfv"]
        tsq, tsk = sf_tensor("sfq", h, qm, qk), sf_tensor("sfk", h_kv, km, kk)
        tsv = sf_tensor("sfv", h_kv, vk, vm)  # cuDNN's V scale dims: (key groups, head_dim)
        tsink, kwargs = None, {}
        if sink:
            tsink = g.tensor(dim=[1, h, 1, 1], stride=[h, 1, 1, 1], data_type=cudnn.data_type.FLOAT, name="sink")
            kwargs["sink_token"] = tsink
        outs = g.sdpa_mxfp8(
            tq, tk, tv, tsq, tsk, tsv, attn_scale=scale, generate_stats=False, use_causal_mask=False, **kwargs
        )
        outs = list(outs) if isinstance(outs, (tuple, list)) else [outs]
        o, extras = outs[0], [t for t in outs[1:] if t is not None]
        o.set_output(True).set_dim([b, h, s_q, d]).set_stride(_bshd(s_q, h, d)).set_data_type(cudnn.data_type.BFLOAT16)
        for t in extras:
            t.set_output(True).set_data_type(cudnn.data_type.FLOAT)
        g.validate()
        g.build_operation_graph()
        g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
        g.check_support()
        g.build_plans()
        ws = torch.empty(g.get_workspace_size(), device="cuda", dtype=torch.uint8)
        amax = torch.empty(1, 1, 1, 1, device="cuda", dtype=torch.float32)
        return g, (tq, tk, tv, tsq, tsk, tsv, o), tsink, extras, ws, amax

    def __call__(
        self, mx: dict, scale: float, out: torch.Tensor | None = None, sinks: torch.Tensor | None = None
    ) -> torch.Tensor:
        b, s_q, h, d = mx["q"].shape
        s_kv, h_kv = mx["k"].shape[1], mx["k"].shape[2]
        key = (b, s_q, s_kv, h, h_kv, d, scale, sinks is not None)
        if key not in self.graphs:
            if len(self.graphs) >= MAX_GRAPHS:
                torch.cuda.synchronize()  # the evicted graph may still be running
                del self.graphs[next(iter(self.graphs))]
            self.graphs[key] = self._build(*key, mx)
        self.graphs[key] = self.graphs.pop(key)  # dicts keep insertion order: the least recently used comes first
        g, (tq, tk, tv, tsq, tsk, tsv, o), tsink, extras, ws, amax = self.graphs[key]
        if out is None:
            out = torch.empty(b, s_q, h, d, device=mx["q"].device, dtype=torch.bfloat16)
        pack = {tq: mx["q"], tk: mx["k"], tv: mx["v"], tsq: mx["sfq"][0], tsk: mx["sfk"][0], tsv: mx["sfv"][0], o: out}
        pack.update({t: amax for t in extras})
        if sinks is not None:
            pack[tsink] = sinks.float().contiguous().view(1, h, 1, 1)
        g.execute(pack, ws, handle=self.handle)
        return out


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------


def torch_sdpa(q, k, v, scale):
    """torch SDPA on (B, S, H, D) BF16, GQA when K / V have fewer heads."""
    out = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), scale=scale, enable_gqa=k.shape[2] != q.shape[2]
    )
    return out.transpose(1, 2)


def fp32_reference(q, k, v, scale, chunk=2048):
    """Exact fp32 attention, query chunk by query chunk."""
    rep = q.shape[2] // k.shape[2]
    kf = k[0].float().repeat_interleave(rep, dim=1).transpose(0, 1)
    vf = v[0].float().repeat_interleave(rep, dim=1).transpose(0, 1)
    out = torch.empty(q.shape, dtype=torch.float32, device=q.device)
    for s in range(0, q.shape[1], chunk):
        p = torch.softmax(q[0, s : s + chunk].float().transpose(0, 1) @ kf.transpose(1, 2) * scale, dim=-1)
        out[0, s : s + chunk] = (p @ vf).transpose(0, 1)
    return out


def cuda_ms(fn, warmup: int = 3, iters: int = 10) -> float:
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
        times.append(start.elapsed_time(end))
    return sorted(times)[len(times) // 2]


def errors(got: torch.Tensor, ref: torch.Tensor) -> str:
    got, ref = got.double().flatten(), ref.double().flatten()
    rel = ((got - ref).norm() / ref.norm()).item()
    cos = F.cosine_similarity(got, ref, dim=0).item()
    return f"rel_l2 {rel:.2e}  cos {cos:.6f}"


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seqlens", type=int, nargs="+", default=[32768, 229376])
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--kv-heads", type=int, default=8)
    p.add_argument("--head-dim", type=int, default=128)
    p.add_argument("--fp32-max-seqlen", type=int, default=32768, help="fp32 reference up to this length")
    args = p.parse_args()
    h, h_kv, d = args.heads, args.kv_heads, args.head_dim
    scale = d**-0.5
    print(f"{torch.cuda.get_device_name()}, torch {torch.__version__}, cudnn-frontend {cudnn.__version__} "
          f"(backend {cudnn.backend_version()}); heads {h}/{h_kv}, head_dim {d}, non-causal")

    mxfp8 = CudnnMxfp8Sdpa()
    for s in args.seqlens:
        torch.manual_seed(0)
        q = torch.randn(1, s, h, d, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(1, s, h_kv, d, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(1, s, h_kv, d, device="cuda", dtype=torch.bfloat16)
        flops = 4 * s * s * h * d
        mx = quantize_qkv(q, k, v)

        runs = {"torch sdpa bf16 (default)": lambda: torch_sdpa(q, k, v, scale)}
        for name, backend in (("torch sdpa bf16 (cudnn)", SDPBackend.CUDNN_ATTENTION),
                              ("torch sdpa bf16 (flash)", SDPBackend.FLASH_ATTENTION)):
            runs[name] = lambda backend=backend: _with_backend(backend, lambda: torch_sdpa(q, k, v, scale))
        runs["cuDNN MXFP8"] = lambda: mxfp8(mx, scale)

        ref = torch_sdpa(q, k, v, scale)
        exact = fp32_reference(q, k, v, scale) if s <= args.fp32_max_seqlen else None
        print(f"\nS = {s} ({flops / 1e12:.1f} TFLOP per call)")
        base = None
        for name, fn in runs.items():
            try:
                out = fn()
                ms = cuda_ms(fn)
            except Exception as e:  # noqa: BLE001
                print(f"  {name:26s} n/a: {type(e).__name__}: {str(e).splitlines()[0][:120]}")
                continue
            base = base or ms
            line = f"  {name:26s} {ms:8.2f} ms  {flops / ms / 1e9:6.0f} TFLOP/s  x{base / ms:.2f}"
            if name != "torch sdpa bf16 (default)":
                line += f" | vs torch bf16: {errors(out, ref)}"
            if exact is not None:
                line += f" | vs fp32: {errors(out, exact)}"
            print(line)
        quant_ms = cuda_ms(lambda: quantize_qkv(q, k, v), warmup=1, iters=3)
        print(f"  (MXFP8 quantization of Q / K / V, torch.compile'd PyTorch, not in the kernel time: {quant_ms:.2f} ms)")
        del q, k, v, mx, ref, exact
        torch.cuda.empty_cache()


def _with_backend(backend, fn):
    with sdpa_kernel(backend):
        return fn()


if __name__ == "__main__":
    from torch.nn.attention import activate_flash_attention_impl
    activate_flash_attention_impl("FA4")

    main()
