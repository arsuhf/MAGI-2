import argparse
import os
import time

import numpy as np
import torch
import torch.distributed as dist
from PIL import Image

import gc

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


__all__ = ["Wan2_2_VAE"]

CACHE_T = 2
# In fp16, |input| is clamped to this before encode (pixels, normally within 1) and decode (normalized latents,
# normally within ~5). Activations grow with the input: the lowest amplitudes found to overflow, over random and
# worst-case sign patterns, are ~2600 for encode and ~6500 for decode.
FP16_INPUT_LIMIT = 1000.0


class Split:
    """One spatial dim (-2: H, -1: W) shared out over the ranks, in units of latent rows / columns.

    Time is never split: feat_cache makes it sequential. Shards may be uneven (sizes differ by at most one unit).
    """

    def __init__(self, h, w):
        self.rank, self.world = dist.get_rank(), dist.get_world_size()
        # The dim whose largest shard is smallest.
        self.dim = -2 if -(-h // self.world) * w < -(-w // self.world) * h else -1
        n = h if self.dim == -2 else w
        if n < self.world:
            raise ValueError(f"{n} latent rows / columns do not split over {self.world} ranks")
        self.sizes = [n // self.world + (r < n % self.world) for r in range(self.world)]

    def shard(self, x, scale=1):
        """This rank's part of a full tensor with ``scale`` rows / columns per latent one."""
        start = sum(self.sizes[: self.rank]) * scale
        return x.narrow(self.dim, start, self.sizes[self.rank] * scale)

    def halo(self, x, before, after):
        """x with ``before`` / ``after`` (0 or 1) neighbour rows / columns added; zeros at the image borders."""
        dim, n = self.dim, x.shape[self.dim]
        prev, next_ = self.rank - 1, self.rank + 1
        edge = x.narrow(dim, 0, 1)
        lo = torch.zeros_like(edge, memory_format=torch.contiguous_format) if before else None
        hi = torch.zeros_like(edge, memory_format=torch.contiguous_format) if after else None
        ops = []
        if prev >= 0:
            if after:
                ops.append(dist.P2POp(dist.isend, edge.contiguous(), prev))
            if before:
                ops.append(dist.P2POp(dist.irecv, lo, prev))
        if next_ < self.world:
            if before:
                ops.append(dist.P2POp(dist.isend, x.narrow(dim, n - 1, 1).contiguous(), next_))
            if after:
                ops.append(dist.P2POp(dist.irecv, hi, next_))
        for work in dist.batch_isend_irecv(ops) if ops else []:
            work.wait()
        return torch.cat([t for t in (lo, x, hi) if t is not None], dim=dim)

    def gather(self, x, scale=1, dst=None):
        """The full tensor from every rank's shard: on every rank, or on rank ``dst`` only (None elsewhere)."""
        sizes = [size * scale for size in self.sizes]
        short = max(sizes) - x.shape[self.dim]
        if short:  # the collectives want equal shapes
            x = F.pad(x, (0, short) if self.dim == -1 else (0, 0, 0, short))
        x = x.contiguous()
        parts = [torch.empty_like(x) for _ in sizes] if dst in (None, self.rank) else None
        if dst is None:
            dist.all_gather(parts, x)
        else:
            dist.gather(x, parts, dst=dst)
        if parts is None:
            return None
        return torch.cat([part.narrow(self.dim, 0, size) for part, size in zip(parts, sizes)], dim=self.dim)


class CausalConv3d(nn.Conv3d):
    """
    Causal 3D convolution.

    Under a split, the caller adds the halo with :meth:`halo` before it caches the input, so that cached frames
    already hold their halo and are not sent again.
    """

    split = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._padding = (
            self.padding[2],
            self.padding[2],
            self.padding[1],
            self.padding[1],
            2 * self.padding[0],
            0,
        )
        self.padding = (0, 0, 0)

    def halo(self, x):
        if self.split is None or self._padding[0] == 0:
            return x
        return self.split.halo(x, 1, 1)

    def forward(self, x, cache_x=None):
        padding = list(self._padding)
        if self.split is not None:  # the halo stands in for the padding of the split dim
            i = 0 if self.split.dim == -1 else 2
            padding[i] = padding[i + 1] = 0
        if cache_x is not None and self._padding[4] > 0:
            cache_x = cache_x.to(x.device)
            x = torch.cat([cache_x, x], dim=2)
            padding[4] -= cache_x.shape[2]
        x = F.pad(x, padding)
        x = super().forward(x)
        return x


@torch.compile(dynamic=True)
def _rms_norm(x, gain, bias, dim):
    """RMSNorm.forward, outside the class so that every layer shares the same few graphs: the per-layer scale is
    folded into ``gain``, a tensor, instead of being a constant each graph is compiled for."""
    # F.normalize's eps (1e-12) is 0 in fp16: use its smallest normal number (6.1e-5) there. The norm itself is taken
    # in fp32, as the sum of squares overflows fp16.
    eps = 1e-12 if x.dtype == torch.float32 else torch.finfo(x.dtype).tiny
    norm = torch.linalg.vector_norm(x, dim=dim, keepdim=True, dtype=torch.float32).clamp_min(eps)
    return (x / norm).type_as(x) * gain + bias


class RMSNorm(nn.Module):
    def __init__(self, dim, channel_first=True, images=True, bias=False):
        super().__init__()
        broadcastable_dims = (1, 1, 1) if not images else (1, 1)
        shape = (dim, *broadcastable_dims) if channel_first else (dim,)

        self.channel_first = channel_first
        self.scale = dim**0.5
        self.gamma = nn.Parameter(torch.ones(shape))
        self.bias = nn.Parameter(torch.zeros(shape)) if bias else 0.0

    def forward(self, x):
        return _rms_norm(x, self.scale * self.gamma, self.bias, 1 if self.channel_first else -1)


class Upsample(nn.Upsample):
    def forward(self, x):
        """
        Fix bfloat16 support for nearest neighbor interpolation.
        """
        return super().forward(x.float()).type_as(x)


class Resample(nn.Module):
    split = None

    def __init__(self, dim, mode):
        assert mode in (
            "none",
            "upsample2d",
            "upsample3d",
            "downsample2d",
            "downsample3d",
        )
        super().__init__()
        self.dim = dim
        self.mode = mode

        # layers
        if mode == "upsample2d":
            self.resample = nn.Sequential(
                Upsample(scale_factor=(2.0, 2.0), mode="nearest-exact"),
                nn.Conv2d(dim, dim, 3, padding=1),
            )
        elif mode == "upsample3d":
            self.resample = nn.Sequential(
                Upsample(scale_factor=(2.0, 2.0), mode="nearest-exact"),
                nn.Conv2d(dim, dim, 3, padding=1),
                # nn.Conv2d(dim, dim//2, 3, padding=1)
            )
            self.time_conv = CausalConv3d(dim, dim * 2, (3, 1, 1), padding=(1, 0, 0))
        elif mode == "downsample2d":
            self.resample = nn.Sequential(
                nn.ZeroPad2d((0, 1, 0, 1)), nn.Conv2d(dim, dim, 3, stride=(2, 2))
            )
        elif mode == "downsample3d":
            self.resample = nn.Sequential(
                nn.ZeroPad2d((0, 1, 0, 1)), nn.Conv2d(dim, dim, 3, stride=(2, 2))
            )
            self.time_conv = CausalConv3d(
                dim, dim, (3, 1, 1), stride=(2, 1, 1), padding=(0, 0, 0)
            )
        else:
            self.resample = nn.Identity()

    def _resample(self, x):
        if self.split is None or self.mode == "none":
            return self.resample(x)
        # Same as self.resample, with the halo in place of the padding of the split dim.
        first, conv = self.resample
        on_w = self.split.dim == -1
        if self.mode.startswith("upsample"):
            x = self.split.halo(first(x), 1, 1)
            padding = (1, 0) if on_w else (0, 1)
        else:
            x = F.pad(x, (0, 0, 0, 1) if on_w else (0, 1, 0, 0))
            x = self.split.halo(x, 0, 1)
            padding = 0
        return F.conv2d(x, conv.weight, conv.bias, conv.stride, padding)

    def forward(
        self,
        x,
        feat_cache=None,
        feat_idx=[0],
    ):
        b, c, t, h, w = x.size()
        if self.mode == "upsample3d":
            if feat_cache is not None:
                idx = feat_idx[0]
                if feat_cache[idx] is None:
                    feat_cache[idx] = "Rep"
                    feat_idx[0] += 1
                else:
                    cache_x = x[:, :, -CACHE_T:, :, :].clone()
                    if (
                        cache_x.shape[2] < 2
                        and feat_cache[idx] is not None
                        and feat_cache[idx] != "Rep"
                    ):
                        # cache last frame of last two chunk
                        cache_x = torch.cat(
                            [
                                feat_cache[idx][:, :, -1, :, :]
                                .unsqueeze(2)
                                .to(cache_x.device),
                                cache_x,
                            ],
                            dim=2,
                        )
                    if (
                        cache_x.shape[2] < 2
                        and feat_cache[idx] is not None
                        and feat_cache[idx] == "Rep"
                    ):
                        cache_x = torch.cat(
                            [torch.zeros_like(cache_x).to(cache_x.device), cache_x],
                            dim=2,
                        )
                    if feat_cache[idx] == "Rep":
                        x = self.time_conv(x)
                    else:
                        x = self.time_conv(x, feat_cache[idx])
                    feat_cache[idx] = cache_x
                    feat_idx[0] += 1
                    x = x.reshape(b, 2, c, t, h, w)
                    x = torch.stack((x[:, 0, :, :, :, :], x[:, 1, :, :, :, :]), 3)
                    x = x.reshape(b, c, t * 2, h, w)
        t = x.shape[2]
        x = rearrange(x, "b c t h w -> (b t) c h w")
        x = self._resample(x)
        x = rearrange(x, "(b t) c h w -> b c t h w", t=t)

        if self.mode == "downsample3d":
            if feat_cache is not None:
                idx = feat_idx[0]
                if feat_cache[idx] is None:
                    feat_cache[idx] = x.clone()
                    feat_idx[0] += 1
                else:
                    cache_x = x[:, :, -1:, :, :].clone()
                    x = self.time_conv(
                        torch.cat([feat_cache[idx][:, :, -1:, :, :], x], 2)
                    )
                    feat_cache[idx] = cache_x
                    feat_idx[0] += 1

        return x


class ResidualBlock(nn.Module):
    def __init__(self, in_dim, out_dim, dropout=0.0):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim

        # layers
        self.residual = nn.Sequential(
            RMSNorm(in_dim, images=False),
            nn.SiLU(),
            CausalConv3d(in_dim, out_dim, 3, padding=1),
            RMSNorm(out_dim, images=False),
            nn.SiLU(),
            nn.Dropout(dropout),
            CausalConv3d(out_dim, out_dim, 3, padding=1),
        )
        self.shortcut = (
            CausalConv3d(in_dim, out_dim, 1) if in_dim != out_dim else nn.Identity()
        )

    def forward(
        self,
        x,
        feat_cache=None,
        feat_idx=[0],
    ):
        h = self.shortcut(x)
        for layer in self.residual:
            if isinstance(layer, CausalConv3d) and feat_cache is not None:
                idx = feat_idx[0]
                x = layer.halo(x)
                cache_x = x[:, :, -CACHE_T:, :, :].clone()
                if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                    # cache last frame of last two chunk
                    cache_x = torch.cat(
                        [
                            feat_cache[idx][:, :, -1, :, :]
                            .unsqueeze(2)
                            .to(cache_x.device),
                            cache_x,
                        ],
                        dim=2,
                    )
                x = layer(x, feat_cache[idx])
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
            else:
                x = layer(x)
        x = x + h
        return x


class AttentionBlock(nn.Module):
    """
    Causal self-attention with a single head.

    It is global over the frame: under a split, the local queries attend to every rank's keys and values.
    """

    split = None

    def __init__(self, dim):
        super().__init__()
        self.dim = dim

        # layers
        self.norm = RMSNorm(dim)
        self.to_qkv = nn.Conv2d(dim, dim * 3, 1)
        self.proj = nn.Conv2d(dim, dim, 1)

        # zero out the last layer params
        nn.init.zeros_(self.proj.weight)

    def forward(self, x):
        identity = x
        b, c, t, h, w = x.size()
        x = rearrange(x, "b c t h w -> (b t) c h w")
        x = self.norm(x)
        # compute query, key, value
        q, k, v = self.to_qkv(x).chunk(3, dim=1)
        if self.split is not None:
            k, v = self.split.gather(torch.cat([k, v], dim=1)).chunk(2, dim=1)
        q, k, v = (y.flatten(2).transpose(1, 2).unsqueeze(1).contiguous() for y in (q, k, v))

        # apply attention
        x = F.scaled_dot_product_attention(q, k, v)
        x = x.squeeze(1).permute(0, 2, 1).reshape(b * t, c, h, w)

        # output
        x = self.proj(x)
        x = rearrange(x, "(b t) c h w-> b c t h w", t=t)
        x = x + identity
        return x


def patchify(x, patch_size):
    if patch_size == 1:
        return x
    if x.dim() == 4:
        x = rearrange(x, "b c (h q) (w r) -> b (c r q) h w", q=patch_size, r=patch_size)
    elif x.dim() == 5:
        x = rearrange(
            x, "b c f (h q) (w r) -> b (c r q) f h w", q=patch_size, r=patch_size
        )
    else:
        raise ValueError(f"Invalid input shape: {x.shape}")

    return x


def unpatchify(x, patch_size):
    if patch_size == 1:
        return x

    if x.dim() == 4:
        x = rearrange(x, "b (c r q) h w -> b c (h q) (w r)", q=patch_size, r=patch_size)
    elif x.dim() == 5:
        x = rearrange(
            x, "b (c r q) f h w -> b c f (h q) (w r)", q=patch_size, r=patch_size
        )
    return x


class AvgDown3D(nn.Module):
    def __init__(self, in_channels, out_channels, factor_t, factor_s=1):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.factor_t = factor_t
        self.factor_s = factor_s
        self.factor = self.factor_t * self.factor_s * self.factor_s

        assert in_channels * self.factor % out_channels == 0
        self.group_size = in_channels * self.factor // out_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pad_t = (self.factor_t - x.shape[2] % self.factor_t) % self.factor_t
        pad = (0, 0, 0, 0, pad_t, 0)
        x = F.pad(x, pad)
        B, C, T, H, W = x.shape
        x = x.view(
            B,
            C,
            T // self.factor_t,
            self.factor_t,
            H // self.factor_s,
            self.factor_s,
            W // self.factor_s,
            self.factor_s,
        )
        x = x.permute(0, 1, 3, 5, 7, 2, 4, 6).contiguous()
        x = x.view(
            B,
            C * self.factor,
            T // self.factor_t,
            H // self.factor_s,
            W // self.factor_s,
        )
        x = x.view(
            B,
            self.out_channels,
            self.group_size,
            T // self.factor_t,
            H // self.factor_s,
            W // self.factor_s,
        )
        x = x.mean(dim=2)
        return x


class DupUp3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, factor_t, factor_s=1):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.factor_t = factor_t
        self.factor_s = factor_s
        self.factor = self.factor_t * self.factor_s * self.factor_s

        assert out_channels * self.factor % in_channels == 0
        self.repeats = out_channels * self.factor // in_channels

    def forward(self, x: torch.Tensor, first_chunk=False) -> torch.Tensor:
        x = x.repeat_interleave(self.repeats, dim=1)
        x = x.view(
            x.size(0),
            self.out_channels,
            self.factor_t,
            self.factor_s,
            self.factor_s,
            x.size(2),
            x.size(3),
            x.size(4),
        )
        x = x.permute(0, 1, 5, 2, 6, 3, 7, 4).contiguous()
        x = x.view(
            x.size(0),
            self.out_channels,
            x.size(2) * self.factor_t,
            x.size(4) * self.factor_s,
            x.size(6) * self.factor_s,
        )
        if first_chunk:
            x = x[:, :, self.factor_t - 1 :, :, :]
        return x


class DownResidualBlock(nn.Module):
    def __init__(
        self, in_dim, out_dim, dropout, mult, temporal_downsample=False, down_flag=False
    ):
        super().__init__()

        # Shortcut path with downsample
        self.avg_shortcut = AvgDown3D(
            in_dim,
            out_dim,
            factor_t=2 if temporal_downsample else 1,
            factor_s=2 if down_flag else 1,
        )

        # Main path with residual blocks and downsample
        downsamples = []
        for _ in range(mult):
            downsamples.append(ResidualBlock(in_dim, out_dim, dropout))
            in_dim = out_dim

        # Add the final downsample block
        if down_flag:
            mode = "downsample3d" if temporal_downsample else "downsample2d"
            downsamples.append(Resample(out_dim, mode=mode))

        self.downsamples = nn.Sequential(*downsamples)

    def forward(self, x, feat_cache=None, feat_idx=[0]):
        x_copy = x.clone()
        for module in self.downsamples:
            x = module(x, feat_cache, feat_idx)

        return x + self.avg_shortcut(x_copy)


class UpResidualBlock(nn.Module):
    def __init__(
        self, in_dim, out_dim, dropout, mult, temporal_upsample=False, up_flag=False
    ):
        super().__init__()
        # Shortcut path with upsample
        if up_flag:
            self.avg_shortcut = DupUp3D(
                in_dim,
                out_dim,
                factor_t=2 if temporal_upsample else 1,
                factor_s=2 if up_flag else 1,
            )
        else:
            self.avg_shortcut = None

        # Main path with residual blocks and upsample
        upsamples = []
        for _ in range(mult):
            upsamples.append(ResidualBlock(in_dim, out_dim, dropout))
            in_dim = out_dim

        # Add the final upsample block
        if up_flag:
            mode = "upsample3d" if temporal_upsample else "upsample2d"
            upsamples.append(Resample(out_dim, mode=mode))

        self.upsamples = nn.Sequential(*upsamples)

    def forward(
        self,
        x,
        feat_cache=None,
        feat_idx=[0],
        first_chunk=False,
    ):
        x_main = x.clone()
        for module in self.upsamples:
            x_main = module(x_main, feat_cache, feat_idx)
        if self.avg_shortcut is not None:
            x_shortcut = self.avg_shortcut(x, first_chunk)
            return x_main + x_shortcut
        else:
            return x_main


class Encoder3d(nn.Module):
    def __init__(
        self,
        dim=128,
        z_dim=4,
        dim_mult=[1, 2, 4, 4],
        num_res_blocks=2,
        attn_scales=[],
        temporal_downsample=[True, True, False],
        dropout=0.0,
    ):
        super().__init__()
        self.dim = dim
        self.z_dim = z_dim
        self.dim_mult = dim_mult
        self.num_res_blocks = num_res_blocks
        self.attn_scales = attn_scales
        self.temporal_downsample = temporal_downsample

        # dimensions
        dims = [dim * u for u in [1] + dim_mult]
        scale = 1.0

        # init block
        self.conv1 = CausalConv3d(12, dims[0], 3, padding=1)

        # downsample blocks
        downsamples = []
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            t_down_flag = (
                temporal_downsample[i] if i < len(temporal_downsample) else False
            )
            downsamples.append(
                DownResidualBlock(
                    in_dim=in_dim,
                    out_dim=out_dim,
                    dropout=dropout,
                    mult=num_res_blocks,
                    temporal_downsample=t_down_flag,
                    down_flag=i != len(dim_mult) - 1,
                )
            )
            scale /= 2.0
        self.downsamples = nn.Sequential(*downsamples)

        # middle blocks
        self.middle = nn.Sequential(
            ResidualBlock(out_dim, out_dim, dropout),
            AttentionBlock(out_dim),
            ResidualBlock(out_dim, out_dim, dropout),
        )

        # # output blocks
        self.head = nn.Sequential(
            RMSNorm(out_dim, images=False),
            nn.SiLU(),
            CausalConv3d(out_dim, z_dim, 3, padding=1),
        )

    def forward(self, x, feat_cache=None, feat_idx=[0]):
        if feat_cache is not None:
            idx = feat_idx[0]
            x = self.conv1.halo(x)
            cache_x = x[:, :, -CACHE_T:, :, :].clone()
            if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                cache_x = torch.cat(
                    [
                        feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device),
                        cache_x,
                    ],
                    dim=2,
                )
            x = self.conv1(x, feat_cache[idx])
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
        else:
            x = self.conv1(x)

        # downsamples
        for layer in self.downsamples:
            if feat_cache is not None:
                x = layer(x, feat_cache, feat_idx)
            else:
                x = layer(x)

        # middle
        for layer in self.middle:
            if isinstance(layer, ResidualBlock) and feat_cache is not None:
                x = layer(x, feat_cache, feat_idx)
            else:
                x = layer(x)

        # head
        for layer in self.head:
            if isinstance(layer, CausalConv3d) and feat_cache is not None:
                idx = feat_idx[0]
                x = layer.halo(x)
                cache_x = x[:, :, -CACHE_T:, :, :].clone()
                if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                    cache_x = torch.cat(
                        [
                            feat_cache[idx][:, :, -1, :, :]
                            .unsqueeze(2)
                            .to(cache_x.device),
                            cache_x,
                        ],
                        dim=2,
                    )
                x = layer(x, feat_cache[idx])
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
            else:
                x = layer(x)

        return x


class Decoder3d(nn.Module):
    def __init__(
        self,
        dim=128,
        z_dim=4,
        dim_mult=[1, 2, 4, 4],
        num_res_blocks=2,
        attn_scales=[],
        temporal_upsample=[False, True, True],
        dropout=0.0,
    ):
        super().__init__()
        self.dim = dim
        self.z_dim = z_dim
        self.dim_mult = dim_mult
        self.num_res_blocks = num_res_blocks
        self.attn_scales = attn_scales
        self.temporal_upsample = temporal_upsample

        # dimensions
        dims = [dim * u for u in [dim_mult[-1]] + dim_mult[::-1]]
        # scale = 1.0 / 2 ** (len(dim_mult) - 2)
        # init block
        self.conv1 = CausalConv3d(z_dim, dims[0], 3, padding=1)

        # middle blocks
        self.middle = nn.Sequential(
            ResidualBlock(dims[0], dims[0], dropout),
            AttentionBlock(dims[0]),
            ResidualBlock(dims[0], dims[0], dropout),
        )

        # upsample blocks
        upsamples = []
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            t_up_flag = temporal_upsample[i] if i < len(temporal_upsample) else False
            upsamples.append(
                UpResidualBlock(
                    in_dim=in_dim,
                    out_dim=out_dim,
                    dropout=dropout,
                    mult=num_res_blocks + 1,
                    temporal_upsample=t_up_flag,
                    up_flag=i != len(dim_mult) - 1,
                )
            )
        self.upsamples = nn.Sequential(*upsamples)

        # output blocks
        self.head = nn.Sequential(
            RMSNorm(out_dim, images=False),
            nn.SiLU(),
            CausalConv3d(out_dim, 12, 3, padding=1),
        )

    def forward(
        self,
        x,
        feat_cache=None,
        feat_idx=[0],
        first_chunk=False,
    ):
        if feat_cache is not None:
            idx = feat_idx[0]
            x = self.conv1.halo(x)
            cache_x = x[:, :, -CACHE_T:, :, :].clone()
            if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                cache_x = torch.cat(
                    [
                        feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device),
                        cache_x,
                    ],
                    dim=2,
                )
            x = self.conv1(x, feat_cache[idx])
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
        else:
            x = self.conv1(x)

        for layer in self.middle:
            if isinstance(layer, ResidualBlock) and feat_cache is not None:
                x = layer(x, feat_cache, feat_idx)
            else:
                x = layer(x)

        # upsamples
        for layer in self.upsamples:
            if feat_cache is not None:
                x = layer(x, feat_cache, feat_idx, first_chunk)
            else:
                x = layer(x)

        # head
        for layer in self.head:
            if isinstance(layer, CausalConv3d) and feat_cache is not None:
                idx = feat_idx[0]
                x = layer.halo(x)
                cache_x = x[:, :, -CACHE_T:, :, :].clone()
                if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                    cache_x = torch.cat(
                        [
                            feat_cache[idx][:, :, -1, :, :]
                            .unsqueeze(2)
                            .to(cache_x.device),
                            cache_x,
                        ],
                        dim=2,
                    )
                x = layer(x, feat_cache[idx])
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
            else:
                x = layer(x)
        return x


def count_conv3d(model):
    count = 0
    for m in model.modules():
        if isinstance(m, CausalConv3d):
            count += 1
    return count


class WanVAE_(nn.Module):
    def __init__(
        self,
        dim=160,
        dec_dim=256,
        z_dim=16,
        dim_mult=[1, 2, 4, 4],
        num_res_blocks=2,
        attn_scales=[],
        temporal_downsample=[True, True, False],
        dropout=0.0,
    ):
        super().__init__()
        self.dim = dim
        self.z_dim = z_dim
        self.dim_mult = dim_mult
        self.num_res_blocks = num_res_blocks
        self.attn_scales = attn_scales
        self.temporal_downsample = temporal_downsample
        self.temporal_upsample = temporal_downsample[::-1]

        # modules
        self.encoder = Encoder3d(
            dim,
            z_dim * 2,
            dim_mult,
            num_res_blocks,
            attn_scales,
            self.temporal_downsample,
            dropout,
        )
        self.conv1 = CausalConv3d(z_dim * 2, z_dim * 2, 1)
        self.conv2 = CausalConv3d(z_dim, z_dim, 1)
        self.decoder = Decoder3d(
            dec_dim,
            z_dim,
            dim_mult,
            num_res_blocks,
            attn_scales,
            self.temporal_upsample,
            dropout,
        )

    def set_split(self, split):
        for m in self.modules():
            if isinstance(m, (CausalConv3d, Resample, AttentionBlock)):
                m.split = split

    def encode(self, x, scale, parallel=False):
        """[B, 3, 1 + 4k, H, W] pixels -> latent. ``parallel``: every rank passes the same video and gets the
        whole latent."""
        self.clear_cache()
        split = Split(x.shape[-2] // 16, x.shape[-1] // 16) if parallel else None
        self.set_split(split)
        if split is not None:
            x = split.shard(x, 16)
        x = x.to(self.conv1.weight.dtype)
        if x.dtype == torch.float16:
            x = x.clamp(-FP16_INPUT_LIMIT, FP16_INPUT_LIMIT)
        x = patchify(x, patch_size=2)
        iter_ = 1 + (x.shape[2] - 1) // 4
        out = None
        for i in range(iter_):
            self._enc_conv_idx = [0]
            chunk = x[:, :, :1] if i == 0 else x[:, :, 1 + 4 * (i - 1) : 1 + 4 * i]
            out_ = self.encoder(chunk, feat_cache=self._enc_feat_map, feat_idx=self._enc_conv_idx)
            if out is None:
                out = out_.new_empty(*out_.shape[:2], iter_, *out_.shape[3:])
            out[:, :, i : i + 1] = out_
        mu, log_var = self.conv1(out).chunk(2, dim=1)
        mu = mu.float()
        if isinstance(scale[0], torch.Tensor):
            mu = (mu - scale[0].view(1, self.z_dim, 1, 1, 1)) * scale[1].view(
                1, self.z_dim, 1, 1, 1
            )
        else:
            mu = (mu - scale[0]) * scale[1]
        self.clear_cache()
        self.set_split(None)
        return mu if split is None else split.gather(mu)

    def decode(self, z, scale, parallel=False):
        """Latent -> [B, 3, 1 + 4k, H, W] pixels. ``parallel``: every rank passes the same latent; rank 0 gets the
        whole video, the others None."""
        self.clear_cache()
        split = Split(*z.shape[-2:]) if parallel else None
        self.set_split(split)
        if split is not None:
            z = split.shard(z)
        z = z.float()
        if self.conv2.weight.dtype == torch.float16:
            z = z.clamp(-FP16_INPUT_LIMIT, FP16_INPUT_LIMIT)
        if isinstance(scale[0], torch.Tensor):
            z = z / scale[1].view(1, self.z_dim, 1, 1, 1) + scale[0].view(1, self.z_dim, 1, 1, 1)
        else:
            z = z / scale[1] + scale[0]
        iter_ = z.shape[2] 
        x = self.conv2(z.to(self.conv2.weight.dtype))
        out = None
        for i in range(iter_):
            self._conv_idx = [0]
            out_ = self.decoder(
                x[:, :, i : i + 1],
                feat_cache=self._feat_map,
                feat_idx=self._conv_idx,
                first_chunk=i == 0,
            )
            out_ = unpatchify(out_, patch_size=2)
            if out is None:  # the first latent frame gives 1 frame, every other one 4
                out = out_.new_empty(*out_.shape[:2], 1 + 4 * (iter_ - 1), *out_.shape[3:])
                out[:, :, :1] = out_
            else:
                out[:, :, 1 + 4 * (i - 1) : 1 + 4 * i] = out_
        self.clear_cache()
        self.set_split(None)
        return out if split is None else split.gather(out, 16, dst=0)

    def clear_cache(self):
        self._conv_num = count_conv3d(self.decoder)
        self._conv_idx = [0]
        self._feat_map = [None] * self._conv_num
        # cache encode
        self._enc_conv_num = count_conv3d(self.encoder)
        self._enc_conv_idx = [0]
        self._enc_feat_map = [None] * self._enc_conv_num


def _video_vae(pretrained_path=None, z_dim=16, dim=160, device="cpu", **kwargs):
    # params
    cfg = dict(
        dim=dim,
        z_dim=z_dim,
        dim_mult=[1, 2, 4, 4],
        num_res_blocks=2,
        attn_scales=[],
        temporal_downsample=[True, True, True],
        dropout=0.0,
    )
    cfg.update(**kwargs)

    # init model
    with torch.device("meta"):
        model = WanVAE_(**cfg)

    # load checkpoint
    model.load_state_dict(torch.load(pretrained_path, map_location=device, weights_only=True), assign=True)

    return model


class Wan2_2_VAE:
    def __init__(
        self,
        z_dim=48,
        c_dim=160,
        vae_pth=None,
        dim_mult=[1, 2, 4, 4],
        temporal_downsample=[False, True, True],
        dtype=torch.float,
        device="cuda",
    ):
        self.dtype = dtype
        self.device = device

        self.mean = torch.tensor(
            [
                -0.2289, -0.0052, -0.1323, -0.2339, -0.2799, 0.0174, 0.1838, 0.1557,
                -0.1382, 0.0542, 0.2813, 0.0891, 0.1570, -0.0098, 0.0375, -0.1825,
                -0.2246, -0.1207, -0.0698, 0.5109, 0.2665, -0.2108, -0.2158, 0.2502,
                -0.2055, -0.0322, 0.1109, 0.1567, -0.0729, 0.0899, -0.2799, -0.1230,
                -0.0313, -0.1649, 0.0117, 0.0723, -0.2839, -0.2083, -0.0520, 0.3748,
                0.0152, 0.1957, 0.1433, -0.2944, 0.3573, -0.0548, -0.1681, -0.0667,
            ],
            dtype=dtype,
            device=device,
        )
        self.std = torch.tensor(
            [
                0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.4990, 0.4818, 0.5013,
                0.8158, 1.0344, 0.5894, 1.0901, 0.6885, 0.6165, 0.8454, 0.4978,
                0.5759, 0.3523, 0.7135, 0.6804, 0.5833, 1.4146, 0.8986, 0.5659,
                0.7069, 0.5338, 0.4889, 0.4917, 0.4069, 0.4999, 0.6866, 0.4093,
                0.5709, 0.6065, 0.6415, 0.4944, 0.5726, 1.2042, 0.5458, 1.6887,
                0.3971, 1.0600, 0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744,
            ],
            dtype=dtype,
            device=device,
        )
        self.scale = [self.mean, 1.0 / self.std]

        # init model
        self.vae = (
            _video_vae(
                pretrained_path=vae_pth,
                z_dim=z_dim,
                dim=c_dim,
                dim_mult=dim_mult,
                temporal_downsample=temporal_downsample,
            )
            .eval()
            .requires_grad_(False)
            .to(device)
        )

    def encode(self, video, parallel=False):
        return self.vae.encode(video, self.scale, parallel)

    def decode(self, z, parallel=False):
        video = self.vae.decode(z, self.scale, parallel)
        return None if video is None else video.float().clamp_(-1, 1)

    def to(self, *args, **kwargs):
        self.mean = self.mean.to(*args, **kwargs)
        self.std = self.std.to(*args, **kwargs)
        self.scale = [self.mean, 1.0 / self.std]
        self.vae = self.vae.to(*args, **kwargs)
        return self


def get_vae2_2(model_path, device="cuda", weight_dtype=torch.float32) -> Wan2_2_VAE:
    vae = Wan2_2_VAE(vae_pth=model_path, device=device)
    vae.vae.to(weight_dtype)  # the latent mean / std stay in fp32
    vae.vae.requires_grad_(False)
    vae.vae.eval()
    gc.collect()
    torch.cuda.empty_cache()
    return vae


HEIGHT, WIDTH, FRAMES = 720, 1280, 249  # 10 s at 25 fps -> 63 latent frames
VAE_PATH = os.path.join(os.environ.get("MAGI2_CKPT_ROOT", "ckpt"), "vae", "Wan2.2_VAE.pth")


def load_video(height, width, frames, device) -> torch.Tensor:
    """[1, 3, T, H, W] in [-1, 1]: a slow pan over the sample image."""
    image = Image.open("assets/sample_000.jpeg").convert("RGB").resize((width + frames, height), Image.Resampling.LANCZOS)
    pixels = torch.from_numpy(np.array(image)).to(device).permute(2, 0, 1).float() / 127.5 - 1
    return torch.stack([pixels[:, :, i : i + width] for i in range(frames)], dim=1)[None]


def timed(label, fn, x, **kwargs):
    if dist.is_initialized():
        dist.barrier()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    out = fn(x, **kwargs)
    torch.cuda.synchronize()
    seconds, peak = time.perf_counter() - start, torch.cuda.max_memory_allocated() / 2**30
    if out is not None and (not dist.is_initialized() or dist.get_rank() == 0):
        print(f"{label:20s} {seconds:6.2f}s  peak {peak:5.1f} GiB  {tuple(x.shape)} -> {tuple(out.shape)}", flush=True)
    return out


def report(label, out, ref, peak):
    """``peak``: the value range, for the PSNR."""
    diff = (out - ref).abs()
    psnr = 10 * torch.log10(peak**2 / diff.square().mean().clamp_min(1e-20))
    print(f"{label:20s} max err {diff.max():.2e}  psnr {psnr:.1f} dB  finite {bool(out.isfinite().all())}", flush=True)


def bench_request(vae, args, device, parallel):
    """The VAE work of one generation: encode ``--refs`` reference images, decode the target, copy it to the host."""
    from inference.pipeline.references import prepare_reference_image

    main_rank = not dist.is_initialized() or dist.get_rank() == 0
    images = []
    for i in range(args.refs):
        pixels = torch.from_numpy(prepare_reference_image(f"assets/sample_00{i % 2}.jpeg")).to(device)
        images.append(pixels.permute(3, 0, 1, 2)[None].float() / 127.5 - 1)
    # The target latent: a short clip's, repeated in time.
    clip = vae.encode(load_video(args.height, args.width, 17, device), parallel=parallel)
    frames = 1 + (args.frames - 1) // 4
    latent = clip.repeat(1, 1, -(-frames // clip.shape[2]), 1, 1)[:, :, :frames]
    for image in images:  # warm-up: compilation, cuDNN, NCCL
        vae.encode(image, parallel=parallel)
    vae.decode(clip, parallel=parallel)

    for run in range(args.runs):
        if main_rank:
            print(f"-- run {run}", flush=True)
        for i, image in enumerate(images):
            timed(f"encode ref {i}", vae.encode, image, parallel=parallel)
        video = timed("decode target", vae.decode, latent, parallel=parallel)
        if main_rank:
            start = time.perf_counter()
            for chunk in video[0].split(16, dim=1):  # as Magi2Pipeline._decode_video
                chunk.mul(0.5).add(0.5).clamp(0, 1).mul(255).permute(1, 2, 3, 0).to(torch.uint8).cpu()
            print(f"{'uint8 to host':20s} {time.perf_counter() - start:6.2f}s  finite {bool(video.isfinite().all())}", flush=True)
        del video


@torch.no_grad()
def main():
    """python wan2_2_vae.py                                            one GPU
    torchrun --nproc_per_node=8 wan2_2_vae.py --dtype fp16 --check   split over 8, against one GPU in fp32
    torchrun --nproc_per_node=8 wan2_2_vae.py --dtype fp16 --refs 3 --width 2208 --height 960 --frames 749
                                                                     a 30 s 21:9 1080p request with 3 image references"""
    p = argparse.ArgumentParser()
    p.add_argument("--dtype", choices=("fp32", "fp16"), default="fp32")
    p.add_argument("--check", action="store_true", help="compare with a single-GPU fp32 run")
    p.add_argument("--height", type=int, default=HEIGHT)
    p.add_argument("--width", type=int, default=WIDTH)
    p.add_argument("--frames", type=int, default=FRAMES, help="1 + 4k")
    p.add_argument("--refs", type=int, default=0, help="time a request with this many image references instead")
    p.add_argument("--runs", type=int, default=2, help="with --refs")
    args = p.parse_args()

    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
    torch.cuda.set_device(device)
    if "WORLD_SIZE" in os.environ:
        os.environ["NCCL_NVLS_ENABLE"] = "0"  # communicator creation fails with NVLS on this machine
        dist.init_process_group(backend="nccl", device_id=device)
    parallel = dist.is_initialized() and dist.get_world_size() > 1

    dtype = {"fp32": torch.float32, "fp16": torch.float16}[args.dtype]
    vae = get_vae2_2(VAE_PATH, device, weight_dtype=dtype)
    if args.refs:
        bench_request(vae, args, device, parallel)
        if dist.is_initialized():
            dist.destroy_process_group()
        return

    video = load_video(args.height, args.width, args.frames, device)
    for run in range(2):
        timed(f"encode image, run {run}", vae.encode, video[:, :, :1], parallel=parallel)
        latent = timed(f"encode video, run {run}", vae.encode, video, parallel=parallel)
        decoded = timed(f"decode video, run {run}", vae.decode, latent, parallel=parallel)

    if decoded is not None:
        report("reconstruction", decoded, video, 2.0)

    if args.check:
        # The decoders are compared on the same latent, the reference one.
        vae32 = get_vae2_2(VAE_PATH, device, weight_dtype=torch.float32)
        ref_latent = timed("ref encode", vae32.encode, video)
        ref_decoded = timed("ref decode", vae32.decode, ref_latent)
        if parallel:
            dist.broadcast(ref_latent, src=0)
        decoded = vae.decode(ref_latent, parallel=parallel)
        if decoded is not None:
            report("latent", latent, ref_latent, ref_latent.max() - ref_latent.min())
            report("video", decoded, ref_decoded, 2.0)
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
