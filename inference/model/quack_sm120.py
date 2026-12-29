# Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Use of this source code is governed by the license in the LICENSE file at the root of this repository.

"""A fix for Quack's block-scaled (MXFP8) GEMMs on SM120 (RTX PRO 6000, RTX 5090), for the pinned Quack and CuTe-DSL.

Quack's ``_mask_sf_block`` loops with ``range_constexpr``, which only CuTe-DSL's preprocessor understands, but it is
traced as plain Python and so raises. Its loop is over a static size: Python's own ``range`` traces to the same code."""

import cutlass
import cutlass.cute as cute
from quack.gemm_kernel import sm120


def _mask_sf_block(tCrSF, k_block, valid, scale_vec):
    dtype = {4: cutlass.Uint32, 2: cutlass.Uint16}.get(scale_vec, cutlass.Uint8)
    v = cute.recast_tensor(cute.filter_zeros(tCrSF[None, None, k_block]), dtype)
    for i in range(cute.size(v)):
        v[i] = cutlass.select_(valid, v[i], dtype(0))


def apply() -> None:
    sm120._mask_sf_block = _mask_sf_block
