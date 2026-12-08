# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU kernel for ``corner_subpix``.

scikit-image loops over the corners on the host. For each one it computes
the Sobel gradients of a window of the zero-padded image, sums of the
gradient products (some weighted by the window coordinates), solves two
2x2 normal equations (a "dot" model and an "edge" model), computes the
residual variance of each model, and classifies the corner with an F-test.

Here one warp handles one corner:

1. each lane takes window pixels in a strided loop, computes their Sobel
   gradients from the image (zero outside the image, which is what the
   zero padding in scikit-image amounts to) and accumulates the nine sums;
   a butterfly shuffle reduction gives every lane the totals, and every
   lane solves both systems;
2. a second loop recomputes the gradients (the reads hit the L1 cache) and
   accumulates the two residual variances; lane 0 classifies the corner and
   writes the position.

No image-sized temporaries are created: the kernel reads the input in its
own dtype and converts each value.
"""

import functools
import operator

import cupy as cp
import numpy as np

_c_types = {
    np.bool_: "bool",
    np.uint8: "unsigned char",
    np.int8: "signed char",
    np.uint16: "unsigned short",
    np.int16: "short",
    np.uint32: "unsigned int",
    np.int32: "int",
    np.uint64: "unsigned long long",
    np.int64: "long long",
    np.float32: "float",
    np.float64: "double",
}

WARPS_PER_BLOCK = 4

_subpix_src = r"""
typedef {in_t} T;
typedef {f_t} F;
#define FULL_MASK 0xffffffffu

__device__ __forceinline__ F _load(const T* img, int H, int W, int y, int x)
{{
    if (y < 0 || y >= H || x < 0 || x >= W) return F(0);
    return static_cast<F>(img[(long long)y * W + x]);
}}

// Sobel gradients at (y, x), as ndi.sobel: derivative (-1, 0, 1) along
// the axis, smoothing (1, 2, 1) along the other one
__device__ __forceinline__ void _sobel(
    const T* img, int H, int W, int y, int x, F& gy, F& gx)
{{
    F a00 = _load(img, H, W, y - 1, x - 1);
    F a01 = _load(img, H, W, y - 1, x);
    F a02 = _load(img, H, W, y - 1, x + 1);
    F a10 = _load(img, H, W, y, x - 1);
    F a12 = _load(img, H, W, y, x + 1);
    F a20 = _load(img, H, W, y + 1, x - 1);
    F a21 = _load(img, H, W, y + 1, x);
    F a22 = _load(img, H, W, y + 1, x + 1);
    gy = (a20 - a00) + F(2) * (a21 - a01) + (a22 - a02);
    gx = (a02 - a00) + F(2) * (a12 - a10) + (a22 - a20);
}}

// products rounded on their own (no contraction into an FMA)
__device__ __forceinline__ float _mul_rn(float a, float b)
{{
    return __fmul_rn(a, b);
}}
__device__ __forceinline__ double _mul_rn(double a, double b)
{{
    return __dmul_rn(a, b);
}}

__device__ __forceinline__ F _warp_sum(F v)
{{
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(FULL_MASK, v, o);
    return v;
}}

extern "C" __global__ void cucim_corner_subpix(
    const T* __restrict__ img, int H, int W,
    const long long* __restrict__ corners, int K, int wext,
    double t_crit_dot, double t_crit_edge, F* __restrict__ out)
{{
    const int lane = threadIdx.x & 31;
    const int k = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (k >= K) return;  // the whole warp leaves together
    const long long cy = corners[2 * k];
    const long long cx = corners[2 * k + 1];
    const F nan = F(CUDART_NAN);
    // scikit-image pads the image by wext, and its Sobel crop needs one
    // pixel more: corners on the outermost row or column (or outside the
    // image) raise an error there; they are NaN here
    if (cy < 1 || cy > H - 2 || cx < 1 || cx > W - 2) {{
        if (lane == 0) {{ out[2 * k] = nan; out[2 * k + 1] = nan; }}
        return;
    }}
    const int y0 = (int)cy, x0 = (int)cx;
    const int n = 2 * wext + 1;
    const int npix = n * n;

    // 1. sums of the gradient products, unweighted and weighted by x and y
    F axx = 0, axy = 0, ayy = 0;
    F bxx_x = 0, bxx_y = 0, bxy_x = 0, bxy_y = 0, byy_x = 0, byy_y = 0;
    for (int p = lane; p < npix; p += 32) {{
        int dy = p / n;
        int dx = p - dy * n;
        dy -= wext;
        dx -= wext;
        F gy, gx;
        _sobel(img, H, W, y0 + dy, x0 + dx, gy, gx);
        F xx = gx * gx, xy = gx * gy, yy = gy * gy;
        F fx = F(dx), fy = F(dy);
        axx += xx; axy += xy; ayy += yy;
        bxx_x += xx * fx; bxx_y += xx * fy;
        bxy_x += xy * fx; bxy_y += xy * fy;
        byy_x += yy * fx; byy_y += yy * fy;
    }}
    axx = _warp_sum(axx); axy = _warp_sum(axy); ayy = _warp_sum(ayy);
    bxx_x = _warp_sum(bxx_x); bxx_y = _warp_sum(bxx_y);
    bxy_x = _warp_sum(bxy_x); bxy_y = _warp_sum(bxy_y);
    byy_x = _warp_sum(byy_x); byy_y = _warp_sum(byy_y);

    // 2. both normal equations have the determinant axx*ayy - axy^2
    // (products rounded separately, so that a determinant that is exactly
    // zero, e.g. axx == ayy == axy, stays zero)
    F det = _mul_rn(axx, ayy) - _mul_rn(axy, axy);
    // Keep the usual solve unchanged. Large finite gradient sums can
    // overflow their products even though the solution is representable.
    // Scale both systems (including their right-hand sides) together;
    // leave the gradients and residual variances in their original units.
    if (!isfinite(det)) {{
        const F scale = fmax(axx, ayy);
        axx /= scale; axy /= scale; ayy /= scale;
        bxx_x /= scale; bxx_y /= scale;
        bxy_x /= scale; bxy_y /= scale;
        byy_x /= scale; byy_y /= scale;
        det = _mul_rn(axx, ayy) - _mul_rn(axy, axy);
    }}
    if (det == F(0)) {{
        // np.linalg.solve raises LinAlgError: not classified
        if (lane == 0) {{ out[2 * k] = nan; out[2 * k + 1] = nan; }}
        return;
    }}
    // dot:  [axx -axy; -axy ayy] e = (bxx_y - bxy_x, byy_x - bxy_y)
    // edge: [ayy  axy;  axy axx] e = (byy_y + bxy_x, bxx_x + bxy_y)
    const F b0d = bxx_y - bxy_x, b1d = byy_x - bxy_y;
    const F b0e = byy_y + bxy_x, b1e = bxx_x + bxy_y;
    const F ey_dot = (ayy * b0d + axy * b1d) / det;
    const F ex_dot = (axy * b0d + axx * b1d) / det;
    const F ey_edge = (axx * b0e - axy * b1e) / det;
    const F ex_edge = (ayy * b1e - axy * b0e) / det;

    // 3. residual variance of each model
    F var_dot = 0, var_edge = 0;
    for (int p = lane; p < npix; p += 32) {{
        int dy = p / n;
        int dx = p - dy * n;
        dy -= wext;
        dx -= wext;
        F gy, gx;
        _sobel(img, H, W, y0 + dy, x0 + dx, gy, gx);
        F xx = gx * gx, xy = gx * gy, yy = gy * gy;
        F ryd = F(dy) - ey_dot, rxd = F(dx) - ex_dot;
        F rye = F(dy) - ey_edge, rxe = F(dx) - ex_edge;
        var_dot += xx * (ryd * ryd) - F(2) * xy * (rxd * ryd) + yy * (rxd * rxd);
        var_edge += yy * (rye * rye) + F(2) * xy * (rxe * rye) + xx * (rxe * rxe);
    }}
    var_dot = _warp_sum(var_dot);
    var_edge = _warp_sum(var_edge);
    if (lane != 0) return;

    // 4. F-test: dot if t > t_crit_dot, edge if t < t_crit_edge
    const double eps = 2.220446049250313e-16;  // np.spacing(1)
    double t;
    if ((double)var_dot < eps && (double)var_edge < eps) {{
        t = CUDART_NAN;
    }} else if (var_dot == F(0)) {{
        t = CUDART_INF;
    }} else {{
        t = (double)(var_edge / var_dot);
    }}
    // Both tests can accept when alpha < 0.5; scikit-image then leaves
    // the corner unclassified, just as when neither test accepts.
    const int corner_class = int(t < t_crit_edge) - int(t > t_crit_dot);
    if (corner_class == -1) {{
        out[2 * k] = F(y0) + ey_dot;
        out[2 * k + 1] = F(x0) + ex_dot;
    }} else if (corner_class == 1) {{
        out[2 * k] = F(y0) + ey_edge;
        out[2 * k + 1] = F(x0) + ex_edge;
    }} else {{
        out[2 * k] = nan;
        out[2 * k + 1] = nan;
    }}
}}
"""


@cp.memoize(for_each_device=True)
def _get_subpix_kernel(in_t, f_t):
    code = "#include <math_constants.h>\n" + _subpix_src.format(
        in_t=in_t, f_t=f_t
    )
    return cp.RawKernel(code, "cucim_corner_subpix")


@functools.lru_cache(maxsize=32)
def _critical_values(window_size, alpha):
    """F-test critical values of scikit-image's corner classification."""
    from scipy import stats

    redundancy = window_size**2 - 2
    t_crit_dot = float(stats.f.isf(1 - alpha, redundancy, redundancy))
    t_crit_edge = float(stats.f.isf(alpha, redundancy, redundancy))
    return t_crit_dot, t_crit_edge


def _corners_as_int(corners):
    """(K, 2) int64 CuPy array; non-integer float coordinates raise a
    ValueError, as in scikit-image (``safe_as_int`` with atol=1e-3)."""
    if isinstance(corners, cp.ndarray):
        c = corners
    else:
        c = cp.asarray(np.asarray(corners))
    if c.ndim != 2 or c.shape[1] != 2:
        if c.size == 0:
            return cp.empty((0, 2), dtype=cp.int64)
        raise ValueError("corners must be an array of shape (K, 2)")
    if c.dtype.kind == "f":
        frac = c % 1
        if c.size and bool(cp.any(cp.minimum(frac, 1 - frac) > 1e-3)):
            raise ValueError(
                "Integer argument required but received non-integer "
                "corner coordinates, check inputs."
            )
        c = cp.rint(c)
    return cp.ascontiguousarray(c, dtype=cp.int64)


def corner_subpix_gpu(image, corners, window_size, alpha, float_dtype):
    window_size = operator.index(window_size)
    if window_size <= 0:
        raise ValueError("window_size must be a positive integer")
    corners = _corners_as_int(corners)
    K = corners.shape[0]
    out = cp.empty((K, 2), dtype=float_dtype)
    if K == 0:
        return out
    in_t = _c_types.get(image.dtype.type)
    if in_t is None:
        image = image.astype(float_dtype)
        in_t = _c_types[image.dtype.type]
    image = cp.ascontiguousarray(image)
    f_t = _c_types[np.dtype(float_dtype).type]
    t_crit_dot, t_crit_edge = _critical_values(window_size, float(alpha))
    wext = (window_size - 1) // 2
    H, W = image.shape
    kernel = _get_subpix_kernel(in_t, f_t)
    threads = 32 * WARPS_PER_BLOCK
    blocks = (K + WARPS_PER_BLOCK - 1) // WARPS_PER_BLOCK
    kernel(
        (blocks,),
        (threads,),
        (
            image,
            np.int32(H),
            np.int32(W),
            corners,
            np.int32(K),
            np.int32(wext),
            np.float64(t_crit_dot),
            np.float64(t_crit_edge),
            out,
        ),
    )
    return out
