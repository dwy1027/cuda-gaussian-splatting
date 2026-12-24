// Tile-based 3D Gaussian rasterizer (forward + analytic backward).
// Projection stays in PyTorch; this file composites screen-space Gaussians.

#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cub/cub.cuh>

#include <algorithm>
#include <cstdint>
#include <tuple>
#include <vector>

namespace {

constexpr int kTileSize = 16;
constexpr float kAlphaMin = 1.0f / 255.0f;
constexpr float kAlphaMax = 0.99f;
constexpr float kTStop = 1e-4f;

inline int div_up(int a, int b) { return (a + b - 1) / b; }

__device__ inline float clampf(float v, float lo, float hi) {
    return fminf(hi, fmaxf(lo, v));
}

__global__ void invert_cov2d_kernel(
    int n,
    const float* __restrict__ cov2d,
    float* __restrict__ conic) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float xx = cov2d[3 * i + 0];
    float xy = cov2d[3 * i + 1];
    float yy = cov2d[3 * i + 2];
    float det = xx * yy - xy * xy;
    float det_safe = fmaxf(det, 1e-12f);
    conic[3 * i + 0] = yy / det_safe;
    conic[3 * i + 1] = -xy / det_safe;
    conic[3 * i + 2] = xx / det_safe;
}

__global__ void count_tiles_kernel(
    int n,
    int tiles_x,
    int tiles_y,
    int width,
    int height,
    const float* __restrict__ means2d,
    const float* __restrict__ radii,
    const bool* __restrict__ visible,
    int* __restrict__ tiles_touched) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    tiles_touched[i] = 0;
    if (!visible[i] || radii[i] <= 0.f) return;
    float mx = means2d[2 * i + 0];
    float my = means2d[2 * i + 1];
    float r = radii[i];
    int tx0 = max(0, min(tiles_x - 1, (int)floorf((mx - r) / kTileSize)));
    int ty0 = max(0, min(tiles_y - 1, (int)floorf((my - r) / kTileSize)));
    int tx1 = max(0, min(tiles_x - 1, (int)floorf((mx + r) / kTileSize)));
    int ty1 = max(0, min(tiles_y - 1, (int)floorf((my + r) / kTileSize)));
    if (tx1 < tx0 || ty1 < ty0) return;
    tiles_touched[i] = (tx1 - tx0 + 1) * (ty1 - ty0 + 1);
}

__global__ void emit_keys_kernel(
    int n,
    int tiles_x,
    int tiles_y,
    const float* __restrict__ means2d,
    const float* __restrict__ depths,
    const float* __restrict__ radii,
    const bool* __restrict__ visible,
    const int* __restrict__ offsets,
    uint64_t* __restrict__ keys,
    int* __restrict__ values) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (!visible[i] || radii[i] <= 0.f) return;
    float mx = means2d[2 * i + 0];
    float my = means2d[2 * i + 1];
    float r = radii[i];
    int tx0 = max(0, min(tiles_x - 1, (int)floorf((mx - r) / kTileSize)));
    int ty0 = max(0, min(tiles_y - 1, (int)floorf((my - r) / kTileSize)));
    int tx1 = max(0, min(tiles_x - 1, (int)floorf((mx + r) / kTileSize)));
    int ty1 = max(0, min(tiles_y - 1, (int)floorf((my + r) / kTileSize)));
    int off = (i == 0) ? 0 : offsets[i - 1];
    uint32_t depth_bits = __float_as_uint(fmaxf(depths[i], 0.f));
    for (int ty = ty0; ty <= ty1; ++ty) {
        for (int tx = tx0; tx <= tx1; ++tx) {
            uint64_t tile = (uint64_t)(ty * tiles_x + tx);
            keys[off] = (tile << 32) | (uint64_t)depth_bits;
            values[off] = i;
            ++off;
        }
    }
}

__global__ void identify_ranges_kernel(
    int n_instances,
    const uint64_t* __restrict__ keys,
    int2* __restrict__ ranges,
    int n_tiles) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_instances) return;
    int tile = (int)(keys[i] >> 32);
    if (tile < 0 || tile >= n_tiles) return;
    if (i == 0) {
        ranges[tile].x = 0;
    } else {
        int prev = (int)(keys[i - 1] >> 32);
        if (tile != prev) {
            ranges[prev].y = i;
            ranges[tile].x = i;
        }
    }
    if (i == n_instances - 1) {
        ranges[tile].y = n_instances;
    }
}

__global__ void render_forward_kernel(
    int width,
    int height,
    int tiles_x,
    const int2* __restrict__ ranges,
    const int* __restrict__ point_list,
    const float* __restrict__ means2d,
    const float* __restrict__ conic,
    const float* __restrict__ opacity,
    const float* __restrict__ rgb,
    const float* __restrict__ bg,
    float* __restrict__ out_image,
    float* __restrict__ final_T,
    int* __restrict__ n_contrib) {
    int tx = blockIdx.x;
    int ty = blockIdx.y;
    int px = tx * kTileSize + threadIdx.x;
    int py = ty * kTileSize + threadIdx.y;
    int tile_id = ty * tiles_x + tx;
    bool inside = (px < width) && (py < height);

    int2 range = ranges[tile_id];
    float T = 1.f;
    float c0 = 0.f, c1 = 0.f, c2 = 0.f;
    int contrib = 0;
    bool done = !inside;

    __shared__ int s_ids[256];
    __shared__ float s_xy[256 * 2];
    __shared__ float s_conic[256 * 3];
    __shared__ float s_opacity[256];
    __shared__ float s_rgb[256 * 3];

    int total = range.y - range.x;
    for (int start = 0; start < total; start += 256) {
        int batch = min(256, total - start);
        for (int t = threadIdx.y * kTileSize + threadIdx.x; t < batch; t += kTileSize * kTileSize) {
            int gid = point_list[range.x + start + t];
            s_ids[t] = gid;
            s_xy[2 * t + 0] = means2d[2 * gid + 0];
            s_xy[2 * t + 1] = means2d[2 * gid + 1];
            s_conic[3 * t + 0] = conic[3 * gid + 0];
            s_conic[3 * t + 1] = conic[3 * gid + 1];
            s_conic[3 * t + 2] = conic[3 * gid + 2];
            s_opacity[t] = opacity[gid];
            s_rgb[3 * t + 0] = rgb[3 * gid + 0];
            s_rgb[3 * t + 1] = rgb[3 * gid + 1];
            s_rgb[3 * t + 2] = rgb[3 * gid + 2];
        }
        __syncthreads();

        if (!done) {
            for (int j = 0; j < batch; ++j) {
                contrib += 1;
                float dx = s_xy[2 * j + 0] - (px + 0.5f);
                float dy = s_xy[2 * j + 1] - (py + 0.5f);
                float a = s_conic[3 * j + 0];
                float b = s_conic[3 * j + 1];
                float c = s_conic[3 * j + 2];
                float power = -0.5f * (a * dx * dx + c * dy * dy) - b * dx * dy;
                if (power > 0.f) continue;
                float g = expf(power);
                float alpha = fminf(kAlphaMax, s_opacity[j] * g);
                if (alpha < kAlphaMin) continue;
                float w = alpha * T;
                c0 += w * fmaxf(s_rgb[3 * j + 0], 0.f);
                c1 += w * fmaxf(s_rgb[3 * j + 1], 0.f);
                c2 += w * fmaxf(s_rgb[3 * j + 2], 0.f);
                T *= (1.f - alpha);
                if (T < kTStop) {
                    done = true;
                    break;
                }
            }
        }
        __syncthreads();
        if (__syncthreads_and(done)) break;
    }

    if (inside) {
        int pix = py * width + px;
        out_image[3 * pix + 0] = c0 + T * bg[0];
        out_image[3 * pix + 1] = c1 + T * bg[1];
        out_image[3 * pix + 2] = c2 + T * bg[2];
        final_T[pix] = T;
        n_contrib[pix] = contrib;
    }
}

__global__ void render_backward_kernel(
    int width,
    int height,
    int tiles_x,
    int n_gauss,
    const int2* __restrict__ ranges,
    const int* __restrict__ point_list,
    const float* __restrict__ means2d,
    const float* __restrict__ conic,
    const float* __restrict__ opacity,
    const float* __restrict__ rgb,
    const float* __restrict__ bg,
    const float* __restrict__ final_T,
    const int* __restrict__ n_contrib,
    const float* __restrict__ dL_dimage,
    float* __restrict__ dL_dmean2d,
    float* __restrict__ dL_dconic,
    float* __restrict__ dL_dopacity,
    float* __restrict__ dL_drgb) {
    int tx = blockIdx.x;
    int ty = blockIdx.y;
    int px = tx * kTileSize + threadIdx.x;
    int py = ty * kTileSize + threadIdx.y;
    if (px >= width || py >= height) return;

    int tile_id = ty * tiles_x + tx;
    int2 range = ranges[tile_id];
    int pix = py * width + px;
    int last = n_contrib[pix];
    if (last <= 0) return;

    float dL0 = dL_dimage[3 * pix + 0];
    float dL1 = dL_dimage[3 * pix + 1];
    float dL2 = dL_dimage[3 * pix + 2];
    float T = final_T[pix];
    float accum0 = bg[0], accum1 = bg[1], accum2 = bg[2];

    // Replay the prefix of the tile list that the forward pass examined,
    // then walk it back to front.
    // last counts examined Gaussians, matching the CPU reference.
    int examined = 0;
    // We iterate reverse over the examined prefix.
    for (int k = last - 1; k >= 0; --k) {
        int gid = point_list[range.x + k];
        float dx = means2d[2 * gid + 0] - (px + 0.5f);
        float dy = means2d[2 * gid + 1] - (py + 0.5f);
        float a = conic[3 * gid + 0];
        float b = conic[3 * gid + 1];
        float c = conic[3 * gid + 2];
        float power = -0.5f * (a * dx * dx + c * dy * dy) - b * dx * dy;
        if (power > 0.f) continue;
        float g = expf(power);
        float opac = opacity[gid];
        float alpha_unclamped = opac * g;
        float alpha = fminf(kAlphaMax, alpha_unclamped);
        if (alpha < kAlphaMin) continue;

        T = T / fmaxf(1.f - alpha, 1e-6f);
        float col0 = fmaxf(rgb[3 * gid + 0], 0.f);
        float col1 = fmaxf(rgb[3 * gid + 1], 0.f);
        float col2 = fmaxf(rgb[3 * gid + 2], 0.f);
        float dL_dalpha = ((col0 - accum0) * dL0 + (col1 - accum1) * dL1 + (col2 - accum2) * dL2) * T;

        float w = alpha * T;
        if (rgb[3 * gid + 0] > 0.f) atomicAdd(&dL_drgb[3 * gid + 0], w * dL0);
        if (rgb[3 * gid + 1] > 0.f) atomicAdd(&dL_drgb[3 * gid + 1], w * dL1);
        if (rgb[3 * gid + 2] > 0.f) atomicAdd(&dL_drgb[3 * gid + 2], w * dL2);

        if (alpha_unclamped <= kAlphaMax) {
            atomicAdd(&dL_dopacity[gid], dL_dalpha * g);
            float dL_dpower = dL_dalpha * opac * g;
            atomicAdd(&dL_dconic[3 * gid + 0], dL_dpower * (-0.5f * dx * dx));
            atomicAdd(&dL_dconic[3 * gid + 1], dL_dpower * (-dx * dy));
            atomicAdd(&dL_dconic[3 * gid + 2], dL_dpower * (-0.5f * dy * dy));
            float dpower_ddx = -a * dx - b * dy;
            float dpower_ddy = -c * dy - b * dx;
            atomicAdd(&dL_dmean2d[2 * gid + 0], dL_dpower * dpower_ddx);
            atomicAdd(&dL_dmean2d[2 * gid + 1], dL_dpower * dpower_ddy);
        }
        accum0 = alpha * col0 + (1.f - alpha) * accum0;
        accum1 = alpha * col1 + (1.f - alpha) * accum1;
        accum2 = alpha * col2 + (1.f - alpha) * accum2;
    }
}

__global__ void cov2d_grad_kernel(
    int n,
    const float* __restrict__ cov2d,
    const float* __restrict__ conic,
    const float* __restrict__ dL_dconic,
    float* __restrict__ dL_dcov2d) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float xx = cov2d[3 * i + 0];
    float xy = cov2d[3 * i + 1];
    float yy = cov2d[3 * i + 2];
    float det = xx * yy - xy * xy;
    if (det <= 1e-12f) {
        dL_dcov2d[3 * i + 0] = 0.f;
        dL_dcov2d[3 * i + 1] = 0.f;
        dL_dcov2d[3 * i + 2] = 0.f;
        return;
    }
    float det2 = det * det;
    float dA = dL_dconic[3 * i + 0];
    float dB = dL_dconic[3 * i + 1];
    float dC = dL_dconic[3 * i + 2];

    float da_dxx = -(yy * yy) / det2;
    float da_dxy = (2.f * yy * xy) / det2;
    float da_dyy = -(xy * xy) / det2;
    float db_dxx = (xy * yy) / det2;
    float db_dxy = -1.f / det - (2.f * xy * xy) / det2;
    float db_dyy = (xy * xx) / det2;
    float dc_dxx = -(xy * xy) / det2;
    float dc_dxy = (2.f * xx * xy) / det2;
    float dc_dyy = -(xx * xx) / det2;

    dL_dcov2d[3 * i + 0] = dA * da_dxx + dB * db_dxx + dC * dc_dxx;
    dL_dcov2d[3 * i + 1] = dA * da_dxy + dB * db_dxy + dC * dc_dxy;
    dL_dcov2d[3 * i + 2] = dA * da_dyy + dB * db_dyy + dC * dc_dyy;
}

struct BinState {
    torch::Tensor conic;
    torch::Tensor point_list;
    torch::Tensor ranges;
    torch::Tensor final_T;
    torch::Tensor n_contrib;
    int tiles_x = 0;
    int tiles_y = 0;
    int n_instances = 0;
};

BinState build_bins_and_render(
    const torch::Tensor& means2d,
    const torch::Tensor& cov2d,
    const torch::Tensor& opacity,
    const torch::Tensor& rgb,
    const torch::Tensor& depths,
    const torch::Tensor& radii,
    const torch::Tensor& visible,
    int width,
    int height,
    const torch::Tensor& bg,
    torch::Tensor& out_image) {
    int n = means2d.size(0);
    int tiles_x = div_up(width, kTileSize);
    int tiles_y = div_up(height, kTileSize);
    int n_tiles = tiles_x * tiles_y;
    auto opts_f = means2d.options();
    auto opts_i = means2d.options().dtype(torch::kInt32);
    auto opts_b = means2d.options().dtype(torch::kBool);

    BinState st;
    st.tiles_x = tiles_x;
    st.tiles_y = tiles_y;
    st.conic = torch::empty({n, 3}, opts_f);
    st.final_T = torch::ones({height, width}, opts_f);
    st.n_contrib = torch::zeros({height, width}, opts_i);
    st.ranges = torch::zeros({n_tiles, 2}, opts_i);

    int threads = 256;
    int blocks = div_up(std::max(n, 1), threads);
    invert_cov2d_kernel<<<blocks, threads>>>(
        n, cov2d.data_ptr<float>(), st.conic.data_ptr<float>());

    auto tiles_touched = torch::zeros({n}, opts_i);
    count_tiles_kernel<<<blocks, threads>>>(
        n, tiles_x, tiles_y, width, height,
        means2d.data_ptr<float>(), radii.data_ptr<float>(),
        visible.data_ptr<bool>(), tiles_touched.data_ptr<int>());

    auto offsets = torch::zeros({n}, opts_i);
    size_t temp_bytes = 0;
    cub::DeviceScan::InclusiveSum(
        nullptr, temp_bytes,
        tiles_touched.data_ptr<int>(), offsets.data_ptr<int>(), n);
    auto temp = torch::empty({(long)temp_bytes}, means2d.options().dtype(torch::kUInt8));
    cub::DeviceScan::InclusiveSum(
        temp.data_ptr(), temp_bytes,
        tiles_touched.data_ptr<int>(), offsets.data_ptr<int>(), n);

    int n_instances = 0;
    if (n > 0) {
        n_instances = offsets[-1].item<int>();
    }
    st.n_instances = n_instances;

    out_image = torch::zeros({height, width, 3}, opts_f);
    if (n_instances == 0) {
        out_image.select(2, 0).fill_(bg[0].item<float>());
        out_image.select(2, 1).fill_(bg[1].item<float>());
        out_image.select(2, 2).fill_(bg[2].item<float>());
        st.point_list = torch::zeros({0}, opts_i);
        return st;
    }

    auto keys = torch::empty({n_instances}, means2d.options().dtype(torch::kInt64));
    auto vals = torch::empty({n_instances}, opts_i);
    emit_keys_kernel<<<blocks, threads>>>(
        n, tiles_x, tiles_y,
        means2d.data_ptr<float>(), depths.data_ptr<float>(),
        radii.data_ptr<float>(), visible.data_ptr<bool>(),
        offsets.data_ptr<int>(),
        reinterpret_cast<uint64_t*>(keys.data_ptr<int64_t>()),
        vals.data_ptr<int>());

    auto keys_sorted = torch::empty_like(keys);
    auto vals_sorted = torch::empty_like(vals);
    size_t sort_bytes = 0;
    cub::DeviceRadixSort::SortPairs(
        nullptr, sort_bytes,
        reinterpret_cast<uint64_t*>(keys.data_ptr<int64_t>()),
        reinterpret_cast<uint64_t*>(keys_sorted.data_ptr<int64_t>()),
        vals.data_ptr<int>(), vals_sorted.data_ptr<int>(),
        n_instances);
    auto sort_temp = torch::empty({(long)sort_bytes}, means2d.options().dtype(torch::kUInt8));
    cub::DeviceRadixSort::SortPairs(
        sort_temp.data_ptr(), sort_bytes,
        reinterpret_cast<uint64_t*>(keys.data_ptr<int64_t>()),
        reinterpret_cast<uint64_t*>(keys_sorted.data_ptr<int64_t>()),
        vals.data_ptr<int>(), vals_sorted.data_ptr<int>(),
        n_instances);

    int range_blocks = div_up(n_instances, threads);
    identify_ranges_kernel<<<range_blocks, threads>>>(
        n_instances,
        reinterpret_cast<uint64_t*>(keys_sorted.data_ptr<int64_t>()),
        reinterpret_cast<int2*>(st.ranges.data_ptr<int>()),
        n_tiles);

    dim3 grid(tiles_x, tiles_y, 1);
    dim3 block(kTileSize, kTileSize, 1);
    render_forward_kernel<<<grid, block>>>(
        width, height, tiles_x,
        reinterpret_cast<int2*>(st.ranges.data_ptr<int>()),
        vals_sorted.data_ptr<int>(),
        means2d.data_ptr<float>(),
        st.conic.data_ptr<float>(),
        opacity.data_ptr<float>(),
        rgb.data_ptr<float>(),
        bg.data_ptr<float>(),
        out_image.data_ptr<float>(),
        st.final_T.data_ptr<float>(),
        st.n_contrib.data_ptr<int>());

    st.point_list = vals_sorted;
    return st;
}

}  // namespace

std::vector<torch::Tensor> rasterize_forward_cuda(
    torch::Tensor means2d,
    torch::Tensor cov2d,
    torch::Tensor opacity,
    torch::Tensor rgb,
    torch::Tensor depths,
    torch::Tensor radii,
    torch::Tensor visible,
    int width,
    int height,
    torch::Tensor bg) {
    means2d = means2d.contiguous();
    cov2d = cov2d.contiguous();
    opacity = opacity.contiguous();
    rgb = rgb.contiguous();
    depths = depths.contiguous();
    radii = radii.contiguous();
    visible = visible.contiguous();
    bg = bg.contiguous();

    torch::Tensor image;
    BinState st = build_bins_and_render(
        means2d, cov2d, opacity, rgb, depths, radii, visible,
        width, height, bg, image);
    return {image, st.conic, st.point_list, st.ranges, st.final_T, st.n_contrib};
}

std::vector<torch::Tensor> rasterize_backward_cuda(
    torch::Tensor means2d,
    torch::Tensor cov2d,
    torch::Tensor conic,
    torch::Tensor opacity,
    torch::Tensor rgb,
    torch::Tensor point_list,
    torch::Tensor ranges,
    torch::Tensor final_T,
    torch::Tensor n_contrib,
    torch::Tensor dL_dimage,
    torch::Tensor bg,
    int width,
    int height) {
    int n = means2d.size(0);
    int tiles_x = div_up(width, kTileSize);
    int tiles_y = div_up(height, kTileSize);
    auto opts = means2d.options();
    auto dmean = torch::zeros({n, 2}, opts);
    auto dconic = torch::zeros({n, 3}, opts);
    auto dopacity = torch::zeros({n}, opts);
    auto drgb = torch::zeros({n, 3}, opts);
    auto dcov = torch::zeros({n, 3}, opts);

    dL_dimage = dL_dimage.contiguous();
    dim3 grid(tiles_x, tiles_y, 1);
    dim3 block(kTileSize, kTileSize, 1);
    render_backward_kernel<<<grid, block>>>(
        width, height, tiles_x, n,
        reinterpret_cast<int2*>(ranges.data_ptr<int>()),
        point_list.data_ptr<int>(),
        means2d.data_ptr<float>(),
        conic.data_ptr<float>(),
        opacity.data_ptr<float>(),
        rgb.data_ptr<float>(),
        bg.data_ptr<float>(),
        final_T.data_ptr<float>(),
        n_contrib.data_ptr<int>(),
        dL_dimage.data_ptr<float>(),
        dmean.data_ptr<float>(),
        dconic.data_ptr<float>(),
        dopacity.data_ptr<float>(),
        drgb.data_ptr<float>());

    int threads = 256;
    int blocks = div_up(std::max(n, 1), threads);
    cov2d_grad_kernel<<<blocks, threads>>>(
        n, cov2d.data_ptr<float>(), conic.data_ptr<float>(),
        dconic.data_ptr<float>(), dcov.data_ptr<float>());
    return {dmean, dcov, dopacity, drgb};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("rasterize_forward", &rasterize_forward_cuda, "CUDA rasterize forward");
    m.def("rasterize_backward", &rasterize_backward_cuda, "CUDA rasterize backward");
}
