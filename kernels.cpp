// Float32 kernels for the two pinned Project G networks, contiguous HWC, batch one.
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <arm_neon.h>
#include <cstring>
#include <vector>

namespace {
using Vec = float32x4_t;
inline Vec activate(Vec x, const float *slope) {
    Vec zero = vdupq_n_f32(0);
    if (!slope)
        return vmaxq_f32(x, zero);
    return vfmaq_f32(vmaxq_f32(x, zero), vminq_f32(x, zero), vld1q_f32(slope));
}

// Grouped depthwise kernels. MobileFaceNet has one two-channel-per-group layer.
template <bool paired>
void depth(const float *x, float *y, int h, int w, int c, int stride, const float *wt, const float *bias,
           const float *slope) {
    alignas(64) static const float pad[512] = {};
    const int out_h = (h + stride - 1) / stride, out_w = (w + stride - 1) / stride;
    for (int i = 0; i < out_h; ++i) {
        for (int j = 0; j < out_w; ++j) {
            const float *rows[9];
            for (int k = 0; k < 9; k++) {
                int r = stride * i + k / 3 - 1, s = stride * j + k % 3 - 1;
                rows[k] =
                    unsigned(r) < unsigned(h) && unsigned(s) < unsigned(w) ? x + (r * w + s) * c : pad;
            }
            for (int l = 0; l < c; l += 8) {
                Vec a = vld1q_f32(bias + l), b = vld1q_f32(bias + l + 4);
#pragma clang loop unroll(full)
                for (int k = 0; k < 9; k++) {
                    const float *filter = wt + k * c + l;
                    Vec va = vld1q_f32(rows[k] + l), vb = vld1q_f32(rows[k] + l + 4);
                    a = vfmaq_f32(a, va, vld1q_f32(filter));
                    b = vfmaq_f32(b, vb, vld1q_f32(filter + 4));
                    if constexpr (paired) {
                        a = vfmaq_f32(a, vrev64q_f32(va), vld1q_f32(filter + 9 * c));
                        b = vfmaq_f32(b, vrev64q_f32(vb), vld1q_f32(filter + 9 * c + 4));
                    }
                }
                vst1q_f32(y + l, activate(a, slope ? slope + l : nullptr));
                vst1q_f32(y + l + 4, activate(b, slope ? slope + l + 4 : nullptr));
            }
            y += c;
        }
    }
}

template <int C, int stride>
void depth_relu(const float *x, float *y, int h, int w, const float *wt, const float *bias) {
    // Fixed-channel, padding-free inner loop. Handle border pixels separately.
    const Vec zero = vdupq_n_f32(0);
    for (int i = 0; i < h; i += stride) {
        for (int j = 0; j < w; j += stride) {
            if (i == 0 || j == 0 || i == h - 1 || j == w - 1) {
                for (int a = 0; a < C; a += 4) {
                    Vec v = vld1q_f32(bias + a);
                    for (int k = 0; k < 9; k++) {
                        int r = i + k / 3 - 1, s = j + k % 3 - 1;
                        if (unsigned(r) < unsigned(h) && unsigned(s) < unsigned(w))
                            v = vfmaq_f32(v, vld1q_f32(x + (r * w + s) * C + a),
                                          vld1q_f32(wt + k * C + a));
                    }
                    vst1q_f32(y + a, vmaxq_f32(v, zero));
                }
            } else {
                const float *src = x + ((i - 1) * w + (j - 1)) * C;
                for (int a = 0; a < C; a += 8) {
                    Vec v = vld1q_f32(bias + a), u = vld1q_f32(bias + a + 4);
#pragma clang loop unroll(full)
                    for (int k = 0; k < 9; k++) {
                        const float *ptr = src + ((k / 3) * w + k % 3) * C + a;
                        v = vfmaq_f32(v, vld1q_f32(ptr), vld1q_f32(wt + k * C + a));
                        u = vfmaq_f32(u, vld1q_f32(ptr + 4), vld1q_f32(wt + k * C + a + 4));
                    }
                    vst1q_f32(y + a, vmaxq_f32(v, zero));
                    vst1q_f32(y + a + 4, vmaxq_f32(u, zero));
                }
            }
            y += C;
        }
    }
}

// For stride 1, reuse each loaded weight vector for four adjacent output pixels.
void sliding(const float *x, float *y, int h, int w, int c, const float *wt, const float *bias) {
    const Vec zero = vdupq_n_f32(0);
    for (int i = 0; i < h; i++) {
        int j = 0;
        while (j < w) {
            if (i && i + 1 < h && j && j + 4 < w) {
                const float *src = x + ((i - 1) * w + j - 1) * c;
                for (int k = 0; k < c; k += 8) {
                    Vec a0 = vld1q_f32(bias + k), b0 = vld1q_f32(bias + k + 4);
                    Vec a1 = a0, b1 = b0, a2 = a0, b2 = b0, a3 = a0, b3 = b0;
#pragma clang loop unroll(full)
                    for (int u = 0; u < 9; u++) {
                        const float *p = src + ((u / 3) * w + u % 3) * c + k;
                        Vec f = vld1q_f32(wt + u * c + k), g = vld1q_f32(wt + u * c + k + 4);
                        a0 = vfmaq_f32(a0, f, vld1q_f32(p));
                        b0 = vfmaq_f32(b0, g, vld1q_f32(p + 4));
                        a1 = vfmaq_f32(a1, f, vld1q_f32(p + c));
                        b1 = vfmaq_f32(b1, g, vld1q_f32(p + c + 4));
                        a2 = vfmaq_f32(a2, f, vld1q_f32(p + 2 * c));
                        b2 = vfmaq_f32(b2, g, vld1q_f32(p + 2 * c + 4));
                        a3 = vfmaq_f32(a3, f, vld1q_f32(p + 3 * c));
                        b3 = vfmaq_f32(b3, g, vld1q_f32(p + 3 * c + 4));
                    }
                    vst1q_f32(y + k, vmaxq_f32(zero, a0));
                    vst1q_f32(y + k + 4, vmaxq_f32(zero, b0));
                    vst1q_f32(y + k + c, vmaxq_f32(zero, a1));
                    vst1q_f32(y + k + c + 4, vmaxq_f32(zero, b1));
                    vst1q_f32(y + k + 2 * c, vmaxq_f32(zero, a2));
                    vst1q_f32(y + k + 2 * c + 4, vmaxq_f32(zero, b2));
                    vst1q_f32(y + k + 3 * c, vmaxq_f32(zero, a3));
                    vst1q_f32(y + k + 3 * c + 4, vmaxq_f32(zero, b3));
                }
                y += 4 * c;
                j += 4;
            } else {
                for (int k = 0; k < c; k += 4) {
                    Vec v = vld1q_f32(bias + k);
                    for (int u = 0; u < 9; u++) {
                        int r = i + u / 3 - 1, s = j + u % 3 - 1;
                        if (unsigned(r) < unsigned(h) && unsigned(s) < unsigned(w))
                            v = vfmaq_f32(v, vld1q_f32(x + (r * w + s) * c + k),
                                          vld1q_f32(wt + u * c + k));
                    }
                    vst1q_f32(y + k, vmaxq_f32(v, zero));
                }
                y += c;
                j++;
            }
        }
    }
}

// Pack at most one tile of the sliding 3x3 window. Avoid materializing full im2col.
void patches(float *dst, const float *x, int h, int w, int c, int stride, int first, int count) {
    const int ow = (w + stride - 1) / stride;
    for (int p = first; p < first + count; p++) {
        int r = p / ow * stride - 1, s = p % ow * stride - 1;
        if (r >= 0 && s >= 0 && r + 2 < h && s + 2 < w) {
            const float *src = x + (r * w + s) * c;
            for (int k = 0; k < 3; k++) {
                if (c == 3) {
                    vst1q_f32(dst, vld1q_f32(src));
                    vst1q_f32(dst + 4, vld1q_f32(src + 4));
                    dst[8] = src[8];
                } else
                    std::memcpy(dst, src, 3 * c * sizeof(float));
                dst += 3 * c;
                if (k != 2)
                    src += w * c;
            }
        } else {
            for (int k = 0; k < 9; k++) {
                int a = r + k / 3, b = s + k % 3;
                if (unsigned(a) < unsigned(h) && unsigned(b) < unsigned(w))
                    std::memcpy(dst, x + (a * w + b) * c, c * sizeof(float));
                else
                    std::memset(dst, 0, c * sizeof(float));
                dst += c;
            }
        }
    }
}

void post(float *y, const float *bias, int count, int channels, int activation, const float *slope) {
    for (int i = 0; i < count; i++, y += channels) {
        int j = 0;
        for (; j + 4 <= channels; j += 4) {
            Vec v = vaddq_f32(vld1q_f32(y + j), vld1q_f32(bias + j));
            if (activation)
                v = activate(v, slope ? slope + j : nullptr);
            vst1q_f32(y + j, v);
        }
        for (; j < channels; j++)
            y[j] += bias[j];
    }
}
} // namespace

extern "C" void g_conv(const float *x, float *y, const float *wt, const float *bias, const float *slope,
                       int h, int w, int c, int out, int kernel, int stride, int groups,
                       int activation) {
    if (groups != 1) {
        if (!slope && stride == 1)
            sliding(x, y, h, w, c, wt, bias);
        else if (!slope && c == 16 && stride == 2)
            depth_relu<16, 2>(x, y, h, w, wt, bias);
        else if (!slope && c == 40 && stride == 2)
            depth_relu<40, 2>(x, y, h, w, wt, bias);
        else if (groups == c)
            depth<false>(x, y, h, w, c, stride, wt, bias, slope);
        else
            depth<true>(x, y, h, w, c, stride, wt, bias, slope);
        return;
    }
    int n = ((h + stride - 1) / stride) * ((w + stride - 1) / stride), k = c * kernel * kernel;
    static thread_local std::vector<float> scratch;
    const int tile = kernel == 1 ? std::min(n, 8192) : (k > 144 ? 384 : 2048);
    if (kernel != 1 && scratch.size() < size_t(tile * k))
        scratch.resize(tile * k);
    for (int p = 0; p < n; p += tile) {
        int rows = std::min(n - p, tile);
        const float *src = x;
        if (kernel != 1) {
            patches(scratch.data(), x, h, w, c, stride, p, rows);
            src = scratch.data();
        } else
            src = x + p * c;
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, rows, out, k, 1, src, k, wt, out, 0, y,
                    out);
        post(y, bias, rows, out, activation, slope);
        y += rows * out;
    }
}

extern "C" void g_upsample_add(const float *low, const float *lateral, float *y, int h, int w, int c) {
    for (int r = 0; r < h; r++)
        for (int j = 0; j < w; j++) {
            const float *a = low + ((r / 2) * (w / 2) + j / 2) * c;
            for (int k = 0; k < c; k += 4)
                vst1q_f32(y + k, vaddq_f32(vld1q_f32(a + k), vld1q_f32(lateral + k)));
            lateral += c;
            y += c;
        }
}
// Fuse deinterleaving, RGB channel order, float conversion, offset & scaling.
// The channel swap is folded into the first convolution's weights at load time.
extern "C" void g_input(const uint8_t *x, float *y, int n, float scale) {
    const Vec offset = vdupq_n_f32(-127.5f);
    for (int i = 0; i < n; i += 16) {
        uint8x16_t u = vld1q_u8(x + i);
        uint16x8_t a = vmovl_u8(vget_low_u8(u)), b = vmovl_high_u8(u);
        auto write = [&](int j, uint32x4_t vals) {
            vst1q_f32(y + i + j, vmulq_n_f32(vaddq_f32(vcvtq_f32_u32(vals), offset), scale));
        };
        write(0, vmovl_u16(vget_low_u16(a)));
        write(4, vmovl_high_u16(a));
        write(8, vmovl_u16(vget_low_u16(b)));
        write(12, vmovl_high_u16(b));
    }
}

// Greedy NMS. A previously kept box can suppress the current one only if they
// share at least one grid cell. Clamp the index, never the actual box geometry.
extern "C" int g_nms(const float *rows, int count, float edge, int *kept) {
    constexpr int side = 32;
    struct Box {
        double x, y, r, b, area;
    };
    std::vector<int> order(count), checked(count, -1);
    std::vector<Box> bounds(count);
    for (int i = 0; i < count; i++) {
        const float *p = rows + 15 * i;
        double x = p[0], y = p[1], w = p[2], h = p[3];
        bounds[i] = {x, y, x + w, y + h, w * h};
        order[i] = i;
    }
    std::stable_sort(order.begin(), order.end(),
                     [&](int i, int j) { return rows[15 * i + 14] > rows[15 * j + 14]; });
    auto cell = [&](double v) { return int(std::clamp(v * side / edge, 0., double(side - 1))); };
    std::vector<int> grid[side * side];
    int used = 0;
    for (int i : order) {
        auto a = bounds[i];
        int x0 = cell(a.x), y0 = cell(a.y), x1 = cell(a.r), y1 = cell(a.b);
        bool blocked = false;
        for (int y = y0; y <= y1 && !blocked; y++)
            for (int x = x0; x <= x1 && !blocked; x++) {
                for (int j : grid[y * side + x]) {
                    if (checked[j] == i)
                        continue;
                    checked[j] = i;
                    auto b = bounds[j];
                    double w = std::min(a.r, b.r) - std::max(a.x, b.x);
                    double h = std::min(a.b, b.b) - std::max(a.y, b.y);
                    if (w <= 0 || h <= 0)
                        continue;
                    double overlap = w * h;
                    if (float(overlap / (a.area + b.area - overlap)) > .4f) {
                        blocked = true;
                        break;
                    }
                }
            }
        if (blocked)
            continue;
        kept[used++] = i;
        for (int y = y0; y <= y1; y++)
            for (int x = x0; x <= x1; x++)
                grid[y * side + x].push_back(i);
    }
    return used;
}

// Only the top 512 high-confidence neighbors are used. No N x N temporary.
extern "C" void g_neighbors(const float *xy, const float *scale, const float *area, const float *score,
                            int count, float *output) {
    for (int i = 0; i < count; i++) {
        float sum = 0, peak = 0;
        for (int j = 0; j < std::min(count, 512) && score[j] > .30f; j++) {
            float dx = xy[2 * i] - xy[2 * j], dy = xy[2 * i + 1] - xy[2 * j + 1];
            float d = (dx * dx + dy * dy) / area[i];
            if (std::abs(scale[i] - scale[j]) < .55f && d > .2f && d < 100.f) {
                sum += score[j];
                peak = std::max(peak, score[j]);
            }
        }
        output[2 * i] = sum;
        output[2 * i + 1] = peak;
    }
}

// Consecutive stride-2 windows overlap in one column. Pack five BGR pixels
// per source row and compute both 16-channel outputs together as a 48x32 GEMM.
extern "C" void g_stem(const float *x, float *y, const float *wt, const float *bias, int h, int w) {
    constexpr int tile = 1024;
    alignas(64) static thread_local float buffer[tile * 48];
    const int n = h * w / 8;
    for (int first = 0; first < n; first += tile) {
        int count = std::min(tile, n - first);
        for (int i = 0; i < count; i++) {
            const int row = (first + i) / (w / 4) * 2 - 1, col = (first + i) % (w / 4) * 4 - 1;
            for (int k = 0; k < 3; k++) {
                float *dst = buffer + i * 48 + k * 16;
                const int r = row + k;
                if (r < 0) {
                    std::memset(dst, 0, 16 * sizeof(float));
                } else if (col < 0) {
                    std::memset(dst, 0, 3 * sizeof(float));
                    std::memcpy(dst + 3, x + r * w * 3, 12 * sizeof(float));
                    dst[15] = 0;
                } else {
                    const float *src = x + (r * w + col) * 3;
                    std::memcpy(dst, src, 15 * sizeof(float));
                    dst[15] = 0;
                }
            }
        }
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, count, 32, 48, 1, buffer, 48, wt, 32, 0,
                    y, 32);
        post(y, bias, count * 2, 16, 1, nullptr);
        y += count * 32;
    }
}
