#include "../kernels.cpp"
using F = std::vector<float>;
int main() {
    for (auto hw : {std::pair<int, int>{32, 32}, {1440, 32}, {32, 1440}, {704, 992}, {640, 640}}) {
        int h = hw.first, w = hw.second;
        std::vector<uint8_t> img(h * w * 3, 34);
        F colors(h * w * 3), out(h * w * 4), weights(48 * 32), bias(16);
        g_input(img.data(), colors.data(), img.size(), 1.f / 128);
        g_stem(colors.data(), out.data(), weights.data(), bias.data(), h, w);
    }
    for (int n : {1, 2, 3, 7, 8, 56, 160})
        for (int c : {16, 40, 64, 72, 128, 152, 288, 512}) {
            for (int s : {1, 2}) {
                int m = (n + s - 1) / s;
                F input(n * n * c), y(m * m * c), bias(c), slope(c), filter(9 * c);
                g_conv(input.data(), y.data(), filter.data(), bias.data(), nullptr, n, n, c, c, 3, s, c,
                       1);
                g_conv(input.data(), y.data(), filter.data(), bias.data(), slope.data(), n, n, c, c, 3,
                       s, c, 1);
            }
        }
    for (int c : {3, 16, 64}) {
        int n = 160;
        F x(n * n * c), out(n * n * 32), b(32), w(32 * 9 * c);
        g_conv(x.data(), out.data(), w.data(), b.data(), nullptr, n, n, c, 32, 3, 1, 1, 0);
    }
    F input(56 * 56 * 128), y(input.size()), b(128), slope(128), w(128 * 18);
    g_conv(input.data(), y.data(), w.data(), b.data(), slope.data(), 56, 56, 128, 128, 3, 1, 64, 1);
    return 0;
}
