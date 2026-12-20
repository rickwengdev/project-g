// Standalone ASan/UBSan sweep, including partial last rows and both layouts.
#include "packed.cpp"
#include <cassert>
#include <numeric>
int main() {
    for (int g : {3, 4, 5, 127, 512}) {
        for (int p : {1, 2, 4, 5, 8}) {
            constexpr int B = 2, H = 3, A = 2;
            int n = g * 2 * p;
            std::vector<int32_t> order(n), adj(g * A, g);
            std::iota(order.begin(), order.end(), 0);
            std::reverse(order.begin(), order.end());
            for (int j = 0; j < g; j++) {
                if (j > 0)
                    adj[2 * j] = j - 1;
                if (j + 1 < g)
                    adj[2 * j + 1] = j + 1;
            }
            for (int d : {4, 8, 16}) {
                std::vector<float> k(n * H * B, .2f), v(n * H * B * (d + 1), .6f), beta{-.3f, .35f, .9f},
                    y(n * H * B * d);
                for (int variant : {0, 1}) {
                    std::fill(y.begin(), y.end(), NAN);
                    assert(packed(k.data(), v.data(), order.data(), adj.data(), B, g, p, H, d, A,
                                  variant ? beta.data() : nullptr, y.data()) == 0);
                    for (float val : y)
                        assert(std::isfinite(val));
                }
            }
        }
    }
}
