#include "kernel.cpp"
#include <cassert>
#include <numeric>
int main() {
    for (int p : {1, 4, 8, 17})
        for (int g : {3, 4, 128, 512}) {
            int b = 2, h = 3, d = 8, n = g * 2 * p;
            std::vector<float> v(b * h * n * d, .25), k(b * h * n, .33), y(v.size()),
                w(b * g * 2 * h * 2);
            std::vector<int32_t> order(n), adj(g * 2, g);
            std::vector<uint8_t> valid(n * b, 1);
            std::iota(order.begin(), order.end(), 0);
            for (int i = 0; i < g; ++i) {
                if (i)
                    adj[i * 2] = i - 1;
                if (i + 1 < g)
                    adj[i * 2 + 1] = i + 1;
            }
            for (int m = 0; m < 3; m++) {
                assert(!cvrm(k.data(), v.data(), valid.data(), order.data(), adj.data(), b, g, p, h, d,
                             2, m, .1, .075, .02, y.data(), w.data()));
                for (auto r : w)
                    assert(std::isfinite(r) && r >= 0 && r <= 1);
                for (auto r : y)
                    assert(std::isfinite(r));
            }
        }
}
