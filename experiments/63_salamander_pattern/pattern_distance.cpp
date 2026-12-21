// Compare two 40 x 12 ribbons in either orientation using banded dynamic time warping.
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace {
constexpr int length = 40, width = 12, band = 5;

std::array<float, 2> distance(const float* a, const float* b, bool flip) {
    std::array<float, length+1> last, next;
    const float infinity = std::numeric_limits<float>::infinity();
    last.fill(infinity);
    last[0] = 0;
    float rigid = 0;
    for (int i=0; i<length; ++i) {
        next.fill(infinity);
        for (int j=std::max(0, i-band); j<=std::min(length-1, i+band); ++j) {
            float cost = 0;
            for (int u=0; u<width; ++u) {
                const int idx = flip ? (length-1-j)*width+width-1-u : j*width+u;
                const float delta = a[i*width+u] - b[idx];
                cost += std::min(delta*delta, 9.0f);
            }
            cost /= width;
            if (i==j) rigid += cost;
            next[j+1] = cost + std::min({last[j], last[j+1]+.18f, next[j]+.18f});
        }
        std::swap(last, next);
    }
    return {last[length]/length, rigid/length};
}
}

extern "C" void evaluate(const float* patterns, const int* left, const int* right,
                         int pairs, float* results) {
    #pragma omp parallel for schedule(static)
    for (int p=0; p<pairs; ++p) {
        const float* a = patterns + left[p]*length*width;
        const float* b = patterns + right[p]*length*width;
        auto forward = distance(a, b, false);
        auto reverse = distance(a, b, true);
        for (int k=0; k<2; ++k)
            results[2*p+k] = std::min(forward[k], reverse[k]);
    }
}
