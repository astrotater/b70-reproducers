// A sub-group sum written as a chain of xor shuffles is added in a different order than written.
//
// Each lane of a 32-lane sub-group holds a float. The kernel sums 16 lanes with four steps,
//     v += permute_group_by_xor(sg, v, 8);  then 4, 2, 1
// and lane 0 stores the result. The host does the same four steps on the same values in the
// written order (8, 4, 2, 1) and in the reverse order (1, 2, 4, 8), and the program counts
// which of the two the device's bits equal. A second kernel moves the value as integer bits
// (same shuffles, same adds) and is counted the same way.
//
// Build: icpx -fsycl -O2 -fp-model=precise subgroup_sum_order.cpp -o subgroup_sum_order
#include <sycl/sycl.hpp>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

constexpr int kLanes = 32, kRows = 4096;
constexpr unsigned kWritten[4] = {8, 4, 2, 1}, kReverse[4] = {1, 2, 4, 8};

static float host_sum(const float* in, const unsigned* order) {
    float v[kLanes], n[kLanes];
    std::memcpy(v, in, sizeof v);
    for (int s = 0; s < 4; ++s) {
        for (int l = 0; l < kLanes; ++l) n[l] = v[l] + v[l ^ order[s]];
        std::memcpy(v, n, sizeof v);
    }
    return v[0];
}

template <bool AsBits>
static void run(sycl::queue& q, const std::vector<float>& in, std::vector<float>& out) {
    float* din = sycl::malloc_device<float>(in.size(), q);
    float* dout = sycl::malloc_device<float>(kRows, q);
    q.memcpy(din, in.data(), in.size() * sizeof(float)).wait();
    q.parallel_for(sycl::nd_range<1>(kRows * kLanes, kLanes),
                   [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const auto sg = it.get_sub_group();
        float v = din[it.get_global_linear_id()];
        const auto from = [&](float x, unsigned m) {
            if constexpr (AsBits) return sycl::bit_cast<float>(sycl::permute_group_by_xor(sg, sycl::bit_cast<uint32_t>(x), m));
            else return sycl::permute_group_by_xor(sg, x, m);
        };
        v += from(v, 8);
        v += from(v, 4);
        v += from(v, 2);
        v += from(v, 1);
        if (it.get_local_linear_id() == 0) dout[it.get_group_linear_id()] = v;
    }).wait();
    q.memcpy(out.data(), dout, kRows * sizeof(float)).wait();
    sycl::free(din, q);
    sycl::free(dout, q);
}

int main() {
    sycl::queue q{sycl::gpu_selector_v};
    std::printf("device: %s\ndriver: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str(),
                q.get_device().get_info<sycl::info::device::driver_version>().c_str());
    std::mt19937 rng(1);
    std::uniform_real_distribution<float> mant(-1.0f, 1.0f);
    std::uniform_int_distribution<int> ex(-12, 12);
    std::vector<float> in((size_t) kRows * kLanes), out(kRows);
    for (float& x : in) x = std::ldexp(mant(rng), ex(rng));

    const char* names[2] = {"float shuffle", "integer-bits shuffle"};
    for (int k = 0; k < 2; ++k) {
        if (k == 0) run<false>(q, in, out); else run<true>(q, in, out);
        int written = 0, reverse = 0, neither = 0, differ = 0;
        for (int r = 0; r < kRows; ++r) {
            const float w = host_sum(&in[(size_t) r * kLanes], kWritten), v = host_sum(&in[(size_t) r * kLanes], kReverse);
            if (sycl::bit_cast<uint32_t>(w) == sycl::bit_cast<uint32_t>(v)) continue;   // the order does not show in this row
            ++differ;
            const uint32_t d = sycl::bit_cast<uint32_t>(out[r]);
            if (d == sycl::bit_cast<uint32_t>(w)) ++written;
            else if (d == sycl::bit_cast<uint32_t>(v)) ++reverse;
            else ++neither;
        }
        std::printf("%-22s rows where the order shows: %d; device equals written order (8,4,2,1): %d, "
                    "reverse order (1,2,4,8): %d, neither: %d\n", names[k], differ, written, reverse, neither);
    }
    return 0;
}
