// kernel_cache_growth: host memory that grows each time consecutive kernel launches change device inside one SYCL
// context (oneAPI 2026.1, Level Zero, two or more GPUs).  One kernel, one in-order queue a GPU; N launches that take
// the queues in turn, all waited for at the end; the process's VmRSS before and after (after a warm-up of the same
// launches), printed as bytes a launch.
//   kernel_cache_growth shared  [N]   every queue in the platform's default context (one context, several devices)
//   kernel_cache_growth same    [N]   as shared, every launch on the first GPU (no change of device)
//   kernel_cache_growth percard [N]   each GPU's queue in a SYCL context of its own, made on the one Level Zero
//                                     context (make_context, ownership keep) - what maya's compat layer does
// Build: icpx -fsycl -O2 kernel_cache_growth.cpp -o kernel_cache_growth
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include <sycl/ext/oneapi/experimental/enqueue_functions.hpp>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static long rss_kib() {
    std::ifstream f("/proc/self/status");
    std::string k;
    long v = 0;
    while (f >> k)
        if (k == "VmRSS:") { f >> v; return v; }
    return -1;
}

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "shared";
    const long n = argc > 2 ? std::atol(argv[2]) : 200000;
    std::vector<sycl::device> gpus;
    for (const auto& p : sycl::platform::get_platforms())
        if (p.get_backend() == sycl::backend::ext_oneapi_level_zero)
            for (const auto& d : p.get_devices(sycl::info::device_type::gpu)) gpus.push_back(d);
    if (gpus.size() < 2) { std::printf("needs two Level Zero GPUs, found %zu\n", gpus.size()); return 1; }
    sycl::context shared = gpus[0].get_platform().ext_oneapi_get_default_context();
    std::vector<sycl::queue> qs;
    for (const auto& d : gpus) {
        sycl::context c = shared;
        if (mode == "percard")
            c = sycl::make_context<sycl::backend::ext_oneapi_level_zero>(
                {sycl::get_native<sycl::backend::ext_oneapi_level_zero>(shared), {d},
                 sycl::ext::oneapi::level_zero::ownership::keep});
        qs.emplace_back(c, d, sycl::property::queue::in_order{});
    }
    std::vector<int*> buf;
    for (const auto& d : gpus) buf.push_back(sycl::malloc_device<int>(64, d, shared));
    const size_t nq = mode == "same" ? 1 : qs.size();
    auto run = [&](long count) {
        for (long i = 0; i < count; ++i) {
            const size_t k = i % nq;
            int* b = buf[k];
            sycl::ext::oneapi::experimental::nd_launch(qs[k], sycl::nd_range<1>(64, 64),
                                                       [=](sycl::nd_item<1> it) { b[it.get_global_id(0)] += 1; });
            if ((i & 1023) == 1023) for (auto& q : qs) q.wait();
        }
        for (auto& q : qs) q.wait();
    };
    run(20000);   // (warm-up: the kernel built and cached for every device, the runtime's pools filled)
    const long r0 = rss_kib();
    run(n);
    const long r1 = rss_kib();
    std::printf("%s: %zu GPUs, %zu queues taken in turn, %ld launches: VmRSS %ld -> %ld KiB, %.1f bytes a launch\n",
                mode.c_str(), gpus.size(), nq, n, r0, r1, (r1 - r0) * 1024.0 / n);
    for (auto* b : buf) sycl::free(b, shared);
    return 0;
}
