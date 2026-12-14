# b70-reproducers

Small reproducers for bugs found while porting an inference engine (Project Maya's DeepSeek engine, CUDA) to SYCL on
four Intel Arc Pro B70. Each folder is one bug and stands alone.

| Folder | Bug | Needs |
|---|---|---|
| `igc-branch-to-select-segfault/` | IGC segfaults compiling one SPIR-V module for bmg, lnl and ptl | `ocloc`, no GPU |
| `igc-subgroup-sum-order/` | IGC adds a sub-group float sum in a different order than written | one Intel GPU |
| `sycl-kernel-cache-growth/` | libsycl host memory grows on every launch that changes device inside one context | two Intel GPUs |

Measured on Arc Pro B70 (8086:e223), Ubuntu 24.04, kernel 7.0 (`xe`), oneAPI 2026.1.1, IGC 2.42.6 (the segfault also
on 2.43.9), compute runtime 26.40.40196.

`experts_gate_up_swiglu_g.spv` is compiled from Project Maya (MIT, github.com/mw00/project-maya). The rest is MIT.
