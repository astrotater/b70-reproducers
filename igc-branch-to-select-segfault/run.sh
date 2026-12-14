#!/usr/bin/env bash
# Compiles the module for each device with ocloc and prints the exit code (139 = segfault). No GPU needed.
cd "$(dirname "$0")"
for d in bmg lnl ptl dg2; do
  ocloc compile -q -spirv_input -file experts_gate_up_swiglu_g.spv -device $d -out_dir "$(mktemp -d)" >/dev/null 2>&1
  echo "$d: exit $?"
done
IGC_EnableBranchToSelect=0 ocloc compile -q -spirv_input -file experts_gate_up_swiglu_g.spv -device bmg -out_dir "$(mktemp -d)" >/dev/null 2>&1
echo "bmg with IGC_EnableBranchToSelect=0: exit $?"
