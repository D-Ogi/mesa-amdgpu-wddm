<!-- Copyright (c) 2026 D-Ogi -->
<!-- SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
# Packed INT8 dot products on gfx1013

Run `sh src/amd/compiler/tools/dot4/ci.sh build-dot4 ndebug` from the Mesa root.
Use a fresh build directory. The tool links the RADV NIR optimizer and ACO, without loading a driver.
The full SPIR-V path models a compute ABI, fixed descriptor layouts and a restricted subset of RADV.
Feed only trusted, validated Vulkan 1.3 compute modules. Inspect the limitations in aco_dot4_count.cpp.

## Reports

```sh
tests=src/amd/compiler/tools/dot4
exe=build-dot4/src/amd/compiler/aco_dot4_count
"$exe" --check-math
"$exe" --suite dense --pipeline radv --metrics --verify-aco
python3 "$tests/run.py" "$exe" --out profiles --baseline "$tests/reference.csv" --strict-isa
python3 "$tests/run.py" "$exe" --out fsr-report --fsr-dir /path/to/translated/shaders
```

The Python runner requires a new output directory. It validates every module with spirv-val.
Both waves are forced for sensitivity analysis. The single-file CLI without --wave chooses
from workgroup size. The synthetic suites use wave64. --metrics appends columns to the CSV.
Basic reports its extra metrics for the nine-dot sample. Legacy waves_per_simd is the VGPR-only
bound. aco_waves is the compiler estimate. exec_bytes excludes embedded data and padding.
code_sha256 covers the entire ACO output, including constants. --dump-code requires a new file.
The output is raw machine code for inspection, unsuitable for direct dispatch.
--verify-aco compares the complete program and resource usage with aco_compile_shader on cloned
NIR, using identical shader arguments. The pre-ACO Vulkan state is outside that comparison.
Opcode counts describe final ACO instructions. The no-dot guard examines the IR passed to assembly.
The math test interprets lowered NIR with Mesa's opcode evaluator against signed 64-bit reference sums.

The four paired runs compare ordinary deferred optimization, early lowering, three MAD24s
after one MUL24, and two independent MUL24/MAD24 pairs. The latter two affect runtime signed
pairs after the deferred round. Other legal optimizations remain enabled.
candidates.csv names a static alternative only if none of the tracked costs rise and neither wave
bound drops. Equal profiles prefer the default. No driver tuning or timing follows from this report.
For comparative CI use the same CSV schema and all rows. Missing cases, duplicates, different SPIR-V,
higher costs and reduced waves fail. --strict-isa additionally requires bit-identical code.
Review even intentional hash changes before replacing reference.csv. The reference was measured
on x86-64 Linux, GCC 14, Mesa fork ba70f69dac90fb746323ef04ab5467458d201b3d with this change.
Different host compilers can select different valid schedules.

The optional FSR input manifest is derived from D-Ogi/amdgpu-wddm commit
5e6a3bbd8696425cc62001df5e872f4d7f1370da, evidence/windows/2026-10-29-int8-dot-lowering,
corpus/after.log and offline/corpus-offline.csv. Supply all 14 original SPIR-V files locally.
Use --entry for a non-default common entry point. The runner checks hashes and raw dot counts.
It compiles modules offline. The grid in the manifest is historical context, never a shader selector.
Use the same arguments on the two trees and --baseline pointing to the first report's profiles.csv.
Do not compare the FSR set with the generated suite's reference.csv.

## Vulkan readback

```sh
c++ -std=c++17 -Wall -Wextra "$tests/gpu.cpp" -o gpu -lvulkan
python3 "$tests/gpu.py" ./gpu software
python3 "$tests/gpu.py" ./gpu bc250
```

Use a Vulkan 1.3 SDK and loader. The first run uses a CPU ICD to test the modules and reference
harness. The second requires RADV and PCI 1002:13fe, and checks unaccelerated 8-bit dot flags.
Both recompile SPIR-V using the selected ICD. Only the installed ICD's own policy is exercised.
The CPU run never executes the ACO binary. Select a single matching ICD. No device is auto-substituted.
