<!-- Copyright (c) 2026 D-Ogi -->
<!-- SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
# Nagi (`amdgpu-wddm`) - Mesa Fork

Mesa side of [Nagi (`amdgpu-wddm`)](https://github.com/D-Ogi/amdgpu-wddm), an open Windows 11 WDDM driver stack for AMD GPUs.
It is built first and hardware-verified on the ASRock BC-250 (AMD Cyan Skillfish APU, `gfx1013`).
Its per-IP architecture extends to PlayStation 5 (AMD Oberon) and newer AMD GPUs.

[Main Repository](https://github.com/D-Ogi/amdgpu-wddm) | [Latest Release](https://github.com/D-Ogi/amdgpu-wddm/releases/latest) | [Install Guide](https://github.com/D-Ogi/amdgpu-wddm/blob/main/docs/testing/INSTALL.md) | [Discord](https://discord.gg/NY9c4ETnDm) | [Issues](https://github.com/D-Ogi/amdgpu-wddm/issues) | [Upstream Mesa](https://gitlab.freedesktop.org/mesa/mesa)

> *Nie od razu Kraków zbudowano* - Krakow was not built in a day. Neither is a Windows WDDM2 winsys for RADV.

## What This Fork Provides

The kernel-mode driver (`bc250kmd.sys`), D3D12/D3D11 user-mode shells, installer, control app, facts, and gates live in [D-Ogi/amdgpu-wddm](https://github.com/D-Ogi/amdgpu-wddm).
This repository carries the Mesa components that sit behind the Windows Vulkan, Direct3D, and OpenGL runtimes:

| Component | Target DLL | Role in the Nagi Stack |
|---|---|---|
| **Hosted RADV (WDDM2, x64 and x86)** | `amdgpu_wddm_radv.dll` | Vulkan 1.4 backend loaded by the Nagi D3D12 (`vkd3d-proton`) and D3D11 (`DXVK`) user-mode shells. |
| **System RADV ICD (x64)** | `vulkan_radeon.dll` | Native 64-bit Windows Vulkan 1.4 ICD for games, compute, and AI workloads (`llama.cpp` and ComfyUI). |
| **System RADV ICD (WoW64 x86)** | `vulkan_radeon.dll` (32-bit) | 32-bit Windows Vulkan ICD for WoW64 applications. |
| **Zink Desktop UMD** | `bc250d3d_zink.dll` | Gallium `d3d10umd` user-mode driver over Vulkan for the Windows Desktop Window Manager (`dwm.exe`). |
| **OpenGL ICD (Zink / WGL)** | `amdgpu_wddm_gl.dll` | System OpenGL 4.6 installable client driver registered through `OpenGLDriverName`. |
| **Software Fallback UMD (x64 and x86)** | `bc250d3d.dll` | Gallium `d3d10umd` on `llvmpipe`/`softpipe` for bring-up and fallback diagnostics. |

### Key Technical Changes Over Upstream Mesa

- **WDDM2 Winsys for RADV (`src/amd/vulkan/winsys/wddm2/`):**
  - Maps RADV buffer objects, GPU virtual addresses, residency, and command streams onto Windows WDDM2.
  - Supports both `D3DKMT` in standalone ICD mode and D3D runtime callbacks in hosted shell mode.
  - Native multi-IB (`BC2S`) submission on graphics and compute queues with oversized command-stream splitting and compute indirect-dispatch chaining.
  - GPU-side paging fence waits, bounded BO reuse caching with budgeted drains, lockless fence fast paths, and release-mode deferred-witness removal.
  - `VK_EXT_memory_budget` backed by atomic `D3DKMT_QUERYVIDEOMEMORYINFO` (`LOCAL` + `NON_LOCAL`) queries with saturating arithmetic and honest over-budget pressure reporting across unified APUs, split APUs, and discrete GPUs.
  - Win32 and DXGI WSI presentation (`wsi_common_win32.cpp`, `radv_wddm2_wsi.c`) for native Vulkan applications.
- **Shader Compiler and Hardware Support:**
  - ACO-only RADV builds (`-Dllvm=disabled -Damd-options=[]`, with `build-mesa.ps1` translating legacy `-Damd-use-llvm=false` on older lines).
  - Compiled with `clang-cl` targeting `x86-64-v3` and static C runtime (`-Db_vscrt=mt`) so shipped DLLs carry no external VC++ runtime dependency.
  - D3D12/D3D11 HLK conformance fixes across ACO, NIR, `ac/surface`, and RADV.
  - Covers 1D and 2D sparse depth/stencil, non-L2 CP-write barrier tracking, narrow UNORM export rounding, and IEEE-754 64-bit `fdiv`/`frcp`.
  - Geometry multi-stream and mesh shader pipeline statistics fixes, plus 32B VRAM DCC and NGG culling on 32B-VRAM APUs.
- **Release vs Lab Flavour Separation:**
  - Release builds compile out diagnostic environment-variable overrides and raw kernel escapes, verified by `tools/quality/flavour_gate.py` in `D-Ogi/amdgpu-wddm`.

## Component Lines and Branches

Exact release commit pins for every shipped binary live in [tools/release/release-sources.json](https://github.com/D-Ogi/amdgpu-wddm/blob/main/tools/release/release-sources.json) in the main repository.

| Component Line | Upstream Mesa Base | Meson Config (`mesa-configs.json`) | Purpose |
|---|---|---|---|
| `amdgpu-wddm/main` | `27.0.0-devel` (`972981f9e36`, 2026-12-08) | `radv-mt` (x64 and x86) | Default integration branch for hosted RADV (`amdgpu_wddm_radv.dll`, D3D12/D3D11 stack). |
| `t39/fork-sync-20261209-system` | `27.0.0-devel` (`972981f9e36`, 2026-12-08) | `radv-system` (x64) | 64-bit system Vulkan ICD (`vulkan_radeon.dll`) with Win32/DXGI WSI. |
| `t39/fork-sync-20261209-wow64` | `27.0.0-devel` (`972981f9e36`, 2026-12-08) | `radv-mt` (x86) | 32-bit WoW64 Vulkan ICD (`vulkan_radeon.dll`). |
| `t39/zink-dwm-shadow` | `27.0.0-devel` (`a0ef4c88056`, 2026-10-23) | `zink-umd` (x64) | Native Zink `d3d10umd` desktop compositor driver (`bc250d3d_zink.dll`). |
| OpenGL ICD line (pinned in `release-sources.json`) | `27.0.0-devel` (`a0ef4c88056`, 2026-10-23) | `zink-gl-icd` (x64) | System OpenGL 4.6 ICD (`amdgpu_wddm_gl.dll`). |
| Software fallback UMD line (pinned in `release-sources.json`) | `27.0.0-devel` (`a0ef4c88056`, 2026-10-23) | `llvmpipe-umd` (x64 and x86) | Software `llvmpipe`/`softpipe` D3D10 fallback UMD (`bc250d3d.dll`). |
| Desktop RADV ICD line (pinned in `release-sources.json`) | `27.0.0-devel` (`a0ef4c88056`, 2026-10-23) | `radv` (x64) | Dedicated desktop RADV ICD loaded inside `dwm.exe` (`payload/desktop/amdgpu_wddm_radv.dll`). |

## Building and Testing

Builds are driven from [D-Ogi/amdgpu-wddm](https://github.com/D-Ogi/amdgpu-wddm) using `tools/build/build-mesa.ps1` and the Meson option sets recorded in [tools/build/mesa-configs.json](https://github.com/D-Ogi/amdgpu-wddm/blob/main/tools/build/mesa-configs.json).
Full prerequisites (Visual Studio Build Tools, LLVM `clang-cl`, Meson, Ninja, `glslangValidator`, Python) live in [docs/build.md](https://github.com/D-Ogi/amdgpu-wddm/blob/main/docs/build.md).

Example: build the release 64-bit system Vulkan ICD (`vulkan_radeon.dll`):

```powershell
pwsh -NoProfile -File tools/build/build-mesa.ps1 `
    -Config radv-system `
    -Source <path-to-mesa-amdgpu-wddm> `
    -Build <build-output-dir> `
    -Arch x64 `
    -Compiler clang-cl `
    -ClangToolchain <path-to-llvm-win64> `
    -Flavour release `
    -Variant release,isa
```

Example: build the hosted RADV backend (`amdgpu_wddm_radv.dll`) from `amdgpu-wddm/main`:

```powershell
pwsh -NoProfile -File tools/build/build-mesa.ps1 `
    -Config radv-mt `
    -Source <path-to-mesa-amdgpu-wddm> `
    -Build <build-output-dir> `
    -Arch x64 `
    -Compiler clang-cl `
    -ClangToolchain <path-to-llvm-win64> `
    -Flavour release `
    -Variant release,isa
```

Host unit tests run directly on the build host without GPU hardware:

- **Meson test suites** (`-Dbuild-tests=true`, `meson test -C <build-dir> --suite amd`, or `build-mesa.ps1 -BuildTests amd`): run Meson-registered unit tests such as `radv_wddm2_budget_test`, `radv_wddm2_history_buffer_test`, `radv_ps_front_face_test`, and `radv_compute_border_color_test`.
- **Standalone winsys mock harnesses** (`src/amd/vulkan/winsys/wddm2/tests/`): compile and run directly against the winsys sources (`radv_wddm2_bo_lifetime_test.c`, `radv_wddm2_queue_binding_test.c`, and `radv_wddm2_winsys_cache_test.c`).

## Reporting Issues and Contributing

- **Do not report bugs in this fork to upstream Mesa.** File issues against [D-Ogi/amdgpu-wddm/issues](https://github.com/D-Ogi/amdgpu-wddm/issues) with the driver version, GPU model, and reproduction steps.
- Follow the contribution and review guidelines in [D-Ogi/amdgpu-wddm/CONTRIBUTING.md](https://github.com/D-Ogi/amdgpu-wddm/blob/main/CONTRIBUTING.md).
- Keep `README.rst` identical to upstream Mesa's original file to avoid merge conflicts during upstream syncs.

## License and Provenance

Upstream Mesa uses the MIT license and other permissive licenses listed in [docs/license.rst](docs/license.rst) and [licenses/MIT](licenses/MIT).
Every Mesa file that this fork does not change keeps those terms.

All `amdgpu-wddm` changes in this fork are Copyright (c) 2026 D-Ogi.
From the revision that adds [NOTICE](NOTICE) they are under the PolyForm Noncommercial License 1.0.0, the license of the driver ([licenses/PolyForm-Noncommercial-1.0.0](licenses/PolyForm-Noncommercial-1.0.0)).
Private persons, universities, public institutions, and charities may use them at no cost.
A company needs a separate agreement with D-Ogi.

Revision `ba70f69dac90fb746323ef04ab5467458d201b3d` and every earlier revision keep the MIT terms for those changes.
That covers every driver release up to and including `tester.39v10`, and nothing takes those terms away.

A file that holds content of Mesa and changes of this fork keeps the notice of its author, with the terms of the fork under it.
A file that holds no content of this fork is unchanged.
[NOTICE](NOTICE) and [REUSE.toml](REUSE.toml) hold the complete statement.

Write to the GitHub profile of the author, https://github.com/D-Ogi, about a paid license.
The project has no mail address.
[NOTICE](NOTICE) also holds the permission for videos, streams, reviews and benchmarks, and the rule for the name, the logo and the mascot.

If the Mesa project wants a change of this fork, ask D-Ogi: a part of it can be given to Mesa under MIT.

Not affiliated with or endorsed by AMD, ASRock, Sony, or Microsoft.
