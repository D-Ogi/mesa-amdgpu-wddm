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
This repository builds all Mesa user-mode components from one branch and one Mesa commit (`27.0.0-devel`, upstream `3be3a5b074d`) using one unified Meson option set with `zstd` enabled:

| Component | Meson Config (`mesa-configs.json`) | Target DLL(s) | Role in the Nagi Stack |
|---|---|---|---|
| **RADV Vulkan ICD (x64 and x86)** | `radv` | `vulkan_radeon.dll` and `amdgpu_wddm_radv.dll` (one link, one `vulkan_radeon.pdb`) | Native Vulkan 1.4 ICD (`vulkan_radeon.dll`) and hosted Vulkan backend (`amdgpu_wddm_radv.dll`) for D3D12 (`vkd3d-proton`), D3D11 (`DXVK`), and Zink DWM. |
| **Unified Zink UMD + OpenGL 4.6 ICD (x64 and x86)** | `zink` | `bc250d3d_zink.dll` (x64) / `bc250d3d_zink32.dll` (x86) | Single Gallium Zink DLL serving both the hosted `d3d10umd` desktop compositor (`dwm.exe`) and the system OpenGL 4.6 ICD (`OpenGLDriverName` / `OpenGLDriverNameWow`) with lazy WGL initialization. |
| **Software Fallback UMD (x64 and x86)** | `llvmpipe-umd` | `bc250d3d.dll` (x64) / `bc250d3d32.dll` (x86) | Standalone Gallium `d3d10umd` on `llvmpipe`/`softpipe` for bring-up and fallback diagnostics, with Windows-only imports. |

### Key Technical Changes Over Upstream Mesa

- **WDDM2 Winsys for RADV (`src/amd/vulkan/winsys/wddm2/`):**
  - Maps RADV buffer objects, GPU virtual addresses, residency, and command streams onto Windows WDDM2.
  - Supports both `D3DKMT` in standalone ICD mode and D3D runtime callbacks in hosted shell mode, plus dynamic `win32u.dll` dispatch for WinPE environments.
  - Native multi-IB (`BC2S`) submission on graphics and compute queues with oversized command-stream splitting and compute indirect-dispatch chaining.
  - GPU-side paging fence waits, bounded BO reuse caching with budgeted drains, lockless fence fast paths, and release-mode deferred-witness removal.
  - `VK_EXT_memory_budget` backed by atomic `D3DKMT_QUERYVIDEOMEMORYINFO` (`LOCAL` + `NON_LOCAL`) queries with saturating arithmetic and honest over-budget pressure reporting across unified APUs, split APUs, and discrete GPUs.
  - Win32 and DXGI WSI presentation (`wsi_common_win32.cpp`, `radv_wddm2_wsi.c`) for native Vulkan applications.
  - Phoenix (`gfx1103`) `ac_gpu_info` and WDDM2 capability parsing alongside Cyan Skillfish (`gfx1013`).
- **Unified Zink Desktop UMD and OpenGL 4.6 ICD (`src/gallium/drivers/zink/`, `src/gallium/frontends/d3d10umd_zink/`, `src/gallium/frontends/wgl/`):**
  - Unifies the D3D10 desktop Zink fixes (36 non-merge commits across 22 files in `src/gallium/drivers/zink/`, `+1,548/-116` lines, plus `d3d10umd_zink`) onto one commit.
  - Also includes the OpenGL Zink ICD fixes (12 non-merge commits across 8 files, `+104/-10` lines), including the null displaytarget guard in `zink_kopper_acquire_readback`.
  - Exports all 51 WGL/OpenGL ICD entry points and all 53 hosted D3D10/DWM UMD entry points from one `bc250d3d_zink.dll` binary (`gallium_wgl_d3d10.def.in`).
  - Isolates hosted D3D10 Vulkan instances (`owned_zdev`) from WGL OpenGL screens so the two frontends never share device state.
  - Defers WGL initialization (`TlsAlloc`, thread snapshots, `SetWindowsHookEx`) until the first state-dependent WGL call (`stw_ensure_init`).
  - Pure D3D10/DWM hosts and `DrvValidateVersion` probes pay zero WGL startup or teardown cost and never late-initialize during detach.
- **Standalone Software Fallback UMD (`src/gallium/frontends/d3d10umd/`, `src/gallium/targets/d3d10umd/`):**
  - Keeps `llvmpipe`/`softpipe` separated from the hosted Zink frontend, preserving streaming shadow buffers, shared surface opening, and `llvmpipe` screen-destroy mutex cleanup with zero OpenGL/Vulkan dependencies.
- **Shader Compiler and Hardware Support:**
  - ACO-only RADV builds (`-Dllvm=disabled -Damd-options=[]`, with `build-mesa.ps1` translating legacy `-Damd-use-llvm=false` on older trees).
  - Compiled with `clang-cl` targeting `x86-64-v3` and static C runtime (`-Db_vscrt=mt`) so shipped DLLs carry no external VC++ runtime dependency.
  - D3D12/D3D11 HLK conformance fixes across ACO, NIR, `ac/surface`, and RADV.
  - Covers 1D/2D sparse depth/stencil, non-L2 CP-write barrier tracking, narrow UNORM export rounding, and IEEE-754 64-bit `fdiv`/`frcp`.
  - Also covers geometry multi-stream, mesh shader pipeline statistics, and 32B VRAM DCC / NGG culling on 32B-VRAM APUs.
- **Release vs Lab Flavour Separation:**
  - Release builds compile out diagnostic environment-variable overrides and raw kernel escapes, verified by `tools/quality/flavour_gate.py` in `D-Ogi/amdgpu-wddm`.

## Single Integration Line

All Mesa binaries in a Nagi release come from one commit on `amdgpu-wddm/main`.
Exact release commit pins live in [tools/release/release-sources.json](https://github.com/D-Ogi/amdgpu-wddm/blob/main/tools/release/release-sources.json) in the main repository.
The release gate refuses any release manifest that mixes Mesa commits or duplicates identical build option rows.

## Building and Testing

Builds are driven from [D-Ogi/amdgpu-wddm](https://github.com/D-Ogi/amdgpu-wddm) using `tools/build/build-mesa.ps1` and the Meson option sets recorded in [tools/build/mesa-configs.json](https://github.com/D-Ogi/amdgpu-wddm/blob/main/tools/build/mesa-configs.json).
Full prerequisites (Visual Studio Build Tools, LLVM `clang-cl`, Meson, Ninja, `glslangValidator`, Python) live in [docs/build.md](https://github.com/D-Ogi/amdgpu-wddm/blob/main/docs/build.md).

Example: build the release 64-bit RADV Vulkan ICD (`vulkan_radeon.dll` and `amdgpu_wddm_radv.dll` from one link):

```powershell
pwsh -NoProfile -File tools/build/build-mesa.ps1 `
    -Config radv `
    -Source <path-to-mesa-amdgpu-wddm> `
    -Build <build-output-dir> `
    -Arch x64 `
    -Compiler clang-cl `
    -ClangToolchain <path-to-llvm-win64> `
    -Flavour release `
    -Variant release,isa
```

Example: build the unified 64-bit Zink D3D10 + OpenGL 4.6 ICD (`bc250d3d_zink.dll`):

```powershell
pwsh -NoProfile -File tools/build/build-mesa.ps1 `
    -Config zink `
    -Source <path-to-mesa-amdgpu-wddm> `
    -Build <build-output-dir> `
    -Arch x64 `
    -Compiler clang-cl `
    -ClangToolchain <path-to-llvm-win64> `
    -Flavour release `
    -Variant release,isa
```

Host unit tests run directly on the build host without GPU hardware:

- **Meson test suites** (`-Dbuild-tests=true`, `meson test -C <build-dir> --suite amd`, or `build-mesa.ps1 -BuildTests amd`): run Meson-registered unit tests such as `radv_wddm2_budget_test`, `radv_wddm2_phoenix_caps_test`, `radv_wddm2_history_buffer_test`, `radv_bc250_refusal_test`, `radv_ps_front_face_test`, and `radv_compute_border_color_test`.
- **Standalone winsys and Zink harnesses** (`src/amd/vulkan/winsys/wddm2/tests/`, `src/gallium/drivers/zink/tests/`, and `src/gallium/targets/wgl/zink_d3d10/`): verify WDDM2 BO lifetime, queue binding, and hosted Zink surface/MPO/present paths.
  They also verify unified Zink DLL exports and lazy WGL initialization.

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
