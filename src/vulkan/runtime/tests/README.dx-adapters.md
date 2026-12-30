<!-- Copyright (c) 2026 D-Ogi -->
<!-- SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
# DirectX adapter scope host checks (BD-331)

Host checks of src/vulkan/runtime/vk_dx_adapters.c. They load no graphics DLL
and call no kernel thunk: D3DKMT is a mock (dx_adapters_mock/), and so is the
DXGI enumeration `vk_dxgi_adapter_foreach`.

```text
python src/vulkan/runtime/tests/run_dx_adapters.py --compiler <clang.exe> --out <output-directory>
python src/vulkan/runtime/tests/run_dx_adapters.py --compiler <clang.exe> --out <baseline-output> --baseline
```

The first command must return 0. The baseline command must return 1: it
replaces vk_dx_adapters.c with the enumeration before BD-331, in which every
instance lists its adapters through DXGI, and the bound cases fail.

The cases of an instance bound to one adapter LUID (a RADV instance whose host
is our D3D12 or D3D11 driver): the adapter is found when DXGI fails, when DXGI
lists nothing and when DXGI lists another adapter, and DXGI is not called; the
adapter comes from D3DKMT with physical adapter index 0, its PCI ids, the
packed subsystem id, the segment sizes and the software flag; another vendor is
passed on (the driver's try_create_for_dx decides); an unknown LUID and an
adapter without PCI ids return VK_ERROR_INITIALIZATION_FAILED with one log
line; each opened adapter is closed once; the callback's error is returned.
The cases of an unbound instance (a plain Vulkan application): the DXGI
enumeration and its failure are kept.

The kmt_enum_* cases cover `vk_d3dkmt_adapter_foreach`, the board probe of
RADV (radv_bc250_present) for an instance without a host: the board is found
through D3DKMTEnumAdapters2 when DXGI fails and when DXGI lists another
adapter, and DXGI is not called; a failed enumeration returns
VK_ERROR_INITIALIZATION_FAILED with one log line; an empty list calls nothing;
an adapter without PCI ids is not offered; every listed adapter is closed, also
when the callback stops the walk; an adapter that arrives between the count and
the list costs one retry. In the baseline these cases use DXGI, as the probe
did before, and fail. A hosted instance probes only its bound LUID through
`vk_dx_adapter_foreach`, which the bound cases above cover.

Limits: the mock does not model a linked adapter with more than one physical
adapter, and the checks do not cover RADV's own vendor and support checks
(create_dx_physical_device, radv_is_gpu_supported).
