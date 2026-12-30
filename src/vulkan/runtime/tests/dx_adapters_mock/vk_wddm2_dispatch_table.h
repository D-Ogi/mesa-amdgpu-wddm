/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
 *
 * Test replacement of the generated vk_wddm2_dispatch_table.h for
 * dx_adapters_test.c (BD-331). The same NTSTATUS prelude as the generated
 * header, the real SDK d3dkmthk.h, and WDDM2_DISPATCH bound to the mock
 * kernel of the test instead of gdi32.
 */
#ifndef VK_WDDM_DISPATCH_TABLE_H
#define VK_WDDM_DISPATCH_TABLE_H

#include <stdint.h>

#define NTSTATUS LONG
#define NT_SUCCESS(status) (status >= 0)

#define UMDF_USING_NTSTATUS
#include <windows.h>
#include <d3dkmthk.h>

/* winnt.h defines some of these as DWORD; the mock answers with NTSTATUS. */
#undef STATUS_SUCCESS
#undef STATUS_INVALID_PARAMETER
#undef STATUS_NOT_SUPPORTED
#define STATUS_SUCCESS ((NTSTATUS)(0))
#define STATUS_INVALID_PARAMETER ((NTSTATUS)(0xC000000DL))
#define STATUS_NOT_SUPPORTED ((NTSTATUS)(0xC00000BBL))
#define STATUS_BUFFER_TOO_SMALL ((NTSTATUS)(0xC0000023L))

NTSTATUS APIENTRY mock_OpenAdapterFromLuid(D3DKMT_OPENADAPTERFROMLUID *arg);
NTSTATUS APIENTRY mock_QueryAdapterInfo(const D3DKMT_QUERYADAPTERINFO *arg);
NTSTATUS APIENTRY mock_CloseAdapter(const D3DKMT_CLOSEADAPTER *arg);
NTSTATUS APIENTRY mock_EnumAdapters2(D3DKMT_ENUMADAPTERS2 *arg);

#define WDDM2_DISPATCH(call) mock_##call

#endif /* VK_WDDM_DISPATCH_TABLE_H */
