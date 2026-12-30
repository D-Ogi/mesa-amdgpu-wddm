/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 */
/*
 * Test replacement of vk_wddm2_dispatch_table.h for radv_wddm2_open_refusal_test.c.
 * Routes WDDM2_DISPATCH() calls to mock D3DKMT functions instead of gdi32 so the real
 * radv_wddm2_winsys_create() refusal and cleanup paths execute on the host.
 */
#ifndef VK_WDDM_DISPATCH_TABLE_H
#define VK_WDDM_DISPATCH_TABLE_H

#include <stdint.h>

#define NTSTATUS LONG
#define NT_SUCCESS(status) ((status) >= 0)

#define UMDF_USING_NTSTATUS
#include <windows.h>
#include <d3dkmthk.h>

#undef STATUS_SUCCESS
#undef STATUS_INVALID_PARAMETER
#undef STATUS_NOT_SUPPORTED
#undef STATUS_UNSUCCESSFUL
#define STATUS_SUCCESS ((NTSTATUS)(0))
#define STATUS_UNSUCCESSFUL ((NTSTATUS)(0xC0000001L))
#define STATUS_INVALID_PARAMETER ((NTSTATUS)(0xC000000DL))
#define STATUS_NOT_SUPPORTED ((NTSTATUS)(0xC00000BBL))

NTSTATUS APIENTRY mock_OpenAdapterFromLuid(D3DKMT_OPENADAPTERFROMLUID *arg);
NTSTATUS APIENTRY mock_CloseAdapter(const D3DKMT_CLOSEADAPTER *arg);
NTSTATUS APIENTRY mock_QueryAdapterInfo(const D3DKMT_QUERYADAPTERINFO *arg);
NTSTATUS APIENTRY mock_QueryStatistics(D3DKMT_QUERYSTATISTICS *arg);
NTSTATUS APIENTRY mock_QueryVideoMemoryInfo(D3DKMT_QUERYVIDEOMEMORYINFO *arg);
NTSTATUS APIENTRY mock_CreateDevice(D3DKMT_CREATEDEVICE *arg);
NTSTATUS APIENTRY mock_DestroyDevice(const D3DKMT_DESTROYDEVICE *arg);
NTSTATUS APIENTRY mock_CreatePagingQueue(D3DKMT_CREATEPAGINGQUEUE *arg);
NTSTATUS APIENTRY mock_DestroyPagingQueue(D3DDDI_DESTROYPAGINGQUEUE *arg);
NTSTATUS APIENTRY mock_GetDeviceState(D3DKMT_GETDEVICESTATE *arg);

#define WDDM2_DISPATCH(call) mock_##call

#endif /* VK_WDDM_DISPATCH_TABLE_H */
