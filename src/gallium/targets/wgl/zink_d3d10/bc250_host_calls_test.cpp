/*
 * Copyright (c) 2026 D-Ogi
 * SPDX-License-Identifier: MIT
 */

/*
 * Host test of the kernel calls that the hosted UMD makes for RADV
 * (Bc250HostDispatch, frontends/d3d10umd_zink/Device.cpp), without a WDDM
 * runtime, a GPU or a Vulkan driver. The real CreateDevice runs. The screen
 * constructor below stands in for Zink: it takes the host that CreateDevice
 * made and calls it with the arguments that RADV's winsys sends
 * (radv_wddm2_cs.c, radv_wddm2_bo.c, vk_wddm2_monitored_fence.c). It returns
 * no screen, so the device creation ends there.
 *
 * RADV sets one flag on submission signals (AllowFenceRewind) and one on the
 * release of an allocation (AssumeNotInUse). The host must carry both to the
 * runtime where the callback has a flags field, accept and report the drop
 * once on the flagless CPU signal callback, and refuse every other flag: a
 * refused signal costs the device, and a silent drop changes what the caller
 * asked for.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "State.h"
#include "Device.h"
#include "Bc250Config.h"

#include <d3dkmthk.h>

#include "util/bc250_host_bootstrap.h"

static unsigned failures, checks;
#define CHECK(cond, ...) do { checks++; if (!(cond)) { failures++; printf("FAIL %s:%d: ", __func__, __LINE__); \
   printf(__VA_ARGS__); printf("\n"); } } while (0)

static const int32_t kNotSupported = (int32_t)0xc00000bb, kInvalidParameter = (int32_t)0xc000000d;
static const HANDLE kDevice = (HANDLE)0x10;

// What the last callback got. The arrays live only during the call, so they
// are copied there.
static DWORD runtimeThread;
static UINT gpuSignals, cpuSignals, deallocates, deallocates2, contextsMade, contextsGone, wrongThread;
static D3DDDICB_SIGNALSYNCHRONIZATIONOBJECTFROMGPU2 gpuSignal;
static D3DDDICB_DEALLOCATE2 released2;
static D3DDDICB_DEALLOCATE released;
static D3DKMT_HANDLE handles[2];
static UINT64 values[2];
static HANDLE signalContext;
static UINT objects;

static void OnRuntimeThread(HANDLE hDevice)
{
   if (GetCurrentThreadId() != runtimeThread || hDevice != kDevice) wrongThread++;
}

static void KeepObjects(UINT count, const D3DKMT_HANDLE *list, const UINT64 *fenceValues)
{
   objects = count;
   for (UINT i = 0; i < 2; ++i) {
      handles[i] = i < count ? list[i] : 0;
      values[i] = i < count && fenceValues ? fenceValues[i] : 0;
   }
}

static HRESULT APIENTRY CreateContextVirtualCb(HANDLE hDevice, D3DDDICB_CREATECONTEXTVIRTUAL *create)
{
   OnRuntimeThread(hDevice);
   create->hContext = (HANDLE)(UINT_PTR)(0x7C00 + ++contextsMade);
   return S_OK;
}

static HRESULT APIENTRY DestroyContextCb(HANDLE hDevice, const D3DDDICB_DESTROYCONTEXT *)
{
   OnRuntimeThread(hDevice);
   contextsGone++;
   return S_OK;
}

static HRESULT APIENTRY SignalFromGpu2Cb(HANDLE hDevice, const D3DDDICB_SIGNALSYNCHRONIZATIONOBJECTFROMGPU2 *signal)
{
   OnRuntimeThread(hDevice);
   gpuSignals++;
   gpuSignal = *signal;
   signalContext = signal->BroadcastContextCount == 1 ? signal->BroadcastContextArray[0] : NULL;
   KeepObjects(signal->ObjectCount, signal->ObjectHandleArray, signal->MonitoredFenceValueArray);
   return S_OK;
}

static HRESULT APIENTRY SignalFromCpuCb(HANDLE hDevice, const D3DDDICB_SIGNALSYNCHRONIZATIONOBJECTFROMCPU *signal)
{
   OnRuntimeThread(hDevice);
   cpuSignals++;
   KeepObjects(signal->ObjectCount, signal->ObjectHandleArray, signal->FenceValueArray);
   return S_OK;
}

static HRESULT APIENTRY DeallocateCb(HANDLE hDevice, const D3DDDICB_DEALLOCATE *release)
{
   OnRuntimeThread(hDevice);
   deallocates++;
   released = *release;
   KeepObjects(release->NumAllocations, release->HandleList, NULL);
   return S_OK;
}

static HRESULT APIENTRY Deallocate2Cb(HANDLE hDevice, const D3DDDICB_DEALLOCATE2 *release)
{
   OnRuntimeThread(hDevice);
   deallocates2++;
   released2 = *release;
   KeepObjects(release->NumAllocations, release->HandleList, NULL);
   return S_OK;
}

static HRESULT APIENTRY PresentCb(HANDLE, DXGIDDICB_PRESENT *) { return E_FAIL; }
static void APIENTRY SetErrorCb(D3D10DDI_HRTCORELAYER, HRESULT) {}

// Bc250Config.cpp asks for the Vulkan driver next to this program. The host
// needs no such file here, so the configuration is this one.
extern "C" const struct Bc250Config *Bc250GetConfig(void)
{
   static struct Bc250Config config;
   config.hosted_render = config.runtime_probe = true;
   config.icd_status = S_OK;
   strcpy_s(config.icd_path, sizeof(config.icd_path), "none");
   return &config;
}
extern "C" int Bc250UmdVerbose(void) { return 0; }
extern "C" HRESULT Bc250QueryAdapterLuid(const void *, UINT64 *) { return E_NOTIMPL; }

extern "C" struct pipe_screen *d3d10_create_screen(void) { return NULL; }
extern "C" bool d3d10_hosted_bootstrap(struct bc250_host *) { return false; }
extern "C" int d3d10_release_hosted_resource(struct pipe_context *, struct pipe_resource **) { return -1; }

static bool withDeallocate2;
static unsigned screens;

static int32_t Ask(const struct bc250_host *host, UINT operation, void *argument)
{
   return host->dispatch(host->userdata, operation, argument);
}

static void SignalFromGpu(const struct bc250_host *host, D3DKMT_HANDLE context)
{
   // The application's fences of one submission. The second value is behind
   // the first: a timeline can be signalled out of order (wait before signal).
   const D3DKMT_HANDLE fences[2] = {0x40000801, 0x40000802};
   const UINT64 fenceValues[2] = {7, 3};
   D3DKMT_SIGNALSYNCHRONIZATIONOBJECTFROMGPU2 signal = {};
   signal.ObjectCount = 2;
   signal.ObjectHandleArray = fences;
   signal.BroadcastContextCount = 1;
   signal.BroadcastContextArray = &context;
   signal.MonitoredFenceValueArray = fenceValues;

   D3DDDICB_SIGNALFLAGS rewind = {};
   rewind.AllowFenceRewind = 1;
   signal.Flags = rewind;
   int32_t status = Ask(host, BC250_HOST_SignalSynchronizationObjectFromGpu2, &signal);
   CHECK(status == 0 && gpuSignals == 1, "RADV's signal of a submission: status %08x, %u calls of the runtime",
         (unsigned)status, gpuSignals);
   CHECK(gpuSignal.Flags.Value == rewind.Value, "the runtime got the flags %x, not %x", gpuSignal.Flags.Value,
         rewind.Value);
   CHECK(signalContext == (HANDLE)0x7C02 && objects == 2 && handles[0] == fences[0] && handles[1] == fences[1] &&
         values[0] == 7 && values[1] == 3, "the signal changed on its way: context %p, %u objects, %x=%llu %x=%llu",
         signalContext, objects, handles[0], (unsigned long long)values[0], handles[1], (unsigned long long)values[1]);

   // The progress signal of the winsys has no flag, and gets none.
   signal.Flags.Value = 0;
   status = Ask(host, BC250_HOST_SignalSynchronizationObjectFromGpu2, &signal);
   CHECK(status == 0 && gpuSignals == 2 && gpuSignal.Flags.Value == 0,
         "a signal without a flag: status %08x, %u calls, flags %x", (unsigned)status, gpuSignals,
         gpuSignal.Flags.Value);

   // Every other bit, alone and beside the known one.
   for (UINT bit = 0; bit < 32; ++bit) {
      if ((1u << bit) == rewind.Value) continue;
      for (UINT known = 0; known < 2; ++known) {
         signal.Flags.Value = (1u << bit) | (known ? rewind.Value : 0);
         status = Ask(host, BC250_HOST_SignalSynchronizationObjectFromGpu2, &signal);
         CHECK(status == kNotSupported && gpuSignals == 2, "a signal with the flags %x: status %08x, %u calls",
               signal.Flags.Value, (unsigned)status, gpuSignals);
      }
   }

   // A context that the host did not make.
   const D3DKMT_HANDLE stranger = context + 1;
   signal.Flags = rewind;
   signal.BroadcastContextArray = &stranger;
   status = Ask(host, BC250_HOST_SignalSynchronizationObjectFromGpu2, &signal);
   CHECK(status == kInvalidParameter && gpuSignals == 2, "a signal on an unknown context: status %08x, %u calls",
         (unsigned)status, gpuSignals);

   // Broadcast count above the fixed stack array bound.
   signal.BroadcastContextArray = &context;
   signal.BroadcastContextCount = D3DDDI_MAX_BROADCAST_CONTEXT + 1;
   status = Ask(host, BC250_HOST_SignalSynchronizationObjectFromGpu2, &signal);
   CHECK(status == kNotSupported && gpuSignals == 2, "a signal with too many contexts: status %08x, %u calls",
         (unsigned)status, gpuSignals);
}

static void SignalFromCpu(const struct bc250_host *host)
{
   // D3DDDICB_SIGNALSYNCHRONIZATIONOBJECTFROMCPU has no Flags field; the host accepts and drops
   // AllowFenceRewind (logging it once) and refuses every other bit, alone and beside it.
   const D3DKMT_HANDLE fence = 0x40000803;
   const UINT64 fenceValue = 9;
   D3DKMT_SIGNALSYNCHRONIZATIONOBJECTFROMCPU signal = {};
   signal.ObjectCount = 1;
   signal.ObjectHandleArray = &fence;
   signal.FenceValueArray = &fenceValue;
   D3DDDICB_SIGNALFLAGS rewind = {};
   rewind.AllowFenceRewind = 1;
   signal.Flags = rewind;
   int32_t status = Ask(host, BC250_HOST_SignalSynchronizationObjectFromCpu, &signal);
   CHECK(status == 0 && cpuSignals == 1 && objects == 1 && handles[0] == fence && values[0] == 9,
         "RADV's signal from the CPU: status %08x, %u calls, %x=%llu", (unsigned)status, cpuSignals, handles[0],
         (unsigned long long)values[0]);
   signal.Flags.Value = 0;
   status = Ask(host, BC250_HOST_SignalSynchronizationObjectFromCpu, &signal);
   CHECK(status == 0 && cpuSignals == 2, "a CPU signal without a flag: status %08x, %u calls", (unsigned)status,
         cpuSignals);
   for (UINT bit = 0; bit < 32; ++bit) {
      if ((1u << bit) == rewind.Value) continue;
      for (UINT known = 0; known < 2; ++known) {
         signal.Flags.Value = (1u << bit) | (known ? rewind.Value : 0);
         status = Ask(host, BC250_HOST_SignalSynchronizationObjectFromCpu, &signal);
         CHECK(status == kNotSupported && cpuSignals == 2, "a CPU signal with the flags %x: status %08x, %u calls",
               signal.Flags.Value, (unsigned)status, cpuSignals);
      }
   }
}

static void ReleaseAllocation(const struct bc250_host *host)
{
   const D3DKMT_HANDLE allocation = 0x40000104;
   D3DKMT_DESTROYALLOCATION2 destroy = {};
   destroy.AllocationCount = 1;
   destroy.phAllocationList = &allocation;
   int32_t status = Ask(host, BC250_HOST_DestroyAllocation2, &destroy);
   CHECK(status == 0 && deallocates == 1 && deallocates2 == 0 && !released.hResource && objects == 1 &&
         handles[0] == allocation, "a release without a flag: status %08x, %u and %u calls, %x", (unsigned)status,
         deallocates, deallocates2, handles[0]);

   // A buffer whose last work is proved done. A runtime without the call for
   // it makes the host refuse, and RADV releases the buffer without the flag.
   D3DDDICB_DESTROYALLOCATION2FLAGS idle = {};
   idle.AssumeNotInUse = 1;
   destroy.Flags = idle;
   status = Ask(host, BC250_HOST_DestroyAllocation2, &destroy);
   if (withDeallocate2)
      CHECK(status == 0 && deallocates == 1 && deallocates2 == 1 && !released2.hResource &&
            released2.Flags.Value == idle.Value && objects == 1 && handles[0] == allocation,
            "a release of an idle buffer: status %08x, %u and %u calls, flags %x", (unsigned)status, deallocates,
            deallocates2, released2.Flags.Value);
   else
      CHECK(status == kNotSupported && deallocates == 1 && deallocates2 == 0,
            "a release of an idle buffer without the runtime's call: status %08x, %u and %u calls", (unsigned)status,
            deallocates, deallocates2);

   const UINT before = deallocates + deallocates2;
   for (UINT bit = 0; bit < 32; ++bit) {
      if ((1u << bit) == idle.Value) continue;
      for (UINT known = 0; known < 2; ++known) {
         destroy.Flags.Value = (1u << bit) | (known ? idle.Value : 0);
         status = Ask(host, BC250_HOST_DestroyAllocation2, &destroy);
         CHECK(status == kNotSupported && deallocates + deallocates2 == before,
               "a release with the flags %x: status %08x, %u calls more", destroy.Flags.Value, (unsigned)status,
               deallocates + deallocates2 - before);
      }
   }
   // RADV's handles are allocations of the runtime device. A kernel resource
   // is not one of them.
   destroy.hResource = 0x50000000;
   for (UINT known = 0; known < 2; ++known) {
      destroy.Flags.Value = known ? idle.Value : 0;
      status = Ask(host, BC250_HOST_DestroyAllocation2, &destroy);
      CHECK(status == kNotSupported && deallocates + deallocates2 == before,
            "a release of a kernel resource, flags %x: status %08x", destroy.Flags.Value, (unsigned)status);
   }
}

extern "C" struct pipe_screen *d3d10_create_hosted_screen(struct bc250_host *host, const char *)
{
   screens++;
   D3DKMT_CREATECONTEXTVIRTUAL create = {};
   int32_t status = Ask(host, BC250_HOST_CreateContextVirtual, &create);
   // The context of the D3D device is the first one, RADV's is the second.
   CHECK(status == 0 && create.hContext && contextsMade == 2, "RADV's context: status %08x, %u contexts",
         (unsigned)status, contextsMade);
   SignalFromGpu(host, create.hContext);
   SignalFromCpu(host);
   ReleaseAllocation(host);
   D3DKMT_DESTROYCONTEXT destroy = {};
   destroy.hContext = create.hContext;
   status = Ask(host, BC250_HOST_DestroyContext, &destroy);
   CHECK(status == 0 && contextsGone == 1, "the end of RADV's context: status %08x, %u", (unsigned)status,
         contextsGone);
   return NULL;
}

static void OneDevice(bool deallocate2)
{
   withDeallocate2 = deallocate2;
   gpuSignals = cpuSignals = deallocates = deallocates2 = contextsMade = contextsGone = wrongThread = screens = 0;
   runtimeThread = GetCurrentThreadId();

   DXGI_DDI_BASE_CALLBACKS dxgi = {};
   dxgi.pfnPresentCb = PresentCb;
   D3DDDI_DEVICECALLBACKS kernel = {};
   kernel.pfnCreateContextVirtualCb = CreateContextVirtualCb;
   kernel.pfnDestroyContextCb = DestroyContextCb;
   kernel.pfnSignalSynchronizationObjectFromGpu2Cb = SignalFromGpu2Cb;
   kernel.pfnSignalSynchronizationObjectFromCpuCb = SignalFromCpuCb;
   kernel.pfnDeallocateCb = DeallocateCb;
   kernel.pfnDeallocate2Cb = deallocate2 ? Deallocate2Cb : NULL;
   D3D10DDI_CORELAYER_DEVICECALLBACKS core = {};
   core.pfnSetErrorCb = SetErrorCb;

   Adapter adapter = {};
   adapter.luid = 1;
   D3D10DDI_HADAPTER hAdapter = {};
   hAdapter.pDrvPrivate = &adapter;
   D3D10DDIARG_CREATEDEVICE create = {};
   create.Interface = D3D10_0_DDI_INTERFACE_VERSION;
   create.hRTDevice.handle = kDevice;
   create.pKTCallbacks = &kernel;
   create.pUMCallbacks = &core;
   create.DXGIBaseDDI.pDXGIBaseCallbacks = &dxgi;
   create.hDrvDevice.pDrvPrivate = calloc(1, sizeof(Device));

   const HRESULT hr = CreateDevice(hAdapter, &create);
   CHECK(hr == E_OUTOFMEMORY && screens == 1, "the device creation without a screen: %08lx, %u screens", hr, screens);
   CHECK(contextsMade == 2 && contextsGone == 2, "%u contexts made, %u gone", contextsMade, contextsGone);
   CHECK(!wrongThread, "%u calls of the runtime came from another thread or device", wrongThread);
   free(create.hDrvDevice.pDrvPrivate);
}

int main(void)
{
   _set_error_mode(_OUT_TO_STDERR);
   OneDevice(true);
   OneDevice(false);
   printf("%s: %u checks, %u failures\n", failures ? "FAIL" : "PASS", checks, failures);
   return failures ? 1 : 0;
}
