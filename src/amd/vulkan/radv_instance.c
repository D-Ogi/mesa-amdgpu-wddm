/*
 * Copyright © 2016 Red Hat.
 * Copyright © 2016 Bas Nieuwenhuizen
 *
 * based in part on anv driver which is:
 * Copyright © 2015 Intel Corporation
 *
 * SPDX-License-Identifier: MIT
 */
/* Changes for Nagi (amdgpu-wddm): Copyright (c) 2026 D-Ogi. PolyForm Noncommercial License 1.0.0, see NOTICE. */

#ifdef HAVE_VALGRIND
#include <memcheck.h>
#include <valgrind.h>
#define VG(x) x
#else
#define VG(x) ((void)0)
#endif

#include "tools/radv_debug.h"
#include "tools/radv_debug_hang.h"
#include "radv_entrypoints.h"
#include "radv_instance.h"
#include "radv_queue.h"
#include "radv_bc250.h"
#include "radv_wsi.h"
#include "radv_physical_device.h"
#include "radv_tir.h"
#include "radv_predicated_transfers.h"
#include "radv_pgp_view.h"
#include "radv_pgp_so.h"
#include "radv_bc250_history.h"
#include "radv_bc250_pipeline_sync.h"
#include "radv_bc250_memory.h"
#include "radv_bc250_surface.h"
#include "radv_rtas_tools_vis.h"
#include "radv_pipeline_query_suspend.h"
#include "radv_bc250_vrs.h"
#include "radv_cmd_buffer.h"
#include "radv_conditional_loop.h"
#include "radv_device.h"
#include "radv_device_memory.h"

#include "util/bitset.h"
#include "util/u_debug.h"
#include "vk_instance.h"
#include "vk_log.h"

#ifdef RADV_SUPPORT_RDP
#include "ac_devdriver.h"
#endif

static const struct debug_control_bitset radv_debug_options[] = {
#define OPT1(name, bit)                                                                                                \
   {                                                                                                                   \
      .string = name,                                                                                                  \
      .range = {bit, bit},                                                                                             \
   }
#define OPT2(name, start, end)                                                                                         \
   {                                                                                                                   \
      .string = name,                                                                                                  \
      .range = {start, end},                                                                                           \
   }
   OPT1("nofastclears", RADV_DEBUG_NO_FAST_CLEARS),
   OPT1("nodcc", RADV_DEBUG_NO_DCC),
   OPT2("shaders", RADV_DEBUG_DUMP_SHADERS_BEGIN, RADV_DEBUG_DUMP_SHADERS_END),
   OPT1("nocachecompat", RADV_DEBUG_NO_CACHE_COMPAT),
   OPT1("nocache", RADV_DEBUG_NO_CACHE),
   OPT1("shaderstats", RADV_DEBUG_DUMP_SHADER_STATS),
   OPT1("nohiz", RADV_DEBUG_NO_HIZ),
   OPT1("allbos", RADV_DEBUG_ALL_BOS),
   OPT1("spirv", RADV_DEBUG_DUMP_SPIRV),
   OPT1("syncshaders", RADV_DEBUG_SYNC_SHADERS),
   OPT1("preoptir", RADV_DEBUG_DUMP_PREOPT_IR),
   OPT1("info", RADV_DEBUG_INFO),
   OPT1("startup", RADV_DEBUG_STARTUP),
   OPT1("checkir", RADV_DEBUG_CHECKIR),
   OPT1("nobinning", RADV_DEBUG_NOBINNING),
   OPT1("nongg", RADV_DEBUG_NO_NGG),
   OPT1("metashaders", RADV_DEBUG_DUMP_META_SHADERS),
   OPT1("llvm", RADV_DEBUG_LLVM),
   OPT1("hang", RADV_DEBUG_HANG),
   OPT1("img", RADV_DEBUG_IMG),
   OPT1("noumr", RADV_DEBUG_NO_UMR),
   OPT1("nodisplaydcc", RADV_DEBUG_NO_DISPLAY_DCC),
   OPT1("notccompatcmask", RADV_DEBUG_NO_TC_COMPAT_CMASK),
   OPT1("novrsflatshading", RADV_DEBUG_NO_VRS_FLAT_SHADING),
   OPT1("noatocdithering", RADV_DEBUG_NO_ATOC_DITHERING),
   OPT1("nonggc", RADV_DEBUG_NO_NGGC),
   OPT1("prologs", RADV_DEBUG_DUMP_PROLOGS),
   OPT1("nodma", RADV_DEBUG_NO_DMA_BLIT),
   OPT1("epilogs", RADV_DEBUG_DUMP_EPILOGS),
   OPT1("nofmask", RADV_DEBUG_NO_FMASK),
   OPT1("shadowregs", RADV_DEBUG_SHADOW_REGS),
   OPT1("extra_md", RADV_DEBUG_EXTRA_MD),
   OPT1("nogpl", RADV_DEBUG_NO_GPL),
   OPT1("nort", RADV_DEBUG_NO_RT),
   OPT1("nomeshshader", RADV_DEBUG_NO_MESH_SHADER),
   OPT1("noeso", RADV_DEBUG_NO_ESO),
   OPT1("psocachestats", RADV_DEBUG_PSO_CACHE_STATS),
   OPT1("nirdebuginfo", RADV_DEBUG_NIR_DEBUG_INFO),
   OPT1("dump_trap_handler", RADV_DEBUG_DUMP_TRAP_HANDLER),
   OPT1("vs", RADV_DEBUG_DUMP_VS),
   OPT1("tcs", RADV_DEBUG_DUMP_TCS),
   OPT1("tes", RADV_DEBUG_DUMP_TES),
   OPT1("gs", RADV_DEBUG_DUMP_GS),
   OPT1("ps", RADV_DEBUG_DUMP_PS),
   OPT1("task", RADV_DEBUG_DUMP_TASK),
   OPT1("mesh", RADV_DEBUG_DUMP_MESH),
   OPT1("cs", RADV_DEBUG_DUMP_CS),
   OPT1("nir", RADV_DEBUG_DUMP_NIR),
   OPT1("asm", RADV_DEBUG_DUMP_ASM),
   OPT1("ir", RADV_DEBUG_DUMP_BACKEND_IR),
   OPT1("pso_history", RADV_DEBUG_PSO_HISTORY),
   OPT1("bvh4", RADV_DEBUG_BVH4),
   OPT1("novideo", RADV_DEBUG_NO_VIDEO),
   OPT1("validatevas", RADV_DEBUG_VALIDATE_VAS),
   OPT1("bo_history", RADV_DEBUG_DUMP_BO_HISTORY),
   OPT1("dumpibs", RADV_DEBUG_DUMP_IBS),
   OPT1("vm", RADV_DEBUG_VM),
   OPT1("nosmemmitigation", RADV_DEBUG_NO_SMEM_MITIGATION),
   OPT1("fullsync", RADV_DEBUG_FULL_SYNC),
   OPT1("notmz", RADV_DEBUG_NO_TMZ),
   OPT1("noheap", RADV_DEBUG_NO_HEAP),
   OPT1("blitinfo", RADV_DEBUG_BLIT),
   {
      NULL,
   }
#undef OPT1
#undef OPT2
};

const char *
radv_get_debug_option_name(int id)
{
   assert(id < RADV_DEBUG_COUNT);
   for (uint32_t i = 0; i < ARRAY_SIZE(radv_debug_options) - 1; i++) {
      /* Skip aliases like RADV_DEBUG_DUMP_SHADERS. */
      if (radv_debug_options[i].range[0] != radv_debug_options[i].range[1])
         continue;

      if (radv_debug_options[i].range[0] == (uint32_t)id)
         return radv_debug_options[i].string;
   }
   return NULL;
}

static const struct debug_control radv_perftest_options[] = {
   {"localbos", RADV_PERFTEST_LOCAL_BOS},
   {"dccmsaa", RADV_PERFTEST_DCC_MSAA},
   {"cswave32", RADV_PERFTEST_CS_WAVE_32},
   {"pswave32", RADV_PERFTEST_PS_WAVE_32},
   {"gewave32", RADV_PERFTEST_GE_WAVE_32},
   {"nosam", RADV_PERFTEST_NO_SAM},
   {"sam", RADV_PERFTEST_SAM},
   {"nggc", RADV_PERFTEST_NGGC},
   {"rtwave64", RADV_PERFTEST_RT_WAVE_64},
   {"dmashaders", RADV_PERFTEST_DMA_SHADERS},
   {"nircache", RADV_PERFTEST_NIR_CACHE},
   {"nogttspill", RADV_PERFTEST_NO_GTT_SPILL},
   {"rtcps", RADV_PERFTEST_RT_CPS},
   {"lowlatencydec", RADV_PERFTEST_LOWLATENCYDEC},
   {"lowlatencyenc", RADV_PERFTEST_LOWLATENCYENC},
   {NULL, 0},
};

static const struct debug_control radv_experimental_options[] = {
   {"emulate_rt", RADV_EXPERIMENTAL_EMULATE_RT},
   {"video_decode", RADV_EXPERIMENTAL_VIDEO_DECODE},
   {"transfer_queue", RADV_EXPERIMENTAL_TRANSFER_QUEUE},
   {"video_encode", RADV_EXPERIMENTAL_VIDEO_ENCODE},
   {"hic", RADV_EXPERIMENTAL_HIC},
   {"sparse", RADV_EXPERIMENTAL_SPARSE},
   {"bfloat16", RADV_EXPERIMENTAL_BFLOAT16},
   {"msrtss", RADV_EXPERIMENTAL_MSRTSS},
   {"elf", RADV_EXPERIMENTAL_ELF},
   {NULL, 0},
};

static const struct debug_control radv_trap_excp_options[] = {
   {"mem_viol", RADV_TRAP_EXCP_MEM_VIOL},
   {"float_div_by_zero", RADV_TRAP_EXCP_FLOAT_DIV_BY_ZERO},
   {"float_overflow", RADV_TRAP_EXCP_FLOAT_OVERFLOW},
   {"float_underflow", RADV_TRAP_EXCP_FLOAT_UNDERFLOW},
   {NULL, 0},
};

// clang-format off
static const struct debug_control radv_queue_disable_options[] = {
   {"gfx", RADV_QUEUE_DISABLE_GENERAL},
   {"compute", RADV_QUEUE_DISABLE_COMPUTE},
   {"vdec", RADV_QUEUE_DISABLE_VIDEO_DEC},
   {"venc", RADV_QUEUE_DISABLE_VIDEO_ENC},
   {"transfer", RADV_QUEUE_DISABLE_TRANSFER},
   {"sparse", RADV_QUEUE_DISABLE_SPARSE},
   {NULL, 0},
};
// clang-format on

const char *
radv_get_perftest_option_name(int id)
{
   assert(id < ARRAY_SIZE(radv_perftest_options));
   for (uint32_t i = 0; i < ARRAY_SIZE(radv_perftest_options); i++) {
      if (radv_perftest_options[i].flag == (1ull << id))
         return radv_perftest_options[i].string;
   }
   return NULL;
}

// clang-format off
static const struct debug_control trace_options[] = {
   {"rgp", RADV_TRACE_MODE_RGP},
   {"rra", RADV_TRACE_MODE_RRA},
   {"gamma", RADV_TRACE_MODE_GAMMA},
   {"ctxroll", RADV_TRACE_MODE_CTX_ROLLS},
   {"ranges", RADV_TRACE_MODE_RANGES},
#ifdef RADV_SUPPORT_RDP
   {"rdp", RADV_TRACE_MODE_RDP},
#endif
   {NULL, 0},
};
// clang-format on

static const struct vk_instance_extension_table radv_instance_extensions_supported = {
   .KHR_device_group_creation = true,
   .KHR_external_fence_capabilities = true,
   .KHR_external_memory_capabilities = true,
   .KHR_external_semaphore_capabilities = true,
   .KHR_get_physical_device_properties2 = true,
   .EXT_debug_report = true,
   .EXT_debug_utils = true,

#ifdef RADV_USE_WSI_PLATFORM
   .KHR_get_surface_capabilities2 = true,
   .KHR_surface = true,
   .KHR_surface_maintenance1 = true,
   .KHR_surface_protected_capabilities = true,
   .EXT_surface_maintenance1 = true,
   .EXT_swapchain_colorspace = true,
#endif
#ifdef VK_USE_PLATFORM_WAYLAND_KHR
   .KHR_wayland_surface = true,
#endif
#ifdef VK_USE_PLATFORM_WIN32_KHR
   .KHR_win32_surface = true,
#endif
#ifdef VK_USE_PLATFORM_XCB_KHR
   .KHR_xcb_surface = true,
#endif
#ifdef VK_USE_PLATFORM_XLIB_KHR
   .KHR_xlib_surface = true,
#endif
#ifdef VK_USE_PLATFORM_XLIB_XRANDR_EXT
   .EXT_acquire_xlib_display = true,
#endif
#ifdef VK_USE_PLATFORM_DISPLAY_KHR
   .KHR_display = true,
   .KHR_get_display_properties2 = true,
   .EXT_direct_mode_display = true,
   .EXT_display_surface_counter = true,
   .EXT_acquire_drm_display = true,
#endif
#ifndef VK_USE_PLATFORM_WIN32_KHR
   .EXT_headless_surface = true,
#endif
};

static enum radeon_ctx_pstate
radv_parse_pstate(const char *str)
{
   if (!strcmp(str, "peak")) {
      return RADEON_CTX_PSTATE_PEAK;
   } else if (!strcmp(str, "standard")) {
      return RADEON_CTX_PSTATE_STANDARD;
   } else if (!strcmp(str, "min_sclk")) {
      return RADEON_CTX_PSTATE_MIN_SCLK;
   } else if (!strcmp(str, "min_mclk")) {
      return RADEON_CTX_PSTATE_MIN_MCLK;
   } else {
      return RADEON_CTX_PSTATE_NONE;
   }
}

/* A bc250_host of this contract: its version and size, and the identity, dispatch and adapter it names. */
static bool
radv_bc250_host_valid(const struct bc250_host *host)
{
   return host->version == BC250_HOST_VERSION && host->size == sizeof(*host) && host->identity && host->dispatch &&
          host->adapter_luid;
}

/* Private BC250 structures of the instance chain. Both are validated
 * strictly: a mismatched size or version means the embedder was built
 * against another contract.
 */
static VkResult
radv_instance_parse_bc250(struct radv_instance *instance, const VkInstanceCreateInfo *pCreateInfo)
{
   struct bc250_host_queue_funcs *queue_funcs = NULL;

   for (const VkBaseInStructure *ext = pCreateInfo->pNext; ext; ext = ext->pNext) {
      if ((uint32_t)ext->sType == BC250_HOST_STYPE) {
         const struct bc250_host *host = (const void *)ext;
         if (!radv_bc250_host_valid(host))
            return VK_ERROR_INITIALIZATION_FAILED;
         instance->bc250_host = *host;
         instance->bc250_host.pNext = NULL;
      } else if ((uint32_t)ext->sType == BC250_HOST_ADAPTER_QUERY_STYPE) {
         const struct bc250_host_adapter_query *query = (const void *)ext;
         if (query->version != BC250_HOST_ADAPTER_QUERY_VERSION || query->size != sizeof(*query))
            return VK_ERROR_INITIALIZATION_FAILED;
         instance->bc250_adapter_query = true;
      } else if ((uint32_t)ext->sType == BC250_HOST_POLICY_STYPE) {
         const struct bc250_host_policy *policy = (const void *)ext;
         /* Version 1 is the structure up to `specified` and names no knob: a host built before the knobs
          * moved here keeps working unchanged, which is why the size is checked against the version and
          * not only against sizeof. Anything newer than we know is refused rather than half-read. */
         if (instance->bc250_policy_values.present || (policy->flags & ~BC250_HOST_POLICY_KNOWN_FLAGS) ||
             policy->reserved)
            return VK_ERROR_INITIALIZATION_FAILED;
         if (policy->version == 1u) {
            if (policy->size != BC250_HOST_POLICY_SIZE_V1)
               return VK_ERROR_INITIALIZATION_FAILED;
         } else if (policy->version == BC250_HOST_POLICY_VERSION) {
            if (policy->size != sizeof(*policy) || (policy->specified & ~BC250_HOST_POLICY_KNOWN_SPECIFIED) ||
                policy->reserved2)
               return VK_ERROR_INITIALIZATION_FAILED;
            if ((policy->specified & BC250_HOST_POLICY_HAS_COALESCE) &&
                (policy->coalesce & ~BC250_HOST_POLICY_COALESCE_KNOWN))
               return VK_ERROR_INITIALIZATION_FAILED;
            if ((policy->specified & BC250_HOST_POLICY_HAS_GATHER_SLOTS) &&
                (policy->gather_slots < BC250_HOST_POLICY_GATHER_SLOTS_MIN ||
                 policy->gather_slots > BC250_HOST_POLICY_GATHER_SLOTS_MAX))
               return VK_ERROR_INITIALIZATION_FAILED;
            if (((policy->specified & BC250_HOST_POLICY_HAS_PROGRESS_GPU) && policy->progress_gpu > 1) ||
                ((policy->specified & BC250_HOST_POLICY_HAS_DEFERRED_DESTROY) && policy->deferred_destroy > 1))
               return VK_ERROR_INITIALIZATION_FAILED;
         } else {
            return VK_ERROR_INITIALIZATION_FAILED;
         }
         instance->bc250_policy_values.present = 1;
         instance->bc250_policy_values.flags = policy->flags;
         if (policy->version >= 2u) {
            instance->bc250_policy_values.specified = policy->specified;
            instance->bc250_policy_values.coalesce = policy->coalesce;
            instance->bc250_policy_values.gather_slots = policy->gather_slots;
            instance->bc250_policy_values.progress_gpu = policy->progress_gpu;
            instance->bc250_policy_values.deferred_destroy = policy->deferred_destroy;
         }
      } else if ((uint32_t)ext->sType == BC250_HOST_QUEUE_BINDING_STYPE) {
         const struct bc250_host_queue_binding *binding = (const void *)ext;
         if (binding->version != BC250_HOST_QUEUE_BINDING_VERSION || binding->size != sizeof(*binding) ||
             !binding->funcs || binding->funcs->size != sizeof(*binding->funcs))
            return VK_ERROR_INITIALIZATION_FAILED;
         queue_funcs = binding->funcs;
      }
   }

   if ((instance->bc250_adapter_query || instance->bc250_policy_values.present) && !instance->bc250_host.dispatch)
      return VK_ERROR_INITIALIZATION_FAILED;
   if (!queue_funcs)
      return VK_SUCCESS;

   /* Only the host can create the contexts that binding hands out. */
   if (!instance->bc250_host.dispatch)
      return VK_ERROR_INITIALIZATION_FAILED;

   instance->bc250_bound_queues = true;
   queue_funcs->bind = radv_bc250_bind_queue;
   queue_funcs->unbind = radv_bc250_unbind_queue;
   return VK_SUCCESS;
}

/* The adapter LUID of the bc250_host in the chain, before the instance exists. Only a structure that
 * radv_instance_parse_bc250 would accept names one. */
static bool
radv_instance_host_luid(const VkInstanceCreateInfo *pCreateInfo, uint64_t *luid)
{
   for (const VkBaseInStructure *ext = pCreateInfo->pNext; ext; ext = ext->pNext) {
      if ((uint32_t)ext->sType != BC250_HOST_STYPE)
         continue;
      const struct bc250_host *host = (const void *)ext;
      if (!radv_bc250_host_valid(host))
         return false;
      *luid = host->adapter_luid;
      return true;
   }
   return false;
}

/* Initialize DevDriver for RDP integration. If no RDP is found, the driver runs as normal.
 * The driver may halt in this function if RDP requests it.
 */
static void
radv_instance_init_rdp(struct radv_instance *instance)
{
   instance->devdriver = NULL;
#ifdef RADV_SUPPORT_RDP
   if (instance->vk.trace_mode & RADV_TRACE_MODE_RDP) {
      instance->devdriver = ac_devdriver_create();
      if (instance->devdriver) {
         simple_mtx_init(&instance->devdriver_mtx, mtx_plain);

         /* Enable RGP trace mode so the SQTT layer is enabled.
          * This allows sqtt_QueuePresentKHR to intercept frames and handle trace requests.
          */
         instance->vk.trace_mode |= RADV_TRACE_MODE_RGP;

         /* Ignore MESA_VK_TRACE_FRAME / _TRIGGER / _PER_SUBMIT vars if 'rdp' mode is
          * enabled to not produce any .rgp files in the background.
          */
         if (instance->vk.trace_frame != 0xFFFFFFFF || instance->vk.trace_trigger_file ||
             instance->vk.trace_per_submit) {
            fprintf(stderr, "radv: warning: MESA_VK_TRACE_FRAME / MESA_VK_TRACE_TRIGGER / "
                            "MESA_VK_TRACE_PER_SUBMIT are ignored under MESA_VK_TRACE=rdp; "
                            "RDP drives the capture.\n");
         }
         instance->vk.trace_frame = 0xFFFFFFFF;
         instance->vk.trace_trigger_file = NULL;
         instance->vk.trace_per_submit = false;

         /* Warning to the user in case RADV_THREAD_TRACE_INSTRUCTION_TIMING / _SE_MASK vars are used. */
         if (os_get_option("RADV_THREAD_TRACE_INSTRUCTION_TIMING") ||
             os_get_option("RADV_THREAD_TRACE_INSTRUCTION_TIMING_SE_MASK")) {
            fprintf(stderr, "radv: warning: RADV_THREAD_TRACE_INSTRUCTION_TIMING / "
                            "RADV_THREAD_TRACE_INSTRUCTION_TIMING_SE_MASK are ignored under "
                            "MESA_VK_TRACE=rdp; RDP drives the capture.\n");
         }

         /* Advance init to the next state. If RDP requests platform halt,
          * this will block until RDP sends StepDriver request.
          */
         ac_devdriver_start_early_device_init(instance->devdriver);
      } else {
         /* Tool not present - clear the bit so downstream code does not assume RDP is live. */
         instance->vk.trace_mode &= ~(uint64_t)RADV_TRACE_MODE_RDP;
      }
   }
#endif
}

static void
radv_instance_finish_rdp(struct radv_instance *instance)
{
#ifdef RADV_SUPPORT_RDP
   if (instance->devdriver) {
      ac_devdriver_destroy(instance->devdriver);
      instance->devdriver = NULL;
   }
   simple_mtx_destroy(&instance->devdriver_mtx);
#endif
}

VKAPI_ATTR VkResult VKAPI_CALL
radv_CreateInstance(const VkInstanceCreateInfo *pCreateInfo, const VkAllocationCallbacks *pAllocator,
                    VkInstance *pInstance)
{
   struct radv_instance *instance;
   VkResult result;

   if (!pAllocator)
      pAllocator = vk_default_allocator();

   /* DirectMesh defaults: BC-250 Mesh settings, before any option is read. A hosted instance names its adapter
    * here already; the chain is validated later by radv_instance_parse_bc250, which fails an invalid host. */
   uint64_t host_luid;
   radv_bc250_directmesh_env(radv_instance_host_luid(pCreateInfo, &host_luid) ? &host_luid : NULL);

   instance = vk_zalloc(pAllocator, sizeof(*instance), 8, VK_SYSTEM_ALLOCATION_SCOPE_INSTANCE);
   if (!instance)
      return vk_error(NULL, VK_ERROR_OUT_OF_HOST_MEMORY);

   struct vk_instance_dispatch_table dispatch_table;
   vk_instance_dispatch_table_from_entrypoints(&dispatch_table, &radv_instance_entrypoints, true);
   vk_instance_dispatch_table_from_entrypoints(&dispatch_table, &wsi_instance_entrypoints, false);

   result =
      vk_instance_init(&instance->vk, &radv_instance_extensions_supported, &dispatch_table, pCreateInfo, pAllocator);
   if (result != VK_SUCCESS) {
      vk_free(pAllocator, instance);
      return vk_error(NULL, result);
   }

   result = radv_instance_parse_bc250(instance, pCreateInfo);
   if (result != VK_SUCCESS) {
      vk_instance_finish(&instance->vk);
      vk_free(pAllocator, instance);
      return result;
   }

   vk_instance_add_driver_trace_modes(&instance->vk, trace_options);

   simple_mtx_init(&instance->shader_dump_mtx, mtx_plain);

#ifdef AMDGPU_WDDM_LAB_FLAVOUR
   parse_debug_bitset(os_get_option("RADV_DEBUG"), radv_debug_options, instance->debug_flags);
   instance->perftest_flags = parse_debug_string(os_get_option("RADV_PERFTEST"), radv_perftest_options);
#else
   /* amdgpu-wddm BD-167: no RADV debug or perftest flags from the environment in the release flavour. */
   instance->perftest_flags = 0;
#endif
#ifdef AMDGPU_WDDM_LAB_FLAVOUR
   instance->experimental_flags = parse_debug_string(os_get_option("RADV_EXPERIMENTAL"), radv_experimental_options);
#else
   /* amdgpu-wddm BD-167: no experimental features from the environment in the release flavour; a host
    * policy still decides on sparse binding below. */
   (void)radv_experimental_options;
   instance->experimental_flags = 0;
#endif
   /* A host with a policy decides on sparse binding for its instance; the other bits stay the environment's. */
   {
      const int sparse = bc250_host_policy_sparse_bit(instance->bc250_policy_values.present,
                                                     instance->bc250_policy_values.flags,
                                                      !!(instance->experimental_flags & RADV_EXPERIMENTAL_SPARSE));
      instance->experimental_flags &= ~RADV_EXPERIMENTAL_SPARSE;
      if (sparse)
         instance->experimental_flags |= RADV_EXPERIMENTAL_SPARSE;
   }
#ifdef AMDGPU_WDDM_LAB_FLAVOUR
   instance->trap_excp_flags = parse_debug_string(os_get_option("RADV_TRAP_HANDLER_EXCP"), radv_trap_excp_options);
   instance->profile_pstate = radv_parse_pstate(debug_get_option("RADV_PROFILE_PSTATE", "peak"));
   instance->queue_disable_flags = parse_debug_string(os_get_option("RADV_QUEUE_DISABLE"), radv_queue_disable_options);
#else
   /* amdgpu-wddm BD-167: no trap handler exceptions, profiling power state or disabled queues from the
    * environment in the release flavour; these are the values of an unset variable. */
   (void)radv_trap_excp_options;
   (void)radv_queue_disable_options;
   instance->trap_excp_flags = 0;
   instance->profile_pstate = radv_parse_pstate("peak");
   instance->queue_disable_flags = 0;
#endif

   const bool has_shader_stage_flags = RADV_DEBUG(instance, DUMP_VS) || RADV_DEBUG(instance, DUMP_TCS) ||
                                       RADV_DEBUG(instance, DUMP_TES) || RADV_DEBUG(instance, DUMP_GS) ||
                                       RADV_DEBUG(instance, DUMP_PS) || RADV_DEBUG(instance, DUMP_TASK) ||
                                       RADV_DEBUG(instance, DUMP_MESH) || RADV_DEBUG(instance, DUMP_CS);

   const bool has_compilation_stage_flags = RADV_DEBUG(instance, DUMP_SPIRV) || RADV_DEBUG(instance, DUMP_NIR) ||
                                            RADV_DEBUG(instance, DUMP_PREOPT_IR) ||
                                            RADV_DEBUG(instance, DUMP_BACKEND_IR) || RADV_DEBUG(instance, DUMP_ASM);

   if (has_shader_stage_flags && !has_compilation_stage_flags) {
      /* When shader stages are specified but compilation stages aren't:
       * use a default set of compilation stages.
       */
      BITSET_SET(instance->debug_flags, RADV_DEBUG_DUMP_NIR);
      BITSET_SET(instance->debug_flags, RADV_DEBUG_DUMP_BACKEND_IR);
      BITSET_SET(instance->debug_flags, RADV_DEBUG_DUMP_ASM);
   } else if (!has_shader_stage_flags && has_compilation_stage_flags) {
      /* When compilation stages are specified but shader stages aren't:
       * dump all shader stages.
       */
      BITSET_SET(instance->debug_flags, RADV_DEBUG_DUMP_VS);
      BITSET_SET(instance->debug_flags, RADV_DEBUG_DUMP_TCS);
      BITSET_SET(instance->debug_flags, RADV_DEBUG_DUMP_TES);
      BITSET_SET(instance->debug_flags, RADV_DEBUG_DUMP_GS);
      BITSET_SET(instance->debug_flags, RADV_DEBUG_DUMP_PS);
      BITSET_SET(instance->debug_flags, RADV_DEBUG_DUMP_TASK);
      BITSET_SET(instance->debug_flags, RADV_DEBUG_DUMP_MESH);
      BITSET_SET(instance->debug_flags, RADV_DEBUG_DUMP_CS);
   }

   if (RADV_DEBUG(instance, PSO_HISTORY)) {
      const char *filename = "/tmp/radv_pso_history.log";

      instance->pso_history_logfile = fopen(filename, "w");
      if (!instance->pso_history_logfile)
         fprintf(stderr, "radv: Failed to open log file: %s.\n", filename);
   }

   instance->vk.physical_devices.try_create_for_drm = create_drm_physical_device;
   instance->vk.physical_devices.try_create_for_dx = create_dx_physical_device;
   /* A host (our D3D12 or D3D11 driver) passes the LUID of the adapter it opened, and the winsys accepts no
    * other adapter. The instance then opens that adapter through D3DKMT and lists nothing through DXGI, whose
    * state in the application's process can hide the adapter (BD-331). The vendor check of
    * create_dx_physical_device and radv_is_gpu_supported still decide whether a device is made. */
   if (instance->bc250_host.dispatch) {
      instance->vk.physical_devices.dx_adapter_bound = true;
      instance->vk.physical_devices.dx_adapter_luid = instance->bc250_host.adapter_luid;
   }
   instance->vk.physical_devices.destroy = radv_physical_device_destroy;

   if (RADV_DEBUG(instance, STARTUP))
      fprintf(stderr, "radv: info: Created an instance.\n");

   VG(VALGRIND_CREATE_MEMPOOL(instance, 0, false));

   radv_instance_init_rdp(instance);

   *pInstance = radv_instance_to_handle(instance);

   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
radv_DestroyInstance(VkInstance _instance, const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(radv_instance, instance, _instance);

   if (!instance)
      return;

   radv_instance_finish_rdp(instance);

   VG(VALGRIND_DESTROY_MEMPOOL(instance));

   if (instance->pso_history_logfile)
      fclose(instance->pso_history_logfile);

   simple_mtx_destroy(&instance->shader_dump_mtx);

   vk_instance_finish(&instance->vk);
   vk_free(&instance->vk.alloc, instance);
}

VKAPI_ATTR VkResult VKAPI_CALL
radv_EnumerateInstanceExtensionProperties(const char *pLayerName, uint32_t *pPropertyCount,
                                          VkExtensionProperties *pProperties)
{
   if (pLayerName)
      return vk_error(NULL, VK_ERROR_LAYER_NOT_PRESENT);

   return vk_enumerate_instance_extension_properties(&radv_instance_extensions_supported, pPropertyCount, pProperties);
}

VKAPI_ATTR VkResult VKAPI_CALL
radv_EnumerateInstanceVersion(uint32_t *pApiVersion)
{
   *pApiVersion = RADV_API_VERSION;
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
radv_EnumerateInstanceLayerProperties(uint32_t *pPropertyCount, VkLayerProperties *pProperties)
{
   if (pProperties == NULL) {
      *pPropertyCount = 0;
      return VK_SUCCESS;
   }

   /* None supported at this time */
   return vk_error(NULL, VK_ERROR_LAYER_NOT_PRESENT);
}

static VKAPI_ATTR VkResult VKAPI_CALL
radv_bc250_get_host_contract(uint32_t size, struct bc250_host_contract *out)
{
   if (!out || size != sizeof(*out))
      return VK_ERROR_INITIALIZATION_FAILED;
   *out = bc250_host_contract_description();
   return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL
radv_bc250_tir_query(VkPhysicalDevice physical_device, uint32_t revision, uint32_t structure_size)
{
   VK_FROM_HANDLE(radv_physical_device, pdev, physical_device);
   if (!pdev || (revision != BC250_TIR_REVISION && revision != BC250_TIR_PGP_REVISION) || structure_size != sizeof(struct bc250_tir_pipeline))
      return VK_ERROR_INITIALIZATION_FAILED;
   return pdev->info.gfx_level >= GFX10 ? VK_SUCCESS : VK_ERROR_FEATURE_NOT_PRESENT;
}

static VKAPI_ATTR VkResult VKAPI_CALL
radv_bc250_predicated_transfers_query(VkPhysicalDevice physical_device, uint32_t revision, uint32_t structure_size)
{
   VK_FROM_HANDLE(radv_physical_device, pdev, physical_device);
   if (!pdev || revision != BC250_PREDICATED_TRANSFERS_REVISION ||
       structure_size != sizeof(struct bc250_predicated_transfers_begin_info))
      return VK_ERROR_INITIALIZATION_FAILED;
   return pdev->info.gfx_level >= GFX8 ? VK_SUCCESS : VK_ERROR_FEATURE_NOT_PRESENT;
}

static VkResult VKAPI_CALL
radv_bc250_pgp_view_query(VkPhysicalDevice physical_device, uint32_t revision, uint32_t size,
                          PFN_bc250_cmd_set_pgp_view *command)
{
   if (!command) return VK_ERROR_INITIALIZATION_FAILED;
   *command = NULL;
   VK_FROM_HANDLE(radv_physical_device, pdev, physical_device);
   if (!pdev || revision != BC250_PGP_VIEW_REVISION || size != sizeof(struct bc250_pgp_view_data))
      return VK_ERROR_INITIALIZATION_FAILED;
   if (pdev->info.gfx_level != GFX10) return VK_ERROR_FEATURE_NOT_PRESENT;
   *command = radv_bc250_cmd_set_pgp_view;
   return VK_SUCCESS;
}

static VkResult VKAPI_CALL
radv_bc250_pgp_so_query(VkPhysicalDevice physical_device, uint32_t revision,
   uint32_t size, uint32_t table_size)
{
   VK_FROM_HANDLE(radv_physical_device, pdev, physical_device);
   if (!pdev || revision != BC250_PGP_SO_REVISION || size != sizeof(struct bc250_pgp_so_pipeline) ||
       table_size != sizeof(struct bc250_pgp_so_table))
      return VK_ERROR_INITIALIZATION_FAILED;
   return (pdev->info.gfx_level >= GFX10 && pdev->info.gfx_level <= GFX10_3) ?
      VK_SUCCESS : VK_ERROR_FEATURE_NOT_PRESENT;
}

/* BD-309 (radv_bc250_memory.h): the kernel allocation behind a VkDeviceMemory, for the D3D11 shell's
 * offers of engine-private resources. Imports are refused here and BOs another owner holds are refused
 * by the winsys. */
static VKAPI_ATTR VkResult VKAPI_CALL
radv_bc250_get_memory_allocation(VkDevice _device, VkDeviceMemory _memory, struct bc250_memory_allocation *out)
{
   if (!_device || !_memory || !out || out->revision != BC250_MEMORY_ALLOCATION_REVISION ||
       out->size != sizeof(*out))
      return VK_ERROR_INITIALIZATION_FAILED;
   VK_FROM_HANDLE(radv_device, device, _device);
   VK_FROM_HANDLE(radv_device_memory, mem, _memory);
   out->allocation = 0;
   out->flags = 0;
   out->bytes = 0;
   if (!mem->bo || mem->vk.import_handle_type || mem->vk.host_ptr || !device->ws->buffer_get_kmt_allocation)
      return VK_ERROR_FEATURE_NOT_PRESENT;
   uint32_t allocation = 0;
   bool cpu_mapped = false;
   if (!device->ws->buffer_get_kmt_allocation(device->ws, mem->bo, &allocation, &cpu_mapped))
      return VK_ERROR_FEATURE_NOT_PRESENT;
   out->allocation = allocation;
   out->flags = cpu_mapped ? BC250_MEMORY_ALLOCATION_CPU_MAPPED : 0;
   out->bytes = mem->bo->size;
   return VK_SUCCESS;
}

static VKAPI_ATTR enum bc250_vrs_mode VKAPI_CALL
radv_bc250_query_vrs_provenance(VkPhysicalDevice physical_device)
{
   if (!physical_device)
      return BC250_VRS_MODE_NONE;
   VK_FROM_HANDLE(radv_physical_device, pdev, physical_device);
   if (pdev->info.gfx_level >= GFX10_3)
      return BC250_VRS_MODE_NATIVE_HW;
   if (pdev->bc250_vrs_noop)
      return BC250_VRS_MODE_NOOP_STUB;
   if (pdev->bc250_sw_vrs && pdev->bc250_sw_vrs_tier2)
      return BC250_VRS_MODE_SOFTWARE_TIER2;
   if (pdev->bc250_sw_vrs)
      return BC250_VRS_MODE_SOFTWARE_TIER1;
   return BC250_VRS_MODE_NONE;
}

static VkResult
radv_bc250_fill_history_buffer_support(const struct radv_physical_device *pdev,
                                       struct bc250_history_buffer_support *out)
{
   if (!pdev || !out || out->revision != BC250_HISTORY_BUFFER_SUPPORT_REVISION || out->size != sizeof(*out))
      return VK_ERROR_INITIALIZATION_FAILED;
   /* Per-IP capability gate (BD-506): requires hosted WDDM2 winsys and GFX10+ where golden TSC
    * matches the CP timestamp clock domain (excludes GFX9 Raven/Raven2). */
   out->supported = (pdev->ws && pdev->ws->supports_wddm2_history_buffer && pdev->info.gfx_level >= GFX10) ? 1u : 0u;
   out->reserved = 0u;
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
radv_bc250_query_history_buffer_support(VkDevice _device, struct bc250_history_buffer_support *out)
{
   if (!_device)
      return VK_ERROR_INITIALIZATION_FAILED;
   VK_FROM_HANDLE(radv_device, device, _device);
   return radv_bc250_fill_history_buffer_support(radv_device_physical(device), out);
}

VKAPI_ATTR VkResult VKAPI_CALL
radv_bc250_query_physical_device_history_buffer_support(VkPhysicalDevice _physical_device,
                                                        struct bc250_history_buffer_support *out)
{
   if (!_physical_device)
      return VK_ERROR_INITIALIZATION_FAILED;
   VK_FROM_HANDLE(radv_physical_device, pdev, _physical_device);
   return radv_bc250_fill_history_buffer_support(pdev, out);
}

VKAPI_ATTR VkResult VKAPI_CALL
radv_bc250_query_pipeline_sync_support(VkPhysicalDevice _physical_device, uint32_t *pSupported)
{
   if (pSupported)
      *pSupported = 0u;
   if (!_physical_device || !pSupported)
      return VK_ERROR_INITIALIZATION_FAILED;
   VK_FROM_HANDLE(radv_physical_device, pdev, _physical_device);
   const bool supported =
      pdev->ws && pdev->ws->supports_queue_pipeline_sync &&
      pdev->ws->supports_queue_pipeline_sync(pdev->ws, pdev->info.gfx_level);
   *pSupported = supported ? 1u : 0u;
   return VK_SUCCESS;
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
radv_GetInstanceProcAddr(VkInstance _instance, const char *pName)
{
   if (pName && !strcmp(pName, BC250_HISTORY_BUFFER_SUPPORT_QUERY_NAME))
      return (PFN_vkVoidFunction)radv_bc250_query_history_buffer_support;
   if (pName && !strcmp(pName, BC250_PHYSICAL_DEVICE_HISTORY_BUFFER_SUPPORT_QUERY_NAME))
      return (PFN_vkVoidFunction)radv_bc250_query_physical_device_history_buffer_support;
   if (pName && !strcmp(pName, BC250_SET_QUEUE_PIPELINE_SYNC_NAME))
      return (PFN_vkVoidFunction)radv_bc250_set_queue_pipeline_sync;
   if (pName && !strcmp(pName, VK_AMDGPU_CMD_BEGIN_CONDITIONAL_LOOP_NAME))
      return (PFN_vkVoidFunction)radv_CmdBeginConditionalLoopAMDGPU;
   if (pName && !strcmp(pName, VK_AMDGPU_CMD_END_CONDITIONAL_LOOP_NAME))
      return (PFN_vkVoidFunction)radv_CmdEndConditionalLoopAMDGPU;
   if (!_instance && pName && !strcmp(pName, BC250_PIPELINE_SYNC_SUPPORT_QUERY_NAME))
      return (PFN_vkVoidFunction)radv_bc250_query_pipeline_sync_support;
   if (!_instance && pName && !strcmp(pName, BC250_MEMORY_ALLOCATION_QUERY_NAME))
      return (PFN_vkVoidFunction)radv_bc250_get_memory_allocation;
   if (!_instance && pName && !strcmp(pName, BC250_PGP_SO_QUERY_NAME))
      return (PFN_vkVoidFunction)radv_bc250_pgp_so_query;
   if (!_instance && pName && !strcmp(pName, BC250_PGP_VIEW_QUERY_NAME))
      return (PFN_vkVoidFunction)radv_bc250_pgp_view_query;
   if (!_instance && pName && !strcmp(pName, BC250_TIR_QUERY_NAME))
      return (PFN_vkVoidFunction)radv_bc250_tir_query;
   if (!_instance && pName && !strcmp(pName, BC250_PREDICATED_TRANSFERS_QUERY_NAME))
      return (PFN_vkVoidFunction)radv_bc250_predicated_transfers_query;
   if (!_instance && pName && !strcmp(pName, BC250_HOST_CONTRACT_QUERY_NAME))
      return (PFN_vkVoidFunction)radv_bc250_get_host_contract;
   if (!_instance && pName && !strcmp(pName, BC250_SURFACE_EQUATIONS_QUERY_NAME))
      return (PFN_vkVoidFunction)radv_bc250_get_surface_equations;
#if defined(AMDGPU_WDDM_LAB_FLAVOUR) && defined(_WIN64) && defined(__x86_64__)
   if (!_instance && pName && !strcmp(pName, BC250_WINDOW_IMAGE_QUERY_NAME))
      return (PFN_vkVoidFunction)radv_bc250_get_window_image_surface;
#endif
   if (!_instance && pName && !strcmp(pName, BC250_IMAGE_SURFACE_QUERY_NAME))
      return (PFN_vkVoidFunction)radv_bc250_get_image_surface;
   if (!_instance && pName && !strcmp(pName, BC250_IMAGE_PLANE_SURFACE_QUERY_NAME))
      return (PFN_vkVoidFunction)radv_bc250_get_image_plane_surface;
   if (!_instance && pName && !strcmp(pName, BC250_RTAS_TOOLS_VISUALIZATION_QUERY_NAME))
      return (PFN_vkVoidFunction)radv_bc250_get_rtas_tools_visualization_procs;
   if (!_instance && pName && !strcmp(pName, BC250_PIPELINE_QUERY_SUSPEND_QUERY_NAME))
      return (PFN_vkVoidFunction)radv_bc250_get_pipeline_query_suspend_procs;
   if (!_instance && pName && !strcmp(pName, BC250_VRS_PROVENANCE_QUERY_NAME))
      return (PFN_vkVoidFunction)radv_bc250_query_vrs_provenance;
   VK_FROM_HANDLE(vk_instance, instance, _instance);
   return vk_instance_get_proc_addr(instance, &radv_instance_entrypoints, pName);
}

/* The loader wants us to expose a second GetInstanceProcAddr function
 * to work around certain LD_PRELOAD issues seen in apps.
 */
PUBLIC
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vk_icdGetInstanceProcAddr(VkInstance instance, const char *pName)
{
   return radv_GetInstanceProcAddr(instance, pName);
}
