/* Copyright (c) 2026 D-Ogi */
/* Parts of this file come from lonewolf0622/bc250meshtaskwork, MIT, which commit 5e247e4c165d of this fork brought in. */
/* SPDX-License-Identifier: MIT AND PolyForm-Noncommercial-1.0.0 */

#ifndef RADV_BC250_H
#define RADV_BC250_H
#include "vulkan/vulkan_core.h"
#include <stdbool.h>
#include "util/macros.h"
#include "util/u_atomic.h"
#include "amd_family.h"
#include "radv_bc250_route.h"
#include "radv_bc250_pipeline_plan.h"
#include "radv_constants.h"

/* The one rule that identifies a BC-250 device (Cyan Skillfish, GFX1013) after the device is open. Every BC-250
 * switch of a physical device, a device or a command buffer calls it with pdev->info.family; no switch compares the
 * family itself. Before a device is open, radv_bc250_present() in radv_bc250.c identifies the board from its PCI ids,
 * and the wddm2 winsys confirms it from the bc250kmd caps blob (ws->bc250).
 */
static inline bool
radv_bc250_family(enum radeon_family family)
{
   return family == CHIP_GFX1013;
}
/* The application constant table of a lowered mesh or task draw and of a DGC sequence. A lowered stage reads the
 * application push constants and push data from it with global loads at any offset that the application can write,
 * so it holds the whole push space.
 */
#define BC250_APPLICATION_CONSTANT_BYTES MAX_PUSH_DATA_SIZE
struct radv_device;
struct radv_pipeline_layout;
struct radv_graphics_pipeline;
struct radv_graphics_pipeline_state;
struct radv_cmd_buffer;
void radv_bc250_idx_create(struct radv_device *device, struct radv_graphics_pipeline *pipeline,
                           const VkGraphicsPipelineCreateInfo *pCreateInfo);
bool radv_bc250_draw_idx(struct radv_cmd_buffer *cmd_buffer, struct radv_graphics_pipeline *pipeline,
                         uint32_t x, uint32_t y, uint32_t z);
bool radv_bc250_draw_idx_indirect(struct radv_cmd_buffer *cmd_buffer, struct radv_graphics_pipeline *pipeline,
                                  uint64_t records, uint32_t max_count, uint32_t stride, uint64_t count_va);
VkResult radv_bc250_clone_task_library(struct radv_device *device,
   struct radv_graphics_pipeline *pipeline, const struct radv_graphics_pipeline *source,
   const struct radv_pipeline_layout *layout);

VkResult radv_bc250_prepare_task(struct radv_device *device,
                                struct radv_graphics_pipeline *pipeline,
                                const struct radv_graphics_pipeline_state *gfx_state);
void radv_bc250_draw_task_dgc(struct radv_cmd_buffer *cmd_buffer, uint64_t input,
                              uint64_t count, uint32_t draw_id, uint64_t *scratch);
void radv_bc250_draw_task(struct radv_cmd_buffer *cmd_buffer,
                         uint32_t x, uint32_t y, uint32_t z);
void radv_bc250_draw_task_indirect(struct radv_cmd_buffer *cmd_buffer, uint64_t address,
                                  uint32_t draw_count, uint32_t stride, uint64_t count_address);
void radv_bc250_draw_split(struct radv_cmd_buffer *cmd_buffer, uint32_t x, uint32_t y, uint32_t z);
void radv_bc250_draw_split_indirect(struct radv_cmd_buffer *cmd_buffer, uint64_t input,
                                   uint32_t records, uint32_t stride, uint64_t count);
/* RADV_BC250_SPLIT_BATCH_PREP: ends the open split-argument batch. Called at
 * every rendering begin/end, barrier, conditional rendering begin/end,
 * vkCmdExecuteCommands and command buffer begin/reset. */
void radv_bc250_split_batch_close_slow(struct radv_cmd_buffer *cmd_buffer);
#define radv_bc250_split_batch_close(cmd_buffer)                                                                      \
   do {                                                                                                               \
      struct radv_cmd_buffer *const _bc250_cmd = (cmd_buffer);                                                        \
      if (unlikely(_bc250_cmd->bc250_split_batch))                                                                    \
         radv_bc250_split_batch_close_slow(_bc250_cmd);                                                               \
   } while (0)

void radv_bc250_idx_batch_close_slow(struct radv_cmd_buffer *cmd_buffer, bool discard);
#define radv_bc250_idx_batch_close(cmd_buffer, discard)                                                               \
   do {                                                                                                               \
      struct radv_cmd_buffer *const _bc250_cmd = (cmd_buffer);                                                        \
      const bool _bc250_discard = (discard);                                                                          \
      if (unlikely(_bc250_cmd->bc250_idx_batch))                                                                      \
         radv_bc250_idx_batch_close_slow(_bc250_cmd, _bc250_discard);                                                 \
   } while (0)

void radv_bc250_idx_restore_slow(struct radv_cmd_buffer *cmd_buffer);
#define radv_bc250_idx_restore(cmd_buffer)                                                                            \
   do {                                                                                                               \
      struct radv_cmd_buffer *const _bc250_cmd = (cmd_buffer);                                                        \
      if (unlikely(_bc250_cmd->bc250_idx_restore))                                                                    \
         radv_bc250_idx_restore_slow(_bc250_cmd);                                                                     \
   } while (0)

void radv_bc250_idx_storage_reset_slow(struct radv_cmd_buffer *cmd_buffer, bool destroy);
#define radv_bc250_idx_storage_reset(cmd_buffer, destroy)                                                             \
   do {                                                                                                               \
      struct radv_cmd_buffer *const _bc250_cmd = (cmd_buffer);                                                        \
      const bool _bc250_destroy = (destroy);                                                                          \
      if (unlikely((_bc250_destroy && _bc250_cmd->bc250_idx_side) || _bc250_cmd->bc250_idx_npages ||                  \
                   _bc250_cmd->bc250_idx_pool_bo || _bc250_cmd->bc250_idx_batch_upload_bytes))                        \
         radv_bc250_idx_storage_reset_slow(_bc250_cmd, _bc250_destroy);                                               \
   } while (0)

void radv_bc250_idx_device_finish(struct radv_device *device);

void radv_bc250_task_tails_free_slow(struct radv_cmd_buffer *cmd_buffer);
#define radv_bc250_task_tails_free(cmd_buffer)                                                                        \
   do {                                                                                                               \
      struct radv_cmd_buffer *const _bc250_cmd = (cmd_buffer);                                                        \
      if (unlikely(_bc250_cmd->bc250_idx_dbg_n || _bc250_cmd->bc250_idx_dbg_pool ||                                   \
                   _bc250_cmd->bc250_task_tails.data))                                                                \
         radv_bc250_task_tails_free_slow(_bc250_cmd);                                                                 \
   } while (0)
/* RADV_BC250_TASK_TAIL in DGC: the slots after the first start this far into the 1 MiB program. */
#define BC250_DGC_TAIL_OFFSET 65536u
#define BC250_DGC_TAIL_BYTES (1048576u - BC250_DGC_TAIL_OFFSET)
struct nir_shader;
void radv_bc250_pp_direct_fs_inputs(struct nir_shader *fs);
struct radv_compiler_info;
struct radv_shader_stage;
/* RADV_BC250_MESH_DIRECT_READ parts (compiler key bc250_mesh_direct_read, see
 * radv_bc250_direct_read_parts). */
#define RADV_BC250_DIRECT_READ_EXPORT  (1u << 0) /* export from the staging (ac_nir_lower_ngg_mesh) */
#define RADV_BC250_DIRECT_READ_UNIFORM (1u << 1) /* one LDS cell per uniform output */
#define RADV_BC250_DIRECT_READ_DEAD    (1u << 2) /* dead shared-variable cleanup */
#define RADV_BC250_DIRECT_READ_INDEX16 (1u << 3) /* 16-bit primitive index staging */
#define RADV_BC250_DIRECT_READ_CORNER  (1u << 4) /* load only the selected triangle corner */
#define RADV_BC250_DIRECT_READ_ALL     0x1fu
#define RADV_BC250_MESH_SAFE_CHECK_KEY (1u << 5)
#define RADV_BC250_MESH_SAFE_LOCAL_KEY (1u << 6)
#define RADV_BC250_MESH_SAFE_STATS_KEY (1u << 7)
unsigned radv_bc250_direct_read_parts(const char *option);
/* BC250_MESH_NIR_DUMP: writes <dir>/<sequence>_<blake3>.nir (a small header and
 * nir_serialize of the lowered NGG Mesh shader) for the offline oracle. */
void radv_bc250_dump_mesh_nir(const char *dir, const struct nir_shader *nir, unsigned wave_size,
                              unsigned hw_workgroup_size, const unsigned char *blake3,
                              const uint32_t index_staging[4], uint32_t compact_flags, uint64_t pp_params,
                              uint32_t clipcull);
bool radv_bc250_expand_primitive_attributes(struct nir_shader *mesh, struct nir_shader *fs, bool compact_policy,
                                            bool reclaim_dead_shared, unsigned direct_read, bool *over_budget,
                                            bool *dead_shared, uint32_t index_staging[4], bool *compact_map,
                                            bool clamp_primitives, bool allow_vram_staging,
                                            bool *needs_vram_staging, uint32_t *vram_staging_bytes_out);
bool radv_bc250_mesh_needs_expansion(struct nir_shader *mesh);
bool radv_bc250_prepare_bary_affine(const struct radv_compiler_info *ci, struct radv_shader_stage *ms,
                                   struct nir_shader *fs);
bool radv_bc250_mesh_safe_owned(struct nir_shader **mesh, struct nir_shader **fs, bool corners, bool bary, bool tiny, bool last, bool io16, bool piece, bool mesh_queries,
                              unsigned direct_read, uint32_t index_staging[4],
                                uint64_t *pp_locations);
bool radv_bc250_bary_ref_slots(const struct nir_shader *producer, const struct nir_shader *fs,
                              int *raw_slot, int *flat_slot);
bool radv_bc250_mesh_private_bary(const struct radv_compiler_info *compiler_info,
                                 struct nir_shader *fs);
bool radv_bc250_mesh_fs_refused(const struct radv_compiler_info *compiler_info, struct nir_shader *fs);
bool radv_bc250_autocull_size_policy(const struct radv_compiler_info *compiler_info,
                                   unsigned prims, unsigned wave, unsigned lanes);
bool radv_bc250_mesh_safe_direct_candidate(struct nir_shader *mesh, bool parallel);
bool radv_bc250_mesh_safe_direct_candidate_slots(struct nir_shader *mesh, bool parallel, unsigned max_slots);
struct radv_bc250_mesh_contract;
bool radv_bc250_mesh_safe_direct_contract_slots(struct nir_shader *mesh,
                                                const struct radv_bc250_mesh_contract *contract,
                                                bool parallel, unsigned max_slots);
/* RADV_BC250_MESH_CLIPCULL_CONST: removes the constant non-negative clip/cull distance stores
 * of a Mesh shader (variables, before the BC250 rewrites). fs: the linked fragment shader
 * (NULL: none); fs_known false: not known (nothing is removed). */
bool radv_bc250_mesh_clip_cull_const(struct nir_shader *mesh, const struct nir_shader *fs, bool fs_known);
struct radv_compiler_info;
struct radv_shader_info;
/* RADV_BC250_MESH_CULLDIST_CULL: split a triangle Mesh shader with cull distances and more than 64
 * primitives, so that its pieces cull them in the one-wave autocull class. */
bool radv_bc250_mesh_culldist_split(const struct radv_compiler_info *compiler_info, const struct nir_shader *mesh);
/* After the NGG lowering: why a BC250 Mesh pipeline is refused for its position exports, or NULL
 * (radv_shader.c). */
const char *radv_bc250_mesh_pos_export_refusal(const struct radv_compiler_info *compiler_info,
                                               const struct nir_shader *nir, const struct radv_shader_info *info);
/* The clip/cull distance outputs a Mesh shader writes (VARYING_BIT_CLIP_DIST0/1, CULL_DIST0/1). */
#define RADV_BC250_CLIPCULL_OUTPUTS (VARYING_BIT_CLIP_DIST0 | VARYING_BIT_CLIP_DIST1 | VARYING_BIT_CULL_DIST0 | \
                                     VARYING_BIT_CULL_DIST1)
bool radv_bc250_mesh_amd_route(bool enabled, bool fast, bool merged, struct nir_shader *mesh, bool has_task, bool multiview,
                               bool allow_clipcull);
struct radv_graphics_state_key;
unsigned radv_bc250_autocull_wide_level(const char *option);
bool radv_bc250_mesh_autocull_candidate(const struct nir_shader *mesh, bool expanded, bool merged, bool amd_mesh,
                                        bool multiview, const struct radv_graphics_state_key *gfx_state,
                                        const char **reason);
/* RADV_BC250_MESH_MERGE plan: K API workgroups of L invocations (lane stride S),
 * V vertices and P primitives each, become one subgroup of vm vertices, K*P
 * primitives and `lanes` threads.
 * Stage 1 (pp = false): vm = K*V+3 (3 sink vertices for hole primitives).
 * Stage 2 (pp = true, per-primitive outputs or CullPrimitive): every output is
 * staged in LDS and re-emitted by lane h for physical vertex h; instance k owns
 * physical vertices [k*c, (k+1)*c), c = V-1+P when per-primitive data rides on
 * a private provoking vertex per primitive (provoking = true), else c = V
 * (CullPrimitive only); vm = K*c+3. */
struct radv_bc250_merge_plan {
   unsigned k, s, l, v, p, vm, lanes, lds;
   bool subgroup_ops;
   unsigned wave;       /* wave size of the merged shader (32 only for stage 2 with subgroup operations) */
   bool pp;             /* stage 2: staged outputs, per-lane re-emission */
   bool provoking;      /* stage 2: per-primitive data on a private provoking vertex */
   bool provoking_last; /* the provoking vertex is corner 2 (else corner 0) */
   bool cull;           /* CullPrimitive becomes hole primitives */
   unsigned c;          /* physical vertices per instance */
   /* Set by the caller: option A indirect (RADV_BC250_MESH_MERGE_INDIRECT=a).
    * The grid comes from the dims user SGPR when it is nonzero; address32_hi
    * completes its 32-bit address. */
   bool dims;
   uint32_t address32_hi;
   const char *reason; /* why the shader is not merged (planner returned false) */
};
/* pp_refusal: NULL when the pipeline allows stage 2 (per-primitive data on a
 * provoking vertex), otherwise why not; provoking_last: static provoking mode. */
bool radv_bc250_mesh_merge_plan(struct nir_shader *mesh, const char *pp_refusal, bool provoking_last,
                                struct radv_bc250_merge_plan *plan);
bool radv_bc250_merge_mesh(struct nir_shader *mesh, struct nir_shader *fs, const struct radv_bc250_merge_plan *plan);
/* True when the Mesh shader writes per-primitive data other than the indices. */
bool radv_bc250_mesh_has_per_primitive_data(struct nir_shader *mesh);
/* NULL when a fragment shader can read per-primitive inputs as flat inputs of
 * the provoking vertex, otherwise the reason. */
const char *radv_bc250_merge_fs_refusal(struct nir_shader *fs);
/* Default per-piece primitive ceiling of the Mesh split (RADV_BC250_PERF_PIECE_PRIMS). */
#define RADV_BC250_DEFAULT_PIECE_PRIMS 63
/* piece_select (direct_split only, RADV_BC250_SPLIT_PREP_FREE): the piece may also come from
 * bc250_constants.split_piece (radv_bc250.c, bc250_split_flat_index). */
/* Set only while radv_graphics_pipeline_init retries a pipeline every other route refused
 * (RADV_BC250_MESH_SPLIT_ANY): Mesh-only lines/points may then split. */
/* flockfile(3) is POSIX: the Microsoft CRT locks each stdio call by itself and spells the
 * explicit form _lock_file. The BC250 diagnostics print one record under one lock. */
#if defined(_MSC_VER)
#define flockfile(f) _lock_file(f)
#define funlockfile(f) _unlock_file(f)
#endif

/* Acquire/release access to the async-compile ready flag. MSVC has no __atomic builtins; on
 * x86-64 an ordinary aligned load and store already carry the hardware ordering, and the
 * compiler barrier keeps the dependent shader-pointer loads on the right side of the flag. */
#if defined(_MSC_VER)
#include <intrin.h>
static inline int
radv_bc250_acquire_load(const int *flag)
{
   const int value = *(const volatile int *)flag;
   _ReadWriteBarrier();
   return value;
}
static inline void
radv_bc250_release_store(int *flag, int value)
{
   _ReadWriteBarrier();
   *(volatile int *)flag = value;
}
#else
static inline int
radv_bc250_acquire_load(const int *flag)
{
   return __atomic_load_n(flag, __ATOMIC_ACQUIRE);
}
static inline void
radv_bc250_release_store(int *flag, int value)
{
   __atomic_store_n(flag, value, __ATOMIC_RELEASE);
}
#endif

/* A mesh or task route that cannot prove a recorded command refuses the command buffer instead of
 * drawing something wrong. vkEndCommandBuffer may only return VK_ERROR_OUT_OF_HOST_MEMORY or
 * VK_ERROR_OUT_OF_DEVICE_MEMORY, so the refusal must use one of those: the reference's
 * VK_ERROR_FEATURE_NOT_PRESENT is not a legal return there, and vkd3d-proton treats an undefined code
 * as fatal. Capability-level refusals (pipeline creation, layout creation) keep their own codes. */
#define RADV_BC250_CMD_REFUSED VK_ERROR_OUT_OF_DEVICE_MEMORY

/* A command buffer that a BC-250 route fails makes vkEndCommandBuffer return the error and nothing else: no check is
 * named, and vkd3d-proton writes no line of it in the release flavour. So a site that fails a command buffer does it
 * through radv_bc250_cmd_refuse, and the first failure of a recording writes one amdgpu-wddm line
 * (radv_bc250_refusal.c):
 *    radv/bc250: command buffer <pointer> refused: site=<function> reason=<check> result=<VkResult>
 * A later failure of the same recording writes nothing, because the first one decides the result. One site writes at
 * most RADV_BC250_REFUSAL_LINES lines in a process, then one line that says so; each site has its own count, so a
 * site that refuses often does not hide another one.
 * Cost: nothing on a path that does not fail. A failure costs one predictable branch on
 * radv_bc250_device_env::refusal_lines when the process has no amdgpu-wddm log stream, and then
 * vk_command_buffer_set_error with the file and line of the site, as before.
 *
 * A failure at a site outside these sites (upstream RADV, the Vulkan runtime, the winsys) writes no site line. So
 * radv_EndCommandBuffer of a recording that failed writes one line (radv_bc250_end_note):
 *    radv/bc250: command buffer <pointer> end: result=<VkResult> site_line=written site=<function>
 *    radv/bc250: command buffer <pointer> end: result=<VkResult> site_line=budget_used site=<function>
 *    radv/bc250: command buffer <pointer> end: result=<VkResult> site_line=none
 * written: the site line of the refusal that decided the result is in the log. budget_used: that site had used its
 * line budget, so its line is not in the log. none: no BC-250 refusal site failed the recording, so an upstream site
 * decided the result. The end lines with site_line=none and the end lines after a site refusal each have a process
 * budget of RADV_BC250_REFUSAL_LINES lines, then one line that says so. Cost: one predictable branch on the result of
 * radv_EndCommandBuffer. refusal_lines is true only when radv_bc250_family() is true, so no other device writes a
 * line. */
#define RADV_BC250_REFUSAL_LINES 16
void radv_bc250_refusal_note(struct radv_cmd_buffer *cmd_buffer, uint32_t *site_lines, VkResult result,
                             const char *site, const char *reason);
void radv_bc250_end_note(const struct radv_cmd_buffer *cmd_buffer, VkResult result);
#define radv_bc250_cmd_refuse(cmd_buffer, result, reason)                                                            \
   do {                                                                                                               \
      static uint32_t radv_bc250_refusal_site_lines;                                                                  \
      const VkResult radv_bc250_refusal_result = (result);                                                            \
      if (unlikely(radv_cmd_buffer_device(cmd_buffer)->bc250_env.refusal_lines))                                      \
         radv_bc250_refusal_note((cmd_buffer), &radv_bc250_refusal_site_lines, radv_bc250_refusal_result, __func__,   \
                                 (reason));                                                                           \
      vk_command_buffer_set_error(&(cmd_buffer)->vk, radv_bc250_refusal_result);                                      \
   } while (0)

/* Thread-local storage. MSVC has no __thread; our ICD is built with cl.exe. */
#if defined(_MSC_VER)
#define RADV_BC250_THREAD __declspec(thread)
#else
#define RADV_BC250_THREAD __thread
#endif

/* Byte offset of bc250_constants.split_piece / query_buf_va_lo. */
#define RADV_BC250_SPLIT_PIECE_OFFSET 68

extern RADV_BC250_THREAD bool radv_bc250_split_refused_retry;
struct radv_shader_stage;
bool radv_bc250_mesh_wave64_promotable(const struct radv_shader_stage *stage);
struct nir_shader;
void radv_bc250_mesh_set_wave(struct nir_shader *nir, unsigned wave);
/* RADV_BC250_MESH_PIECE_PRIMID: set when written per-primitive builtins are sliced with the pieces. */
extern RADV_BC250_THREAD bool radv_bc250_split_piece_primid;
/* RADV_BC250_MESH_SAFE_PIECES_EXT: set only around the owned admission of a split piece with every
 * direct-read part on. The private-corner LDS estimate then leaves out the per-vertex attribute copies
 * (read directly at export); an actual overflow still spills to the scratch ring and is refused. */
extern RADV_BC250_THREAD bool radv_bc250_owned_lds_direct;
/* RADV_BC250_TASK_GRID_FOLD: set only around the Task-route split. */
extern RADV_BC250_THREAD bool radv_bc250_split_task_grid_fold;
/* Output of radv_bc250_split_mesh: true when task_grid_fold was applied (piece comes from workgroup_index). */
extern RADV_BC250_THREAD bool radv_bc250_split_folded;
/* Output of radv_bc250_split_mesh: LDS byte offset of piece-0 flag when piece_select && pieces > 1 (UINT32_MAX otherwise). */
extern RADV_BC250_THREAD uint32_t radv_bc250_split_piece_zero_lds;
/* Output of radv_bc250_split_mesh: LDS byte offset of pre-cull slice primitive count when old_cull != NULL (UINT32_MAX otherwise). */
extern RADV_BC250_THREAD uint32_t radv_bc250_split_pre_cull_prims_lds;
/* bound_luid: the adapter LUID of a hosted instance (bc250_host.adapter_luid), whose board alone decides; NULL
 * for any other instance. */
void radv_bc250_directmesh_env(const uint64_t *bound_luid);
bool radv_bc250_bary_cid_slot(const struct nir_shader *producer, const struct nir_shader *fs, int *slot);
bool radv_bc250_split_mesh(struct nir_shader *mesh, struct nir_shader *task, struct nir_shader *fs, bool direct_split,
                           bool piece_select, bool balanced_slices, bool parallel_cull, bool output_regions,
                           bool compact_lds, unsigned piece_ceiling, unsigned min_pieces, unsigned *pieces_out);
struct radv_shader;
struct radv_physical_device;
struct radv_pipeline_layout;
struct radv_bc250_pipeline_plan;
struct radv_shader_stage;
bool radv_bc250_nir_uses_dynamic_descriptors(const struct nir_shader *nir,
                                             const struct radv_pipeline_layout *layout);
bool radv_bc250_idx_dynamic_descriptors_ready(const struct nir_shader *nir,
                                              const struct radv_pipeline_layout *layout);
bool radv_bc250_idx_shader_dynamic_sgpr_ok(const struct nir_shader *nir,
                                           const struct radv_pipeline_layout *layout,
                                           const struct radv_shader *shader);
bool radv_bc250_pipeline_plan_admitted(const struct radv_bc250_pipeline_plan *plan,
                                       const struct radv_shader *mesh);
void radv_bc250_capture_pipeline_plan(const struct radv_device *device,
                                      struct radv_graphics_pipeline *pipeline,
                                      const struct radv_shader_stage *mesh_stage);
VkResult radv_bc250_restore_cached_plan(struct radv_device *device,
                                       struct radv_graphics_pipeline *pipeline,
                                       const struct radv_pipeline_layout *layout,
                                       const struct radv_bc250_pipeline_plan *plan,
                                       const struct radv_shader *mesh, const struct radv_shader *fragment,
                                       struct radv_shader *producer, struct radv_shader *setup);
/* Select the immutable helper owner without binding a pipeline for shader objects. */
struct radv_graphics_pipeline *radv_bc250_mesh_pipeline(const struct radv_cmd_buffer *cmd_buffer);

/* Reads the BC250 hot-path switches into device->bc250_env (radv_device.h). */
void radv_bc250_device_env_init(struct radv_device *device, const struct radv_physical_device *pdev);
#if defined(AMDGPU_WDDM_LAB_FLAVOUR)
#define radv_bc250_chain_enabled(device) unlikely((device)->bc250_env.chain_trace)
#else
#define radv_bc250_chain_enabled(device) (((void)(device)), false)
#endif
uint64_t radv_bc250_chain_event_slow(const struct radv_device *device, const char *event, const char *format, ...);
#define radv_bc250_chain_event(device, event, ...)                                                                    \
   (radv_bc250_chain_enabled(device) ? radv_bc250_chain_event_slow((device), (event), __VA_ARGS__) : (uint64_t)0)
void radv_bc250_chain_state(struct radv_cmd_buffer *cmd, const char *event, const struct radv_shader *shader);
void radv_bc250_chain_packets(struct radv_cmd_buffer *cmd);
VkResult radv_bc250_prepare_direct_split(struct radv_device *device, struct radv_graphics_pipeline *pipeline);
/* RADV_BC250_MESH_MERGE option A: one prep dispatch per indirect call writes
 * the driver records, then the merged draw launches ceil(N/K) groups. */
void radv_bc250_draw_merge_indirect(struct radv_cmd_buffer *cmd_buffer, unsigned merge_k, uint64_t input,
                                    uint32_t records, uint32_t stride, uint64_t count);

struct radv_shader;
void radv_bc250_report_mesh_route(const struct radv_device *device, const struct radv_shader *shader,
                                  const char *object, unsigned pieces, bool task, bool ordered, bool empty);

/* BD-119, the hybrid-task GDS contract and progress witness.
 *
 * radv_bc250_gds_available: may a shader of this device execute a GDS access at all (see
 * radeon_winsys::supports_gds). False under WDDM, where no GDS partition is programmed.
 *
 * radv_bc250_task_latched_off: the process has seen a hybrid-task submission that the GPU did not
 * retire. taskShader (hence D3D12 MeshShaderTier) is then reported false for devices created after
 * that point, and a draw or pipeline with an APPLICATION TASK stage is refused instead of submitted
 * (a mesh-only pipeline, whose producer is the internal synthetic one, is not affected). Nothing
 * clears the latch.
 *
 * radv_bc250_task_witness_after_submit: called at the end of every successful queue submit, with
 * carried_witness true only for the submission that carried the command buffer holding an armed
 * hybrid-task draw (radv_cmd_buffer::bc250_task_witness). It never waits: it reads the GPU-written
 * phase word once, reports a draw that reached DONE, and latches the path off only when the phase is
 * still short of DONE after RADV_BC250_TASK_WITNESS_MS, whose default is the KMD's hardware fence
 * budget. A pending draw that is neither done nor past the bound stays pending.
 *
 * radv_bc250_task_witness_poll: the same resolution from a place that is not a submit
 * (vkQueueWaitIdle), so a process that submits once still learns the verdict.
 *
 * radv_bc250_task_witness_device_finish: resolves a last time and releases the witness buffer. */
bool radv_bc250_gds_available(const struct radv_device *device);
bool radv_bc250_task_latched_off(void);
void radv_bc250_task_witness_after_submit_slow(struct radv_device *device, bool carried_witness);
#define radv_bc250_task_witness_after_submit(device, carried_witness)                                                 \
   do {                                                                                                               \
      struct radv_device *const _bc250_dev = (device);                                                                \
      const bool _bc250_carried = (carried_witness);                                                                  \
      if (unlikely(_bc250_carried || p_atomic_read(&_bc250_dev->bc250_task_witness_pending)))                         \
         radv_bc250_task_witness_after_submit_slow(_bc250_dev, _bc250_carried);                                       \
   } while (0)
void radv_bc250_task_witness_poll(struct radv_device *device, const char *where);
void radv_bc250_task_witness_device_finish(struct radv_device *device);

/* The GPU-written phase word of one witnessed hybrid-task draw, in the order the command stream
 * writes it. A phase below DONE after the bound means the CP never got past that point. */
enum radv_bc250_task_phase {
   RADV_BC250_TASK_PHASE_NONE = 0,      /* the command stream did not reach the draw */
   RADV_BC250_TASK_PHASE_PRODUCER = 1,  /* the producer dispatch was issued */
   RADV_BC250_TASK_PHASE_RETIRED = 2,   /* the producer's waves retired (CS_PARTIAL_FLUSH returned) */
   RADV_BC250_TASK_PHASE_DONE = 3,      /* the mesh draw's waves retired as well */
};

#endif
