/* SPDX-License-Identifier: MIT */
/* Host test of the amdgpu-wddm line of a BC-250 command refusal (radv_bc250.h, radv_bc250_cmd_refuse). A refusal
 * fails the command buffer, and vkEndCommandBuffer returns an error that names no check. The test drives real
 * refusal sites, indirect mesh draws whose draw count is over maxDrawIndirectCount with no count buffer:
 * 1. The first refusal of a recording writes one line with its site, the check that refused and the result, and
 *    the command buffer keeps that result.
 * 2. A second refusal of the same recording writes nothing: the first one decides the result.
 * 3. A site writes at most 16 lines in a process, then one line that says so, then nothing.
 * 4. Another site has its own budget.
 * 5. With no amdgpu-wddm log stream (radv_bc250_device_env::refusal_lines false) a refusal writes nothing and the
 *    command buffer still fails.
 * vkEndCommandBuffer of a recording that failed writes one line with its result, and tells if a radv/bc250 site
 * line decided that result:
 * 6. A failure at an upstream site (the winsys refuses the allocation of the upload buffer) gives the end line with
 *    site_line=none and no site line.
 * 7. A BC-250 refusal gives the site line and the end line with site_line=written and the site.
 * 8. A BC-250 refusal at a site that used its line budget gives no site line and the end line with
 *    site_line=budget_used and the site.
 * 9. A recording that does not fail writes nothing.
 * 10. A reset starts a new recording: the refusal of the old recording is not named at the end of the new one.
 * 11. With no amdgpu-wddm log stream the end writes nothing and returns the result.
 * 12. A device that is not a BC-250 (another family) has no refusal lines, even with a log stream.
 * 13. The end lines with site_line=none stop after 16 lines and one line that says so; the end lines after a site
 *     refusal have their own budget.
 * A test executable keeps its stderr, and stderr is the stream of the amdgpu-wddm lines in such a process
 * (u_amdgpu_wddm_stdio.c), so the test points file descriptor 2 at a file and reads the file back.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "util/detect_os.h"
#if DETECT_OS_WINDOWS
#include <fcntl.h>
#include <io.h>
#include <sys/stat.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

#include "radv_bc250.h"
#include "radv_bc250_indirect.h"
#include "radv_cmd_buffer.h"
#include "radv_device.h"
#include "radv_entrypoints.h"
#include "radv_physical_device.h"
#include "sid.h"
#include "tools/radv_rmv.h"
#include "tools/radv_sqtt.h"

static unsigned checks, failures;

#define CHECK(cond)                                                                                                    \
   do {                                                                                                                \
      checks++;                                                                                                        \
      if (!(cond)) {                                                                                                   \
         failures++;                                                                                                   \
         fprintf(stderr, "FAIL %s:%u: %s\n", __func__, __LINE__, #cond);                                              \
      }                                                                                                                \
   } while (0)

/* The contract of the line (radv_bc250.h). */
#define SITE_LINES 16
#define TASK_SITE "radv_bc250_draw_task_indirect"
#define SPLIT_SITE "radv_bc250_draw_split_indirect"
#define DRAW_COUNT_REASON "draw count over maxDrawIndirectCount with no count buffer"
#define END_LINES 16

static const char capture_path[] = "radv_bc250_refusal_test.out";
static char captured[64 * 1024];
static int saved_stderr = -1;

static void
capture_begin(void)
{
   fflush(stderr);
#if DETECT_OS_WINDOWS
   saved_stderr = _dup(2);
   const int fd = _open(capture_path, _O_WRONLY | _O_CREAT | _O_TRUNC | _O_BINARY, _S_IREAD | _S_IWRITE);
   if (fd >= 0) {
      _dup2(fd, 2);
      _close(fd);
   }
#else
   saved_stderr = dup(2);
   const int fd = open(capture_path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
   if (fd >= 0) {
      dup2(fd, 2);
      close(fd);
   }
#endif
}

/* The text written to stderr since capture_begin, without carriage returns. */
static const char *
capture_end(void)
{
   fflush(stderr);
#if DETECT_OS_WINDOWS
   _dup2(saved_stderr, 2);
   _close(saved_stderr);
#else
   dup2(saved_stderr, 2);
   close(saved_stderr);
#endif
   saved_stderr = -1;
   size_t length = 0;
   FILE *file = fopen(capture_path, "rb");
   if (file) {
      length = fread(captured, 1, sizeof(captured) - 1, file);
      fclose(file);
   }
   size_t kept = 0;
   for (size_t i = 0; i < length; i++) {
      if (captured[i] != '\r')
         captured[kept++] = captured[i];
   }
   captured[kept] = '\0';
   remove(capture_path);
   return captured;
}

static unsigned
count_text(const char *text, const char *needle)
{
   unsigned count = 0;
   for (const char *at = strstr(text, needle); at; at = strstr(at + 1, needle))
      count++;
   return count;
}

static struct radv_physical_device *pdev;
static struct radv_device *device;

/* The winsys of the test devices. It refuses every allocation, which is the upstream failure of the test: an upload
 * buffer that cannot grow (radv_cmd_buffer_resize_linear_suballoc_buf). */
static enum radeon_bo_domain
fake_cs_domain(const struct radeon_winsys *ws)
{
   (void)ws;
   return RADEON_DOMAIN_GTT;
}

static VkResult
fake_buffer_create(struct radeon_winsys *ws, uint64_t size, unsigned alignment, enum radeon_bo_domain domain,
                   enum radeon_bo_flag flags, unsigned priority, uint64_t address, struct radv_image *image,
                   struct radeon_winsys_bo **out_bo)
{
   (void)ws;
   (void)size;
   (void)alignment;
   (void)domain;
   (void)flags;
   (void)priority;
   (void)address;
   (void)image;
   *out_bo = NULL;
   return VK_ERROR_OUT_OF_DEVICE_MEMORY;
}

static struct radeon_winsys refusing_ws = {
   .buffer_create = fake_buffer_create,
   .cs_domain = fake_cs_domain,
};

/* A command buffer of a device in the recording state, as far as a refusal site, an upload allocation and
 * radv_EndCommandBuffer read it. */
static struct radv_cmd_buffer *
fake_cmd_buffer_of(struct radv_device *dev)
{
   struct radv_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   cmd->vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   cmd->vk.base.device = &dev->vk;
   cmd->vk.state = MESA_VK_COMMAND_BUFFER_STATE_RECORDING;
   return cmd;
}

static struct radv_cmd_buffer *
fake_cmd_buffer(void)
{
   return fake_cmd_buffer_of(device);
}

/* An upstream site fails the recording: the upload buffer cannot grow, because the winsys refuses the allocation. */
static void
fail_upstream(struct radv_cmd_buffer *cmd)
{
   uint64_t va = 0;
   void *ptr = NULL;
   CHECK(!radv_cmd_buffer_upload_alloc(cmd, 64, 64, &va, &ptr));
   CHECK(cmd->vk.record_result == VK_ERROR_OUT_OF_DEVICE_MEMORY);
}

/* vkEndCommandBuffer of the recording. The command buffer goes to the sparse queue first: radv_EndCommandBuffer then
 * has no command stream to finalize, and returns the result of the recording as it does on every queue. */
static VkResult
end_recording(struct radv_cmd_buffer *cmd)
{
   cmd->qf = RADV_QUEUE_SPARSE;
   return radv_EndCommandBuffer(radv_cmd_buffer_to_handle(cmd));
}

/* The end line of a recording (radv_bc250.h). site is NULL for site_line=none. */
static const char *
end_line(const struct radv_cmd_buffer *cmd, VkResult result, const char *site_line, const char *site)
{
   static char line[512];
   if (site) {
      snprintf(line, sizeof(line), "radv/bc250: command buffer %p end: result=%d site_line=%s site=%s\n",
               (const void *)&cmd->vk, (int)result, site_line, site);
   } else {
      snprintf(line, sizeof(line), "radv/bc250: command buffer %p end: result=%d site_line=none\n",
               (const void *)&cmd->vk, (int)result);
   }
   return line;
}

static void
refuse_task(struct radv_cmd_buffer *cmd)
{
   radv_bc250_draw_task_indirect(cmd, 0, RADV_BC250_MAX_DRAW_INDIRECT_COUNT + 1, 16, 0);
}

static void
refuse_split(struct radv_cmd_buffer *cmd)
{
   radv_bc250_draw_split_indirect(cmd, 0, RADV_BC250_MAX_DRAW_INDIRECT_COUNT + 1, 16, 0);
}

static void
test_first_refusal_line(void)
{
   struct radv_cmd_buffer *cmd = fake_cmd_buffer();
   capture_begin();
   refuse_task(cmd);
   refuse_task(cmd);
   const char *text = capture_end();
   CHECK(cmd->vk.record_result == RADV_BC250_CMD_REFUSED);
   char expected[512];
   snprintf(expected, sizeof(expected), "radv/bc250: command buffer %p refused: site=%s reason=%s result=%d\n",
            (void *)&cmd->vk, TASK_SITE, DRAW_COUNT_REASON, (int)RADV_BC250_CMD_REFUSED);
   CHECK(count_text(text, expected) == 1);
   CHECK(count_text(text, "radv/bc250: ") == 1);
   if (count_text(text, expected) != 1)
      fprintf(stderr, "expected: %sgot: %s\n", expected, text);
   free(cmd);
}

static void
test_site_budget(void)
{
   /* test_first_refusal_line used one line of this site. */
   capture_begin();
   for (unsigned i = 0; i < SITE_LINES + 1; i++) {
      struct radv_cmd_buffer *cmd = fake_cmd_buffer();
      refuse_task(cmd);
      CHECK(cmd->vk.record_result == RADV_BC250_CMD_REFUSED);
      free(cmd);
   }
   const char *text = capture_end();
   CHECK(count_text(text, " refused: site=" TASK_SITE " reason=" DRAW_COUNT_REASON " result=") == SITE_LINES - 1);
   CHECK(count_text(text, "radv/bc250: site=" TASK_SITE " wrote 16 refusal lines; later refusals there are not "
                          "written\n") == 1);
   CHECK(count_text(text, "radv/bc250: ") == SITE_LINES);
}

static void
test_other_site(void)
{
   struct radv_cmd_buffer *cmd = fake_cmd_buffer();
   capture_begin();
   refuse_split(cmd);
   const char *text = capture_end();
   CHECK(cmd->vk.record_result == RADV_BC250_CMD_REFUSED);
   CHECK(count_text(text, " refused: site=" SPLIT_SITE " reason=" DRAW_COUNT_REASON " result=") == 1);
   free(cmd);
}

static void
test_no_stream(void)
{
   device->bc250_env.refusal_lines = false;
   struct radv_cmd_buffer *cmd = fake_cmd_buffer();
   capture_begin();
   refuse_split(cmd);
   const char *text = capture_end();
   CHECK(cmd->vk.record_result == RADV_BC250_CMD_REFUSED);
   CHECK(count_text(text, "radv/bc250: ") == 0);
   device->bc250_env.refusal_lines = true;
   free(cmd);
}

static void
test_end_upstream(void)
{
   struct radv_cmd_buffer *cmd = fake_cmd_buffer();
   capture_begin();
   fail_upstream(cmd);
   const VkResult result = end_recording(cmd);
   const char *text = capture_end();
   CHECK(result == VK_ERROR_OUT_OF_DEVICE_MEMORY);
   CHECK(count_text(text, end_line(cmd, result, NULL, NULL)) == 1);
   CHECK(count_text(text, " refused: site=") == 0);
   CHECK(count_text(text, "radv/bc250: ") == 1);
   free(cmd);
}

static void
test_end_site_line(void)
{
   struct radv_cmd_buffer *cmd = fake_cmd_buffer();
   capture_begin();
   refuse_split(cmd);
   const VkResult result = end_recording(cmd);
   const char *text = capture_end();
   CHECK(result == RADV_BC250_CMD_REFUSED);
   CHECK(count_text(text, " refused: site=" SPLIT_SITE " reason=" DRAW_COUNT_REASON " result=") == 1);
   CHECK(count_text(text, end_line(cmd, result, "written", SPLIT_SITE)) == 1);
   CHECK(count_text(text, "radv/bc250: ") == 2);
   free(cmd);
}

static void
test_end_site_budget_used(void)
{
   /* test_site_budget used the line budget of this site. */
   struct radv_cmd_buffer *cmd = fake_cmd_buffer();
   capture_begin();
   refuse_task(cmd);
   const VkResult result = end_recording(cmd);
   const char *text = capture_end();
   CHECK(result == RADV_BC250_CMD_REFUSED);
   CHECK(count_text(text, " refused: site=") == 0);
   CHECK(count_text(text, end_line(cmd, result, "budget_used", TASK_SITE)) == 1);
   CHECK(count_text(text, "radv/bc250: ") == 1);
   free(cmd);
}

static void
test_end_success(void)
{
   struct radv_cmd_buffer *cmd = fake_cmd_buffer();
   capture_begin();
   const VkResult result = end_recording(cmd);
   const char *text = capture_end();
   CHECK(result == VK_SUCCESS);
   CHECK(count_text(text, "radv/bc250: ") == 0);
   free(cmd);
}

static void
test_end_reset(void)
{
   struct radv_cmd_buffer *cmd = fake_cmd_buffer();
   refuse_split(cmd);
   /* vkResetCommandBuffer, then the next recording (vkBeginCommandBuffer sets the recording state). */
   cmd->qf = RADV_QUEUE_SPARSE;
   radv_cmd_buffer_ops.reset(&cmd->vk, 0);
   CHECK(cmd->vk.record_result == VK_SUCCESS);
   cmd->vk.state = MESA_VK_COMMAND_BUFFER_STATE_RECORDING;
   capture_begin();
   fail_upstream(cmd);
   const VkResult result = end_recording(cmd);
   const char *text = capture_end();
   CHECK(result == VK_ERROR_OUT_OF_DEVICE_MEMORY);
   CHECK(count_text(text, end_line(cmd, result, NULL, NULL)) == 1);
   CHECK(count_text(text, "radv/bc250: ") == 1);
   free(cmd);
}

static void
test_end_no_stream(void)
{
   device->bc250_env.refusal_lines = false;
   struct radv_cmd_buffer *upstream = fake_cmd_buffer(), *site = fake_cmd_buffer();
   capture_begin();
   fail_upstream(upstream);
   const VkResult upstream_result = end_recording(upstream);
   refuse_split(site);
   const VkResult site_result = end_recording(site);
   const char *text = capture_end();
   CHECK(upstream_result == VK_ERROR_OUT_OF_DEVICE_MEMORY);
   CHECK(site_result == RADV_BC250_CMD_REFUSED);
   CHECK(count_text(text, "radv/bc250: ") == 0);
   device->bc250_env.refusal_lines = true;
   free(upstream);
   free(site);
}

static void
test_other_device(void)
{
   struct radv_physical_device *other_pdev = calloc(1, sizeof(*other_pdev));
   struct radv_device *other = calloc(1, sizeof(*other));
   other_pdev->info.family = CHIP_NAVI21;
   other_pdev->info.smem_cache_line_size = 64;
   other->vk.physical = &other_pdev->vk;
   other->ws = &refusing_ws;
   radv_bc250_device_env_init(other, other_pdev);
   /* The process has a log stream (main checks it), but the device is not a BC-250. */
   CHECK(!other->bc250_env.refusal_lines);
   struct radv_cmd_buffer *cmd = fake_cmd_buffer_of(other);
   capture_begin();
   fail_upstream(cmd);
   const VkResult result = end_recording(cmd);
   const char *text = capture_end();
   CHECK(result == VK_ERROR_OUT_OF_DEVICE_MEMORY);
   CHECK(count_text(text, "radv/bc250: ") == 0);
   free(cmd);
   free(other);
   free(other_pdev);
}

static void
test_end_budget(void)
{
   /* test_end_upstream and test_end_reset wrote 2 end lines with site_line=none. */
   const unsigned used = 2, calls = END_LINES - used + 2;
   capture_begin();
   for (unsigned i = 0; i < calls; i++) {
      struct radv_cmd_buffer *cmd = fake_cmd_buffer();
      fail_upstream(cmd);
      CHECK(end_recording(cmd) == VK_ERROR_OUT_OF_DEVICE_MEMORY);
      free(cmd);
   }
   /* The end lines after a site refusal have their own budget. */
   struct radv_cmd_buffer *site = fake_cmd_buffer();
   refuse_split(site);
   const VkResult site_result = end_recording(site);
   const char *text = capture_end();
   CHECK(count_text(text, " end: result=-2 site_line=none\n") == END_LINES - used);
   CHECK(count_text(text, "radv/bc250: end lines with site_line=none: 16 written; later ones are not written\n") == 1);
   CHECK(count_text(text, end_line(site, site_result, "written", SPLIT_SITE)) == 1);
   CHECK(count_text(text, "radv/bc250: ") == END_LINES - used + 1 + 2);
   free(site);
}

static void
test_hotpath_wrappers(void)
{
   struct radv_cmd_buffer *cmd = fake_cmd_buffer();
   uint32_t dummy_word = 0;
   unsigned eval_count = 0;
   struct radv_dispatch_info dispatch_info;
   struct radv_barrier_data barrier_data;
   struct radeon_winsys_bo dummy_bo;

   memset(&dispatch_info, 0, sizeof(dispatch_info));
   memset(&barrier_data, 0, sizeof(barrier_data));
   memset(&dummy_bo, 0, sizeof(dummy_bo));

   /* Idle RADV-2 wrappers are safe no-ops and leave state untouched. */
   radv_bc250_split_batch_close(cmd);
   radv_bc250_idx_batch_close(cmd, false);
   radv_bc250_idx_restore(cmd);
   radv_bc250_idx_storage_reset(cmd, false);
   radv_bc250_task_tails_free(cmd);
   CHECK(cmd->bc250_split_batch == NULL && cmd->bc250_idx_batch == NULL && cmd->bc250_idx_restore == NULL);

   /* Active RADV-2 wrappers dispatch to _slow and clear the active fields. */
   cmd->bc250_split_batch = &dummy_word;
   cmd->bc250_split_batch_va = 0x1000u;
   cmd->bc250_split_batch_used = 3u;
   radv_bc250_split_batch_close(cmd);
   CHECK(cmd->bc250_split_batch == NULL && cmd->bc250_split_batch_va == 0 && cmd->bc250_split_batch_used == 0);

   cmd->bc250_idx_batch_upload_bytes = 256u;
   radv_bc250_idx_storage_reset(cmd, false);
   CHECK(cmd->bc250_idx_batch_upload_bytes == 0);

   cmd->bc250_idx_dbg_pool = &dummy_word;
   radv_bc250_task_tails_free(cmd);
   CHECK(cmd->bc250_idx_dbg_pool == NULL);

   /* RADV-3: disabled chain_trace short-circuits radv_bc250_chain_event without evaluating args. */
   device->bc250_env.chain_trace = false;
   CHECK(!radv_bc250_chain_enabled(device));
   CHECK(radv_bc250_chain_event(device, "TEST_EVENT", "n=%u", ++eval_count) == 0);
   CHECK(eval_count == 0);

   /* RADV-4: task_witness_after_submit skips _slow when carried_witness=false and pending=0. */
   p_atomic_set(&device->bc250_task_witness_pending, 0u);
   radv_bc250_task_witness_after_submit(device, false);
   CHECK(p_atomic_read(&device->bc250_task_witness_pending) == 0u);

   /* SQTT fast-check wrappers: when sqtt.bo is NULL, begin clears hash and others skip _slow. */
   device->sqtt.bo = NULL;
   cmd->sqtt_gfx_api_hash = 0x12345678ull;
   cmd->state.in_barrier = false;
   cmd->state.pending_sqtt_barrier_end = false;
   radv_describe_begin_cmd_buffer(cmd);
   CHECK(cmd->sqtt_gfx_api_hash == 0);
   radv_describe_dispatch(cmd, &dispatch_info);
   radv_describe_barrier_start(cmd, RGP_BARRIER_UNKNOWN_REASON);
   radv_describe_layout_transition(cmd, &barrier_data);
   radv_describe_barrier_end(cmd);
   CHECK(!cmd->state.pending_sqtt_barrier_end);
   radv_describe_barrier_end_delayed(cmd);
   radv_describe_end_cmd_buffer(cmd);

   /* RMV fast-check wrappers: when memory_trace_data.is_enabled is false, all skip _slow cleanly. */
   device->vk.memory_trace_data.is_enabled = false;
   radv_rmv_log_bo_allocate(device, &dummy_bo, false);
   radv_rmv_log_bo_destroy(device, &dummy_bo);
   radv_rmv_log_submit(device, AMD_IP_GFX);
   radv_rmv_log_resource_destroy(device, 0x1234u);
   radv_rmv_log_command_buffer_bo_create(device, &dummy_bo, 64, 0, 0);
   radv_rmv_log_command_buffer_bo_destroy(device, &dummy_bo);

   free(cmd);
}

static unsigned cond_merge_calls;
static uint32_t cond_merge_main_cdw;

static void
cond_cs_grow(struct ac_cmdbuf *cs, size_t min_size)
{
   (void)cs;
   (void)min_size;
}

static void
cond_cs_add_buffer(struct ac_cmdbuf *cs, struct radeon_winsys_bo *bo)
{
   (void)cs;
   (void)bo;
}

static void
cond_cs_merge_buffers(struct ac_cmdbuf *dst, struct ac_cmdbuf *src)
{
   (void)src;
   cond_merge_calls++;
   cond_merge_main_cdw = dst->cdw;
}

static int
cond_find_pkt3(const uint32_t *words, uint32_t ndw, uint32_t target_op)
{
   uint32_t i = 0;
   while (i < ndw) {
      const uint32_t hdr = words[i];
      if (PKT_TYPE_G(hdr) != 3u)
         return -1;
      const uint32_t pkt_len = PKT_COUNT_G(hdr) + 2u;
      if (i + pkt_len > ndw)
         return -1;
      if (PKT3_IT_OPCODE_G(hdr) == target_op)
         return (int)i;
      i += pkt_len;
   }
   return -1;
}

static void
check_begin_cond_render_closes_batches(enum amd_gfx_level gfx_level, enum radeon_family family,
                                       bool has_32bit_predication)
{
   struct radv_instance *local_inst = calloc(1, sizeof(*local_inst));
   struct radv_physical_device *local_pdev = calloc(1, sizeof(*local_pdev));
   struct radv_device *local_dev = calloc(1, sizeof(*local_dev));
   struct radeon_winsys local_ws;
   memset(&local_ws, 0, sizeof(local_ws));
   local_ws.cs_grow = cond_cs_grow;
   local_ws.cs_add_buffer = cond_cs_add_buffer;
   local_ws.cs_merge_buffers = cond_cs_merge_buffers;

   local_pdev->vk.instance = &local_inst->vk;
   local_pdev->ws = &local_ws;
   local_pdev->info.gfx_level = gfx_level;
   local_pdev->info.family = family;
   local_pdev->info.smem_cache_line_size = 64;
   local_pdev->info.has_32bit_predication = has_32bit_predication;
   local_pdev->info.ip[AMD_IP_GFX].ib_pad_dw_mask = 7;

   local_dev->vk.physical = &local_pdev->vk;
   local_dev->ws = &local_ws;

   struct radv_cmd_buffer *cmd = fake_cmd_buffer_of(local_dev);
   cmd->qf = RADV_QUEUE_GENERAL;

   uint32_t main_words[256];
   uint32_t side_words[256];
   uint32_t body_words[256];
   uint8_t upload_mem[256];
   memset(main_words, 0, sizeof(main_words));
   memset(side_words, 0, sizeof(side_words));
   memset(body_words, 0, sizeof(body_words));
   memset(upload_mem, 0, sizeof(upload_mem));

   struct ac_cmdbuf main_buf = {.buf = main_words, .cdw = 0, .max_dw = ARRAY_SIZE(main_words)};
   struct ac_cmdbuf side_buf = {.buf = side_words, .cdw = 0, .max_dw = ARRAY_SIZE(side_words)};
   struct radv_cmd_stream main_cs = {.b = &main_buf, .hw_ip = AMD_IP_GFX};
   struct radv_cmd_stream side_cs = {.b = &side_buf, .hw_ip = AMD_IP_GFX};
   cmd->cs = &main_cs;

   /* Seed main stream with a 2-dword NOP before cond render begins, and side stream with a marker NOP. */
   main_words[0] = PKT3(PKT3_NOP, 0, 0);
   main_words[1] = 0x11111111u;
   main_buf.cdw = 2;

   side_words[0] = PKT3(PKT3_NOP, 0, 0);
   side_words[1] = 0x22222222u;
   side_buf.cdw = 2;
   const uint32_t side_initial_cdw = side_buf.cdw;

   struct radeon_winsys_bo upload_bo;
   memset(&upload_bo, 0, sizeof(upload_bo));
   upload_bo.va = 0x50000000ull;
   cmd->linear_suballocators[RADV_SUBALLOCATOR_CPU_UPLOAD].bo = &upload_bo;
   cmd->linear_suballocators[RADV_SUBALLOCATOR_CPU_UPLOAD].cpu_map = upload_mem;
   cmd->linear_suballocators[RADV_SUBALLOCATOR_CPU_UPLOAD].offset = 0;
   cmd->linear_suballocators[RADV_SUBALLOCATOR_CPU_UPLOAD].size = sizeof(upload_mem);

   /* Open both a split batch and an index batch prior to radv_begin_conditional_rendering. */
   uint32_t split_list[4] = {1, 1, 1, 0};
   uint32_t size_word = S_3F3_IB_SIZE(ARRAY_SIZE(body_words));
   uint32_t setup_list[4] = {1, 0, 0, 0};

   cmd->bc250_split_batch = split_list;
   cmd->bc250_split_batch_va = 0x60000000ull;
   cmd->bc250_split_batch_used = 1u;

   cmd->bc250_idx_batch = &side_cs;
   cmd->bc250_idx_batch_size = &size_word;
   cmd->bc250_idx_batch_body = body_words;
   cmd->bc250_idx_batch_buf = side_words;
   cmd->bc250_idx_batch_capacity = ARRAY_SIZE(body_words);
   cmd->bc250_idx_setup_list = setup_list;
   cmd->bc250_idx_setup_list_va = 0x61000000ull;
   cmd->bc250_idx_batch_stored = true;

   cond_merge_calls = 0;
   cond_merge_main_cdw = UINT32_MAX;

   radv_begin_conditional_rendering(cmd, 0x70000000ull, true, false);

   CHECK(cmd->vk.record_result == VK_SUCCESS);
   CHECK(cmd->state.cond_render.enabled);

   /* Both open batches MUST be closed before SET_PREDICATION is emitted. */
   CHECK(cmd->bc250_split_batch == NULL && cmd->bc250_split_batch_va == 0 && cmd->bc250_split_batch_used == 0);
   CHECK(cmd->bc250_idx_batch == NULL && cmd->bc250_idx_batch_size == NULL && cmd->bc250_idx_setup_list == NULL);
   CHECK(cond_merge_calls == 1u);
   CHECK(side_buf.cdw > side_initial_cdw);
   CHECK(body_words[0] == side_words[0] && body_words[1] == side_words[1]);
   const uint32_t expected_exec_dw = align(side_buf.cdw, local_pdev->info.ip[AMD_IP_GFX].ib_pad_dw_mask + 1u);
   CHECK(G_3F3_IB_SIZE(size_word) == expected_exec_dw);

   const int pred_pos = cond_find_pkt3(main_words, main_buf.cdw, PKT3_SET_PREDICATION);
   CHECK(pred_pos >= 0);
   if (pred_pos >= 0)
      CHECK(cond_merge_main_cdw <= (uint32_t)pred_pos);
   if (!has_32bit_predication) {
      const int copy_pos = cond_find_pkt3(main_words, main_buf.cdw, PKT3_COPY_DATA);
      CHECK(copy_pos >= 0 && copy_pos < pred_pos);
      if (copy_pos >= 0)
         CHECK(cond_merge_main_cdw <= (uint32_t)copy_pos);
   }

   free(cmd);
   free(local_dev);
   free(local_pdev);
   free(local_inst);
}

static void
test_begin_conditional_rendering_closes_batches(void)
{
   check_begin_cond_render_closes_batches(GFX10, CHIP_GFX1013, false);
   check_begin_cond_render_closes_batches(GFX11, CHIP_PHOENIX, true);
}

int
main(void)
{
   pdev = calloc(1, sizeof(*pdev));
   device = calloc(1, sizeof(*device));
   pdev->info.family = CHIP_GFX1013;
   pdev->info.smem_cache_line_size = 64;
   device->vk.physical = &pdev->vk;
   device->ws = &refusing_ws;
   radv_bc250_device_env_init(device, pdev);
   /* A test executable keeps its stderr as the stream of the amdgpu-wddm lines. */
   CHECK(device->bc250_env.refusal_lines);

   test_first_refusal_line();
   test_site_budget();
   test_other_site();
   test_no_stream();
   test_end_upstream();
   test_end_site_line();
   test_end_site_budget_used();
   test_end_success();
   test_end_reset();
   test_end_no_stream();
   test_other_device();
   test_end_budget();
   test_hotpath_wrappers();
   test_begin_conditional_rendering_closes_batches();

   if (failures) {
      fprintf(stderr, "radv_bc250_refusal_test: %u/%u checks failed\n", failures, checks);
      return 1;
   }
   printf("radv_bc250_refusal_test: %u checks passed\n", checks);
   return 0;
}
