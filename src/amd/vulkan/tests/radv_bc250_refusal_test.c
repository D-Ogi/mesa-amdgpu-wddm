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
#include "radv_physical_device.h"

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

/* A command buffer in the recording state, as far as a refusal site reads it. */
static struct radv_cmd_buffer *
fake_cmd_buffer(void)
{
   struct radv_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   cmd->vk.base.device = &device->vk;
   return cmd;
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

int
main(void)
{
   pdev = calloc(1, sizeof(*pdev));
   device = calloc(1, sizeof(*device));
   device->vk.physical = &pdev->vk;
   radv_bc250_device_env_init(device, pdev);
   /* A test executable keeps its stderr as the stream of the amdgpu-wddm lines. */
   CHECK(device->bc250_env.refusal_lines);

   test_first_refusal_line();
   test_site_budget();
   test_other_site();
   test_no_stream();

   if (failures) {
      fprintf(stderr, "radv_bc250_refusal_test: %u/%u checks failed\n", failures, checks);
      return 1;
   }
   printf("radv_bc250_refusal_test: %u checks passed\n", checks);
   return 0;
}
