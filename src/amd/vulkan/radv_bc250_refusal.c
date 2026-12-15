/* SPDX-License-Identifier: MIT */
/* The amdgpu-wddm lines of a failed recording on a BC-250 device (radv_bc250.h): the line of a command buffer refusal
 * on a BC-250 route (radv_bc250_cmd_refuse), and the end line of a recording that failed (radv_EndCommandBuffer). Out
 * of line, so that a site that refuses keeps only the branch on radv_bc250_device_env::refusal_lines and the call. */
#include "radv_bc250.h"

#include "util/amdgpu_wddm_stdio.h"
#include "util/u_atomic.h"
#include "radv_cmd_buffer.h"

void
radv_bc250_refusal_note(struct radv_cmd_buffer *cmd_buffer, uint32_t *site_lines, VkResult result, const char *site,
                        const char *reason)
{
   /* The first refusal of a recording decides what vkEndCommandBuffer returns. A later one (a site that refuses each
    * draw or each bind of the recording) adds nothing, and must not use up the lines of its site. */
   if (cmd_buffer->vk.record_result != VK_SUCCESS)
      return;
   const uint32_t line = p_atomic_inc_return(site_lines);
   cmd_buffer->bc250_refusal_site = site;
   cmd_buffer->bc250_refusal_line_written = line <= RADV_BC250_REFUSAL_LINES;
   if (line <= RADV_BC250_REFUSAL_LINES) {
      amdgpu_wddm_log("radv/bc250: command buffer %p refused: site=%s reason=%s result=%d\n",
                      (const void *)&cmd_buffer->vk, site, reason, (int)result);
   } else if (line == RADV_BC250_REFUSAL_LINES + 1) {
      amdgpu_wddm_log("radv/bc250: site=%s wrote %u refusal lines; later refusals there are not written\n", site,
                      (unsigned)RADV_BC250_REFUSAL_LINES);
   }
}

void
radv_bc250_end_note(const struct radv_cmd_buffer *cmd_buffer, VkResult result)
{
   /* Two budgets: many refusals at BC-250 sites must not hide a failure at an upstream site, or the reverse. */
   static uint32_t site_end_lines, none_end_lines;
   const char *site = cmd_buffer->bc250_refusal_site;
   const uint32_t line = p_atomic_inc_return(site ? &site_end_lines : &none_end_lines);
   if (line <= RADV_BC250_REFUSAL_LINES) {
      if (site) {
         amdgpu_wddm_log("radv/bc250: command buffer %p end: result=%d site_line=%s site=%s\n",
                         (const void *)&cmd_buffer->vk, (int)result,
                         cmd_buffer->bc250_refusal_line_written ? "written" : "budget_used", site);
      } else {
         amdgpu_wddm_log("radv/bc250: command buffer %p end: result=%d site_line=none\n",
                         (const void *)&cmd_buffer->vk, (int)result);
      }
   } else if (line == RADV_BC250_REFUSAL_LINES + 1) {
      amdgpu_wddm_log("radv/bc250: end lines %s: %u written; later ones are not written\n",
                      site ? "after a site refusal" : "with site_line=none", (unsigned)RADV_BC250_REFUSAL_LINES);
   }
}
