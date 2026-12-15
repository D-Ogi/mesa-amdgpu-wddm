/* SPDX-License-Identifier: MIT */
/* The amdgpu-wddm line of a command buffer refusal on a BC-250 route (radv_bc250.h, radv_bc250_cmd_refuse). Out of
 * line, so that a site that refuses keeps only the branch on radv_bc250_device_env::refusal_lines and the call. */
#include "radv_bc250.h"

#include "util/amdgpu_wddm_stdio.h"
#include "util/u_atomic.h"
#include "vk_command_buffer.h"

void
radv_bc250_refusal_note(const struct vk_command_buffer *cmd, uint32_t *site_lines, VkResult result, const char *site,
                        const char *reason)
{
   /* The first refusal of a recording decides what vkEndCommandBuffer returns. A later one (a site that refuses each
    * draw or each bind of the recording) adds nothing, and must not use up the lines of its site. */
   if (cmd->record_result != VK_SUCCESS)
      return;
   const uint32_t line = p_atomic_inc_return(site_lines);
   if (line <= RADV_BC250_REFUSAL_LINES) {
      amdgpu_wddm_log("radv/bc250: command buffer %p refused: site=%s reason=%s result=%d\n", (const void *)cmd, site,
                      reason, (int)result);
   } else if (line == RADV_BC250_REFUSAL_LINES + 1) {
      amdgpu_wddm_log("radv/bc250: site=%s wrote %u refusal lines; later refusals there are not written\n", site,
                      (unsigned)RADV_BC250_REFUSAL_LINES);
   }
}
