/**************************************************************************
 *
 * Copyright 2008 VMware, Inc.
 * All Rights Reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the
 * "Software"), to deal in the Software without restriction, including
 * without limitation the rights to use, copy, modify, merge, publish,
 * distribute, sub license, and/or sell copies of the Software, and to
 * permit persons to whom the Software is furnished to do so, subject to
 * the following conditions:
 *
 * The above copyright notice and this permission notice (including the
 * next paragraph) shall be included in all copies or substantial portions
 * of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
 * OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NON-INFRINGEMENT.
 * IN NO EVENT SHALL VMWARE AND/OR ITS SUPPLIERS BE LIABLE FOR
 * ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
 * TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
 * SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 *
 **************************************************************************/

#include "state_tracker/st_context.h"

#include <windows.h>

#include "glapi/glapi/glapi.h"
#include "util/u_debug.h"
#include "util/u_math.h"
#include "util/u_memory.h"
#include "util/u_driconf.h"
#include "util/driconf.h"
#include "pipe/p_screen.h"

#include "stw_device.h"
#include "stw_winsys.h"
#include "stw_pixelformat.h"
#include "stw_gdishim.h"
#include "gldrv.h"
#include "stw_tls.h"
#include "stw_framebuffer.h"
#include "stw_st.h"
#include "stw_context.h"
#include "hud/hud_context.h"


struct stw_device *stw_dev = NULL;


/** Get the refresh rate for the monitor, in Hz */
static int
get_refresh_rate(void)
{
#ifndef _GAMING_XBOX
   DEVMODE devModes = { .dmSize = sizeof(DEVMODE) };

   if (EnumDisplaySettings(NULL, ENUM_CURRENT_SETTINGS, &devModes)) {
      /* clamp the value, just in case we get garbage */
      return CLAMP(devModes.dmDisplayFrequency, 30, 120);
   }
   else {
      /* reasonable default */
      return 60;
   }
#else
   return 60;
#endif /* _GAMING_XBOX */
}

static void
stw_set_background_context(struct st_context *st, struct util_queue_monitoring *queue_info)
{
   struct stw_context *ctx = (struct stw_context *)st->frontend_context;

   if (ctx->hud)
      hud_add_queue_for_monitoring(ctx->hud, queue_info);
}

static bool
init_screen(const struct stw_winsys *stw_winsys, HDC hdc)
{
   struct pipe_screen *screen = stw_winsys->create_screen(hdc);
   if (!screen)
      return false;

   if (stw_winsys->get_adapter_luid)
      stw_winsys->get_adapter_luid(screen, hdc, &stw_dev->AdapterLuid);

   stw_dev->fscreen->screen = screen;
   stw_dev->screen = screen;
   stw_dev->zink = !memcmp(screen->get_name(screen), "zink", 4);

   stw_dev->max_2d_length = screen->caps.max_texture_2d_size;
   return true;
}

static const driOptionDescription gallium_driconf[] = {
   #include "pipe-loader/driinfo_gallium.h"

DRI_CONF_SECTION("WGL")
   DRI_CONF_WGL_FRAME_LATENCY(2)
   DRI_CONF_WGL_SWAP_INTERVAL(1)
   DRI_CONF_WGL_REQUIRE_GDI_COMPAT(false)
DRI_CONF_SECTION_END
};

static void
init_options()
{
   const char *driver_name = stw_dev->stw_winsys->get_name ? stw_dev->stw_winsys->get_name() : NULL;
   unsigned driver_count = 0;
   const driOptionDescription *driver_driconf =
      stw_dev->stw_winsys->get_driconf ? stw_dev->stw_winsys->get_driconf(&driver_count) : NULL;

   /* driver options come last so their defaults win, like in the pipe loader */
   if (driver_count) {
      unsigned count = ARRAY_SIZE(gallium_driconf) + driver_count;
      driOptionDescription *merged = malloc(count * sizeof(*merged));
      memcpy(merged, gallium_driconf, sizeof(gallium_driconf));
      memcpy(&merged[ARRAY_SIZE(gallium_driconf)], driver_driconf, driver_count * sizeof(*merged));
      driParseOptionInfo(&stw_dev->option_info, merged, count);
      free(merged);
   } else {
      driParseOptionInfo(&stw_dev->option_info, gallium_driconf, ARRAY_SIZE(gallium_driconf));
   }
   driParseConfigFiles(&stw_dev->option_cache, &stw_dev->option_info,
                       &(driConfigFileParseParams) {
                          .driverName = driver_name ? driver_name : "",
                       });
   
   u_driconf_fill_st_options(&stw_dev->st_options, &stw_dev->option_cache);

   stw_dev->swap_interval = driQueryOptioni(&stw_dev->option_cache, "wgl_swap_interval");
}

char *
stw_get_config_xml(void)
{
   return driGetOptionsXml(gallium_driconf, ARRAY_SIZE(gallium_driconf));
}

enum stw_lazy_state {
   STW_LAZY_UNINIT = 0,
   STW_LAZY_READY = 1,
   STW_LAZY_FAILED = 2,
   STW_LAZY_TERMINATED = 3,
};

static SRWLOCK stw_lazy_lock = SRWLOCK_INIT;
static volatile LONG stw_lazy_state = STW_LAZY_UNINIT;
static const struct stw_winsys *stw_registered_winsys = NULL;

void
stw_register_winsys(const struct stw_winsys *stw_winsys)
{
   AcquireSRWLockExclusive(&stw_lazy_lock);
   stw_registered_winsys = stw_winsys;
   if (stw_lazy_state == STW_LAZY_TERMINATED || stw_lazy_state == STW_LAZY_FAILED) {
      InterlockedExchange(&stw_lazy_state, STW_LAZY_UNINIT);
   }
   ReleaseSRWLockExclusive(&stw_lazy_lock);
}

bool
stw_ensure_init(void)
{
   LONG st = InterlockedCompareExchange(&stw_lazy_state, STW_LAZY_UNINIT, STW_LAZY_UNINIT);
   if (st == STW_LAZY_READY)
      return stw_dev != NULL;
   if (st == STW_LAZY_TERMINATED || st == STW_LAZY_FAILED)
      return false;

   AcquireSRWLockExclusive(&stw_lazy_lock);
   st = InterlockedCompareExchange(&stw_lazy_state, STW_LAZY_UNINIT, STW_LAZY_UNINIT);
   if (st == STW_LAZY_READY) {
      ReleaseSRWLockExclusive(&stw_lazy_lock);
      return stw_dev != NULL;
   }
   if (st == STW_LAZY_TERMINATED || st == STW_LAZY_FAILED) {
      ReleaseSRWLockExclusive(&stw_lazy_lock);
      return false;
   }
   if (stw_dev != NULL) {
      InterlockedExchange(&stw_lazy_state, STW_LAZY_READY);
      ReleaseSRWLockExclusive(&stw_lazy_lock);
      return true;
   }
   if (!stw_registered_winsys) {
      InterlockedExchange(&stw_lazy_state, STW_LAZY_FAILED);
      ReleaseSRWLockExclusive(&stw_lazy_lock);
      return false;
   }
   if (!stw_init(stw_registered_winsys)) {
      InterlockedExchange(&stw_lazy_state, STW_LAZY_FAILED);
      ReleaseSRWLockExclusive(&stw_lazy_lock);
      return false;
   }
   stw_init_thread();
   InterlockedExchange(&stw_lazy_state, STW_LAZY_READY);
   ReleaseSRWLockExclusive(&stw_lazy_lock);
   return true;
}

void
stw_on_thread_attach(void)
{
   if (InterlockedCompareExchange(&stw_lazy_state, STW_LAZY_UNINIT, STW_LAZY_UNINIT) == STW_LAZY_READY)
      stw_init_thread();
}

void
stw_on_thread_detach(void)
{
   if (InterlockedCompareExchange(&stw_lazy_state, STW_LAZY_UNINIT, STW_LAZY_UNINIT) == STW_LAZY_READY)
      stw_cleanup_thread();
}

void
stw_on_process_detach(bool process_terminating)
{
   if (process_terminating) {
      /* During ExitProcess other threads may have been terminated in place while
       * holding stw_lazy_lock; never block on the lock during process teardown. */
      InterlockedExchange(&stw_lazy_state, STW_LAZY_TERMINATED);
      InterlockedExchangePointer((PVOID volatile *)&stw_dev, NULL);
      return;
   }

   AcquireSRWLockExclusive(&stw_lazy_lock);
   LONG prev = InterlockedExchange(&stw_lazy_state, STW_LAZY_TERMINATED);
   ReleaseSRWLockExclusive(&stw_lazy_lock);

   if (prev != STW_LAZY_READY && stw_dev == NULL)
      return;

   stw_cleanup_thread();
   stw_cleanup();
}

bool
stw_init(const struct stw_winsys *stw_winsys)
{
   static struct stw_device stw_dev_storage;
   struct stw_device *dev = &stw_dev_storage;
   bool cs_initialized = false;

   if (debug_get_bool_option("WGL_DISABLE_ERROR_DIALOGS", false))
      debug_disable_win32_error_dialogs();

   assert(!stw_dev);

   if (!stw_tls_init())
      return false;

   memset(dev, 0, sizeof(*dev));

   dev->stw_winsys = stw_winsys;

   dev->fscreen = CALLOC_STRUCT(pipe_frontend_screen);
   if (!dev->fscreen)
      goto error1;

   /*
    * Force framebuffer validation on glViewport.
    *
    * Certain applications, like Rhinoceros 4, uses glReadPixels
    * exclusively (never uses SwapBuffers), so framebuffers never get
    * resized unless we check on glViewport.
    */
   dev->fscreen->broken_invalidate = true;
   dev->fscreen->set_background_context = stw_set_background_context;

   InitializeCriticalSection(&dev->screen_mutex);
   InitializeCriticalSection(&dev->ctx_mutex);
   InitializeCriticalSection(&dev->fb_mutex);
   cs_initialized = true;

   dev->ctx_table = handle_table_create();
   if (!dev->ctx_table) {
      goto error1;
   }

   dev->refresh_rate = get_refresh_rate();

   dev->initialized = true;

   /* Publish stw_dev only after all fields, critical sections, and tables are ready. */
   InterlockedExchangePointer((PVOID volatile *)&stw_dev, dev);

   return true;

error1:
   if (cs_initialized) {
      DeleteCriticalSection(&dev->fb_mutex);
      DeleteCriticalSection(&dev->ctx_mutex);
      DeleteCriticalSection(&dev->screen_mutex);
   }
   FREE(dev->fscreen);
   stw_tls_cleanup();

   return false;
}

bool
stw_init_screen(HDC hdc)
{
   if (!stw_ensure_init())
      return false;

   EnterCriticalSection(&stw_dev->screen_mutex);

   if (!stw_dev->screen_initialized) {
      stw_dev->screen_initialized = true;
      if (!init_screen(stw_dev->stw_winsys, hdc)) {
         LeaveCriticalSection(&stw_dev->screen_mutex);
         return false;
      }
      init_options();
      stw_pixelformat_init();
   }

   LeaveCriticalSection(&stw_dev->screen_mutex);
   return stw_dev->screen != NULL;
}

struct stw_device *
stw_get_device(void)
{
   return stw_dev;
}

bool
stw_init_thread(void)
{
   return stw_tls_init_thread();
}


void
stw_cleanup_thread(void)
{
   stw_tls_cleanup_thread();
}


void
stw_cleanup(void)
{
   DHGLRC dhglrc;

   debug_printf("%s\n", __func__);

   if (!stw_dev)
      return;

   /*
    * Abort cleanup if there are still active contexts. In some situations
    * this DLL may be unloaded before the DLL that is using GL contexts is.
    */
   stw_lock_contexts(stw_dev);
   dhglrc = handle_table_get_first_handle(stw_dev->ctx_table);
   stw_unlock_contexts(stw_dev);
   if (dhglrc) {
      debug_printf("%s: contexts still active -- cleanup aborted\n", __func__);
      stw_dev = NULL;
      return;
   }

   free(stw_dev->st_options.force_explicit_uniform_loc_zero);
   free(stw_dev->st_options.force_gl_vendor);
   free(stw_dev->st_options.force_gl_renderer);
   free(stw_dev->st_options.mesa_extension_override);
   driDestroyOptionCache(&stw_dev->option_cache);
   driDestroyOptionInfo(&stw_dev->option_info);

   handle_table_destroy(stw_dev->ctx_table);

   stw_framebuffer_cleanup();

   DeleteCriticalSection(&stw_dev->fb_mutex);
   DeleteCriticalSection(&stw_dev->ctx_mutex);
   DeleteCriticalSection(&stw_dev->screen_mutex);

   st_screen_destroy(stw_dev->fscreen);
   FREE(stw_dev->fscreen);

   if (stw_dev->screen)
      stw_dev->screen->destroy(stw_dev->screen);

   stw_tls_cleanup();

   util_dynarray_fini(&stw_dev->pixelformats);

   stw_dev = NULL;
}


void APIENTRY
DrvSetCallbackProcs(INT nProcs, PROC *pProcs)
{
   size_t size;

   if (!stw_ensure_init())
      return;

   if (nProcs <= 0 || pProcs == NULL)
      return;

   size = MIN2((size_t)nProcs * sizeof *pProcs, sizeof stw_dev->callbacks);
   memcpy(&stw_dev->callbacks, pProcs, size);

   return;
}


BOOL APIENTRY
DrvValidateVersion(ULONG ulVersion)
{
   /* ulVersion is the version reported by the KMD:
    * - via D3DKMTQueryAdapterInfo(KMTQAITYPE_UMOPENGLINFO) on WDDM,
    * - or ExtEscape on XPDM and can be used to ensure the KMD and OpenGL ICD
    *   versions match.
    *
    * We should get the expected version number from the winsys, but for now
    * ignore it.
    */
   (void)ulVersion;
   return true;
}
