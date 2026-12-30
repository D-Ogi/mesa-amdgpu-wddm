/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
 *
 * BD-200 host check of VK_SYNC_WAIT_PENDING on the WDDM monitored fence
 * (vk_wddm2_monitored_fence.c). run_wddm_fence_pending.py builds one
 * translation unit from this file, the production functions of the CPU wait
 * and an inert kernel boundary, and runs it with real host threads.
 *
 * A wait for pending is a wait for the submission of a signal, not for its
 * completion (vk_sync.h, VK_SYNC_FEATURE_TIMELINE). The submit thread and the
 * zero-timeout check of vk_queue_submit use it. The code before BD-200 waited
 * for the fence value, that is for the GPU, and Quake II RTX lost 11 % in the
 * on-demand submit mode (revert 3b660ba0).
 *
 * In this model the GPU never completes anything: the fence values stay where
 * a case puts them. A signal handed to the kernel is a call of
 * vk_wddm2_monitored_fence_note_submitted (the winsys) or of the production
 * CPU signal.
 *
 * Negative control: --baseline 3b660ba0 builds the same cases against the
 * fence source before the change. Its wait ignores the flag, so the pending
 * cases fail and the runner returns 1.
 */

static uint64_t
now_ms(void)
{
   return os_time_get_nano() / 1000000ull;
}

struct waiter {
   struct vk_device *device;
   struct vk_sync_wait waits[2];
   uint32_t count;
   enum vk_sync_wait_flags flags;
   uint64_t abs_timeout_ns;
   volatile LONG done;
   VkResult result;
   uint64_t end_ms;
};

static int
waiter_main(void *arg)
{
   struct waiter *w = arg;
   w->result = vk_wddm2_monitored_fence_wait_many(w->device, w->count, w->waits, w->flags, w->abs_timeout_ns);
   w->end_ms = now_ms();
   InterlockedExchange(&w->done, 1);
   return 0;
}

static bool
wait_done(struct waiter *w, unsigned ms)
{
   /* Sleep(1) can take a whole timer tick (15.6 ms): count time, not calls. */
   const uint64_t end = now_ms() + ms;
   do {
      if (InterlockedCompareExchange(&w->done, 0, 0))
         return true;
      Sleep(1);
   } while (now_ms() < end);
   return InterlockedCompareExchange(&w->done, 0, 0) != 0;
}

/* A wait that a case could not end (the baseline ignores the flag) ends at
 * completion, so the case can join its thread. */
static void
release(struct waiter *w)
{
   if (wait_done(w, 1))
      return;
   host_lost = false;
   for (uint32_t i = 0; i < w->count; i++)
      p_atomic_set(container_of(w->waits[i].sync, struct vk_wddm2_monitored_fence, base)->value_map,
                   w->waits[i].wait_value);
   wait_done(w, 4000);
}

static void
start(thrd_t *t, struct waiter *w)
{
   CHECK(thrd_create(t, waiter_main, w) == thrd_success);
}

static void
test_zero_timeout(void)
{
   group = "zero-timeout";
   reset_mock();
   struct mock_fence *f = new_fence(0, 0);
   struct vk_sync_wait w = {&f->fence.base, 0, 5};

   vk_wddm2_monitored_fence_note_submitted(&f->fence, 5);
   CHECK(vk_wddm2_monitored_fence_wait_many(&device, 1, &w, VK_SYNC_WAIT_PENDING, 0) == VK_SUCCESS);
   CHECK(vk_wddm2_monitored_fence_wait_many(&device, 1, &w, VK_SYNC_WAIT_COMPLETE, 0) == VK_TIMEOUT);
   CHECK(kernel_waits == 0);

   w.wait_value = 6;
   CHECK(vk_wddm2_monitored_fence_wait_many(&device, 1, &w, VK_SYNC_WAIT_PENDING, 0) == VK_TIMEOUT);
   CHECK(kernel_waits == 0);

   /* A completed value is also pending. */
   *f->fence.value_map = 6;
   CHECK(vk_wddm2_monitored_fence_wait_many(&device, 1, &w, VK_SYNC_WAIT_PENDING, 0) == VK_SUCCESS);
}

static void
test_cpu_signal_is_pending(void)
{
   group = "cpu-signal";
   reset_mock();
   struct mock_fence *f = new_fence(0, 0);
   struct vk_sync_wait w = {&f->fence.base, 0, 3};

   CHECK(vk_wddm2_monitored_fence_signal(&device, &f->fence.base, 3) == VK_SUCCESS);
   /* The kernel mock keeps the CPU signal queued, as behind a GPU wait. */
   CHECK(*f->fence.value_map == 0);
   CHECK(vk_wddm2_monitored_fence_wait_many(&device, 1, &w, VK_SYNC_WAIT_PENDING, 0) == VK_SUCCESS);
}

static void
test_max_kept(void)
{
   group = "max";
   reset_mock();
   struct mock_fence *f = new_fence(0, 0);
   vk_wddm2_monitored_fence_note_submitted(&f->fence, 7);
   vk_wddm2_monitored_fence_note_submitted(&f->fence, 5);
   struct vk_sync_wait w = {&f->fence.base, 0, 7};
   CHECK(vk_wddm2_monitored_fence_wait_many(&device, 1, &w, VK_SYNC_WAIT_PENDING, 0) == VK_SUCCESS);
}

/* A blocked wait for pending ends at the submission, while the GPU has done nothing. */
static void
test_blocking_wake(void)
{
   group = "blocking-wake";
   reset_mock();
   struct mock_fence *a = new_fence(0, 0), *b = new_fence(0, 0);
   struct waiter w = {&device, {{&a->fence.base, 0, 5}}, 1, VK_SYNC_WAIT_PENDING, UINT64_MAX};
   thrd_t t;
   start(&t, &w);
   Sleep(50);
   CHECK(!InterlockedCompareExchange(&w.done, 0, 0));

   /* A submission for another fence wakes the wait but does not end it. */
   vk_wddm2_monitored_fence_note_submitted(&b->fence, 9);
   Sleep(50);
   CHECK(!InterlockedCompareExchange(&w.done, 0, 0));

   const uint64_t submit_ms = now_ms();
   vk_wddm2_monitored_fence_note_submitted(&a->fence, 5);
   CHECK(wait_done(&w, 2000));
   CHECK(w.result == VK_SUCCESS);
   CHECK(w.end_ms - submit_ms < 200);
   CHECK(*a->fence.value_map == 0);
   release(&w);
   thrd_join(t, NULL);
}

static void
test_wait_any(void)
{
   group = "wait-any";
   reset_mock();
   struct mock_fence *a = new_fence(0, 0), *b = new_fence(0, 0);
   struct waiter w = {&device, {{&a->fence.base, 0, 4}, {&b->fence.base, 0, 4}}, 2,
                      VK_SYNC_WAIT_PENDING | VK_SYNC_WAIT_ANY, UINT64_MAX};
   thrd_t t;
   start(&t, &w);
   Sleep(30);
   vk_wddm2_monitored_fence_note_submitted(&b->fence, 4);
   CHECK(wait_done(&w, 2000));
   CHECK(w.result == VK_SUCCESS);
   release(&w);
   thrd_join(t, NULL);

   /* Without ANY both have to be pending. */
   struct vk_sync_wait both[2] = {{&a->fence.base, 0, 4}, {&b->fence.base, 0, 4}};
   CHECK(vk_wddm2_monitored_fence_wait_many(&device, 2, both, VK_SYNC_WAIT_PENDING, 0) == VK_TIMEOUT);
   vk_wddm2_monitored_fence_note_submitted(&a->fence, 4);
   CHECK(vk_wddm2_monitored_fence_wait_many(&device, 2, both, VK_SYNC_WAIT_PENDING, 0) == VK_SUCCESS);
}

static void
test_deadline(void)
{
   group = "deadline";
   reset_mock();
   struct mock_fence *f = new_fence(0, 0);
   struct vk_sync_wait w = {&f->fence.base, 0, 2};
   const uint64_t begin = now_ms();
   VkResult r = vk_wddm2_monitored_fence_wait_many(&device, 1, &w, VK_SYNC_WAIT_PENDING,
                                                   os_time_get_nano() + 100000000ull);
   const uint64_t took = now_ms() - begin;
   CHECK(r == VK_TIMEOUT);
   CHECK(took >= 90 && took < 1000);
}

/* A payload that another process can signal: this process cannot see that
 * submission, so the wait is for completion, as before. */
static void
test_shared_waits_for_completion(void)
{
   group = "shared";
   reset_mock();
   struct mock_fence *f = new_fence(VK_SYNC_IS_SHAREABLE, 0);
   struct vk_sync_wait w = {&f->fence.base, 0, 5};
   vk_wddm2_monitored_fence_note_submitted(&f->fence, 5);
   CHECK(vk_wddm2_monitored_fence_wait_many(&device, 1, &w, VK_SYNC_WAIT_PENDING, 0) == VK_TIMEOUT);
   CHECK(vk_wddm2_monitored_fence_wait_many(&device, 1, &w, VK_SYNC_WAIT_PENDING,
                                            os_time_get_nano() + 30000000ull) == VK_TIMEOUT);
   CHECK(kernel_waits == 1);
   *f->fence.value_map = 5;
   CHECK(vk_wddm2_monitored_fence_wait_many(&device, 1, &w, VK_SYNC_WAIT_PENDING, 0) == VK_SUCCESS);

   struct mock_fence *g = new_fence(0, 1 /* imported */);
   struct vk_sync_wait wg = {&g->fence.base, 0, 5};
   vk_wddm2_monitored_fence_note_submitted(&g->fence, 5);
   CHECK(vk_wddm2_monitored_fence_wait_many(&device, 1, &wg, VK_SYNC_WAIT_PENDING, 0) == VK_TIMEOUT);
}

/* BD-179 holds for the pending wait too: after each slice the wait reads the
 * execution state of the device. The kernel device is used here, because on a
 * hosted device the fence poll itself already asks the host. */
static void
test_lost_in_slice(void)
{
   group = "lost-slice";
   reset_mock();
   vk_wddm2_monitored_fence_wait_slice_ns = 20000000ull;
   struct mock_fence *f = new_fence(0, 0);
   struct waiter w = {&kdevice, {{&f->fence.base, 0, 5}}, 1, VK_SYNC_WAIT_PENDING, UINT64_MAX};
   thrd_t t;
   start(&t, &w);
   Sleep(60);
   CHECK(!InterlockedCompareExchange(&w.done, 0, 0));
   host_lost = true;
   CHECK(wait_done(&w, 2000));
   CHECK(w.result == VK_ERROR_DEVICE_LOST);
   release(&w);
   thrd_join(t, NULL);
   vk_wddm2_monitored_fence_wait_slice_ns = 1000000000ull;
}

struct traffic {
   struct vk_wddm2_monitored_fence *fence;
   volatile LONG stop;
};

static int
traffic_main(void *arg)
{
   struct traffic *t = arg;
   for (uint64_t v = 1; !InterlockedCompareExchange(&t->stop, 0, 0); v++) {
      vk_wddm2_monitored_fence_note_submitted(t->fence, v);
      Sleep(2);
   }
   return 0;
}

/* Submissions to other fences wake the wait more often than once per slice.
 * The liveness check still runs once per slice. */
static void
test_lost_with_traffic(void)
{
   group = "lost-traffic";
   reset_mock();
   vk_wddm2_monitored_fence_wait_slice_ns = 20000000ull;
   struct mock_fence *f = new_fence(0, 0), *other = new_fence(0, 0);
   struct traffic tr = {&other->fence, 0};
   thrd_t tt, t;
   CHECK(thrd_create(&tt, traffic_main, &tr) == thrd_success);
   struct waiter w = {&kdevice, {{&f->fence.base, 0, 5}}, 1, VK_SYNC_WAIT_PENDING, UINT64_MAX};
   start(&t, &w);
   Sleep(60);
   CHECK(!InterlockedCompareExchange(&w.done, 0, 0));
   host_lost = true;
   CHECK(wait_done(&w, 2000));
   CHECK(w.result == VK_ERROR_DEVICE_LOST);
   release(&w);
   thrd_join(t, NULL);
   InterlockedExchange(&tr.stop, 1);
   thrd_join(tt, NULL);
   vk_wddm2_monitored_fence_wait_slice_ns = 1000000000ull;
}

#ifdef HAVE_FENCE_MOVE
/* A move carries the submitted value with the payload. */
static void
test_move_carries_pending(void)
{
   group = "move";
   reset_mock();
   struct mock_fence *a = new_fence(0, 0), *b = new_fence(0, 0);
   vk_wddm2_monitored_fence_note_submitted(&a->fence, 6);
   CHECK(vk_wddm2_monitored_fence_move(&device, &b->fence.base, &a->fence.base) == VK_SUCCESS);
   struct vk_sync_wait wa = {&a->fence.base, 0, 6}, wb = {&b->fence.base, 0, 6};
   CHECK(vk_wddm2_monitored_fence_wait_many(&device, 1, &wb, VK_SYNC_WAIT_PENDING, 0) == VK_SUCCESS);
   CHECK(vk_wddm2_monitored_fence_wait_many(&device, 1, &wa, VK_SYNC_WAIT_PENDING, 0) == VK_TIMEOUT);
}
#endif

struct dekker_stress {
   struct mock_fence *fence;
   uint64_t rounds;
   volatile LONG failed;
};

static int
dekker_signaler(void *arg)
{
   struct dekker_stress *s = arg;
   for (uint64_t r = 1; r <= s->rounds; r++) {
      /* Alternate immediate and slightly delayed signals to hit both the
       * pre-lock waiter-registration window and the sleeping cnd_timedwait window. */
      if ((r & 7u) == 0)
         Sleep(0);
      vk_wddm2_monitored_fence_note_submitted(&s->fence->fence, r);
   }
   return 0;
}

/* Wave 4B: Dekker ordering between vk_wddm2_pending_waiters and submitted
 * value publication must never lose a wakeup across rapid signal/wait races. */
static void
test_pending_waiters_dekker_stress(void)
{
   group = "dekker-stress";
   reset_mock();
   struct mock_fence *f = new_fence(0, 0);
   /* Zero-waiter fast path: 1000 note_submitted calls with 0 waiters must stay lock-free and clean. */
   for (uint64_t i = 1; i <= 1000; i++)
      vk_wddm2_monitored_fence_note_submitted(&f->fence, i);

   struct mock_fence *g = new_fence(0, 0);
   struct dekker_stress st = {g, 300, 0};
   thrd_t sig;
   CHECK(thrd_create(&sig, dekker_signaler, &st) == thrd_success);
   for (uint64_t r = 1; r <= st.rounds; r++) {
      struct vk_sync_wait w = {&g->fence.base, 0, r};
      const VkResult res = vk_wddm2_monitored_fence_wait_many(
         &device, 1, &w, VK_SYNC_WAIT_PENDING, os_time_get_nano() + 2000000000ull);
      if (res != VK_SUCCESS) {
         InterlockedIncrement(&st.failed);
         break;
      }
   }
   thrd_join(sig, NULL);
   CHECK(st.failed == 0);
}

/* Wave 4B: non-blocking fence poll uses BC250_HOST_STATUS_FAST, catches
 * UINT64_MAX immediately with BC250_HOST_REPORT_LOST, and sees sticky loss. */
static void
test_fast_status_query(void)
{
   group = "fast-status";
   reset_mock();
   struct mock_fence *f = new_fence(0, 0);
   *f->fence.value_map = 10;
   struct vk_sync_wait w = {&f->fence.base, 0, 10};
   CHECK(vk_wddm2_monitored_fence_wait_many(&device, 1, &w, VK_SYNC_WAIT_COMPLETE, 0) == VK_SUCCESS);
#ifdef BC250_HOST_STATUS_QUERY_STYPE
   CHECK(host_status_fast_calls > 0 && host_status_full_calls == 0);
#endif
   /* UINT64_MAX in fence page reports device lost immediately. */
   *f->fence.value_map = UINT64_MAX;
   CHECK(vk_wddm2_monitored_fence_wait_many(&device, 1, &w, VK_SYNC_WAIT_COMPLETE, 0) == VK_ERROR_DEVICE_LOST);
   CHECK(host_reported_lost > 0);
   /* Sticky host_lost fails fast check even on normal fence value. */
   reset_mock();
   struct mock_fence *g = new_fence(0, 0);
   *g->fence.value_map = 5;
   host_lost = true;
   struct vk_sync_wait wg = {&g->fence.base, 0, 5};
   CHECK(vk_wddm2_monitored_fence_wait_many(&device, 1, &wg, VK_SYNC_WAIT_COMPLETE, 0) == VK_ERROR_DEVICE_LOST);
}

struct delayed_signal {
   struct mock_fence *fence;
   uint64_t value;
   unsigned sleep_ms;
   bool mark_lost;
};

static int
delayed_signal_main(void *arg)
{
   struct delayed_signal *ds = arg;
   if (ds->sleep_ms)
      Sleep(ds->sleep_ms);
   if (ds->mark_lost)
      host_lost = true;
   p_atomic_set(ds->fence->fence.value_map, ds->value);
   return 0;
}

/* Wave 1 perf + audit fixes:
 * - Sub-8us user-mode spin completes with kernel_waits == 0.
 * - UINT64_MAX during initial poll or spin/poll TOCTOU triggers device-status check.
 * - TDR/page-fault wake with val == wait_value (< UINT64_MAX) still checks device status.
 * - Post-wake verifies WAIT_ALL vs WAIT_ANY and re-arms on early/spurious wake.
 * - VK_TIMEOUT is not clobbered by a non-device-removed GetDeviceState NTSTATUS failure.
 */
static void
test_spin_and_wake_semantics(void)
{
   group = "spin-and-wake";

   /* 1. Deterministic spin-loop completion: fence reaches target on 2nd os_time_get_nano()
    * (inside the 8 us spin loop) -> VK_SUCCESS with kernel_waits == 0. */
   reset_mock();
   struct mock_fence *f_spin = new_fence(0, 0);
   os_time_hook_addr = f_spin->fence.value_map;
   os_time_hook_value = 5;
   os_time_hook_countdown = 2;
   struct vk_sync_wait w_spin = {&f_spin->fence.base, 0, 5};
   CHECK(vk_wddm2_monitored_fence_wait_many(&kdevice, 1, &w_spin, VK_SYNC_WAIT_COMPLETE,
                                            os_time_get_nano() + 2000000000ull) == VK_SUCCESS);
   CHECK(kernel_waits == 0);
   CHECK(check_device_status_calls == 0);

   /* 2. UINT64_MAX during initial poll on kernel device: must check device status and report lost. */
   reset_mock();
   struct mock_fence *f_init_max = new_fence(0, 0);
   *f_init_max->fence.value_map = UINT64_MAX;
   host_lost = true;
   struct vk_sync_wait w_init_max = {&f_init_max->fence.base, 0, 5};
   CHECK(vk_wddm2_monitored_fence_wait_many(&kdevice, 1, &w_init_max, VK_SYNC_WAIT_COMPLETE,
                                            0) == VK_ERROR_DEVICE_LOST);
   CHECK(kernel_waits == 0);
   CHECK(check_device_status_calls > 0);

   /* 3. UINT64_MAX during spin on 1 of 2 WAIT_ALL fences on kernel device (spin/poll TOCTOU):
    * must detect saw_max, check device status, and return VK_ERROR_DEVICE_LOST without kernel wait. */
   reset_mock();
   struct mock_fence *f_s1 = new_fence(0, 0), *f_s2 = new_fence(0, 0);
   os_time_hook_addr = f_s1->fence.value_map;
   os_time_hook_value = UINT64_MAX;
   os_time_hook_lost_flag = &host_lost;
   os_time_hook_countdown = 2;
   struct vk_sync_wait w_sall[2] = {{&f_s1->fence.base, 0, 5}, {&f_s2->fence.base, 0, 5}};
   CHECK(vk_wddm2_monitored_fence_wait_many(&kdevice, 2, w_sall, VK_SYNC_WAIT_COMPLETE,
                                            os_time_get_nano() + 2000000000ull) == VK_ERROR_DEVICE_LOST);
   CHECK(kernel_waits == 0);
   CHECK(check_device_status_calls > 0);

   /* 4. TDR wake where VidSch completes fence to wait_value (< UINT64_MAX) while device is lost:
    * must unconditionally call vk_wddm2_check_device_status and return VK_ERROR_DEVICE_LOST. */
   reset_mock();
   struct mock_fence *f_tdr = new_fence(0, 0);
   struct delayed_signal ds_tdr = {f_tdr, 5, 10, true};
   thrd_t t;
   CHECK(thrd_create(&t, delayed_signal_main, &ds_tdr) == thrd_success);
   struct vk_sync_wait w_tdr = {&f_tdr->fence.base, 0, 5};
   CHECK(vk_wddm2_monitored_fence_wait_many(&kdevice, 1, &w_tdr, VK_SYNC_WAIT_COMPLETE,
                                            os_time_get_nano() + 2000000000ull) == VK_ERROR_DEVICE_LOST);
   thrd_join(t, NULL);
   CHECK(kernel_waits == 1);
   CHECK(check_device_status_calls > 0);

   /* 5. Post-wake WAIT_ALL vs WAIT_ANY verification: early/spurious wake when only 1 of 2 fences
    * is ready must NOT succeed for WAIT_ALL; it must re-arm and wait for fence 2. */
   reset_mock();
   struct mock_fence *f_a = new_fence(0, 0), *f_b = new_fence(0, 0);
   *f_a->fence.value_map = 5;
   mock_spurious_wakes = 1;
   struct delayed_signal ds_b = {f_b, 5, 15, false};
   CHECK(thrd_create(&t, delayed_signal_main, &ds_b) == thrd_success);
   struct vk_sync_wait w_both[2] = {{&f_a->fence.base, 0, 5}, {&f_b->fence.base, 0, 5}};
   CHECK(vk_wddm2_monitored_fence_wait_many(&kdevice, 2, w_both, VK_SYNC_WAIT_COMPLETE,
                                            os_time_get_nano() + 2000000000ull) == VK_SUCCESS);
   thrd_join(t, NULL);
   CHECK(kernel_waits == 2); /* initial wait + re-arm after early wake */
   CHECK(*f_b->fence.value_map == 5);

   /* WAIT_ANY succeeds when 1 of 2 fences completes on wake. */
   reset_mock();
   struct mock_fence *f_any1 = new_fence(0, 0), *f_any2 = new_fence(0, 0);
   struct delayed_signal ds_any2 = {f_any2, 5, 10, false};
   CHECK(thrd_create(&t, delayed_signal_main, &ds_any2) == thrd_success);
   struct vk_sync_wait w_any[2] = {{&f_any1->fence.base, 0, 5}, {&f_any2->fence.base, 0, 5}};
   CHECK(vk_wddm2_monitored_fence_wait_many(&kdevice, 2, w_any, VK_SYNC_WAIT_COMPLETE | VK_SYNC_WAIT_ANY,
                                            os_time_get_nano() + 2000000000ull) == VK_SUCCESS);
   thrd_join(t, NULL);
   CHECK(*f_any1->fence.value_map == 0 && *f_any2->fence.value_map == 5);
   CHECK(check_device_status_calls > 0);

   /* 6. Timeout after re-arm on spurious wake (WAIT_ALL with only 1 of 2 fences ready):
    * must close/recreate async_event, re-arm WaitForSynchronizationObjectFromCpu, and
    * return VK_TIMEOUT when the deadline expires (also tests backoff after >= 4 rearms). */
   reset_mock();
   struct mock_fence *f_r1 = new_fence(0, 0), *f_r2 = new_fence(0, 0);
   *f_r1->fence.value_map = 5;
   mock_spurious_wakes = 5;
   struct vk_sync_wait w_rearm_to[2] = {{&f_r1->fence.base, 0, 5}, {&f_r2->fence.base, 0, 5}};
   CHECK(vk_wddm2_monitored_fence_wait_many(&kdevice, 2, w_rearm_to, VK_SYNC_WAIT_COMPLETE,
                                            os_time_get_nano() + 25000000ull) == VK_TIMEOUT);
   CHECK(kernel_waits >= 2);

   /* 7. Timeout with non-device-removed GetDeviceState NTSTATUS failure:
    * must return VK_TIMEOUT (NOT VK_ERROR_UNKNOWN, NOT VK_ERROR_DEVICE_LOST). */
   reset_mock();
   vk_wddm2_monitored_fence_wait_slice_ns = 5000000ull;
   mock_get_device_state_status = STATUS_NOT_IMPLEMENTED;
   struct mock_fence *f_to = new_fence(0, 0);
   struct vk_sync_wait w_to = {&f_to->fence.base, 0, 5};
   CHECK(vk_wddm2_monitored_fence_wait_many(&kdevice, 1, &w_to, VK_SYNC_WAIT_COMPLETE,
                                            os_time_get_nano() + 15000000ull) == VK_TIMEOUT);
   CHECK(kernel_waits == 1);
   CHECK(check_device_status_calls == 0);
   vk_wddm2_monitored_fence_wait_slice_ns = 1000000000ull;
}

int
main(void)
{
   setvbuf(stdout, NULL, _IONBF, 0);
   test_zero_timeout();
   test_cpu_signal_is_pending();
   test_max_kept();
   test_blocking_wake();
   test_wait_any();
   test_deadline();
   test_shared_waits_for_completion();
   test_lost_in_slice();
   test_lost_with_traffic();
#ifdef HAVE_FENCE_MOVE
   test_move_carries_pending();
#endif
   test_pending_waiters_dekker_stress();
   test_fast_status_query();
   test_spin_and_wake_semantics();
   printf("%ld checks, %ld failures\n", (long)checks, (long)failures);
   return failures != 0;
}
