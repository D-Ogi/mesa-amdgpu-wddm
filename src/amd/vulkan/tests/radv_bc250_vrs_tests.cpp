/* SPDX-License-Identifier: MIT */
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include "bc250_nir_interpreter.h"
#include "tests/nir_test.h"
#include "nir/radv_nir_sw_vrs_tier2.h"
#include "radv_bc250_vrs_route.h"

namespace {

/* Reference in linear dimensions. The two combiner inputs are ordered. */
struct rate {
   unsigned w, h, encoded;
};
constexpr rate rates[] = {{1, 1, 0}, {1, 2, 1}, {2, 1, 4}, {2, 2, 5}};

unsigned
linear(unsigned op, unsigned a, unsigned b)
{
   switch (op) {
   case 0: return a;
   case 1: return b;
   case 2: return a < b ? a : b;
   case 3: return a > b ? a : b;
   case 4: return a * b;
   default: throw std::runtime_error("invalid reference operation");
   }
}

class radv_bc250_vrs_test : public nir_test {
protected:
   radv_bc250_vrs_test() : nir_test("radv_bc250_vrs_test") {}

   nir_def *word(unsigned index)
   {
      return nir_load_push_constant(b, 1, 32, nir_imm_int(b, index * 4), .range = 24);
   }

   void result(unsigned slot, nir_def *value)
   {
      nir_store_output(b, value, nir_imm_int(b, 0), .base = (int)slot, .write_mask = 1);
   }

   void build()
   {
      nir_def *draw = radv_nir_bc250_vrs_input(b, word(0));
      nir_def *prim = radv_nir_bc250_vrs_input(b, word(1));
      nir_def *image = radv_nir_bc250_vrs_input(b, word(2));
      nir_def *op0 = word(3), *op1 = word(4);
      nir_def *fine = nir_ine_imm(b, word(5), 0);
      nir_def *mid = radv_nir_bc250_vrs_combine(b, op0, draw, prim);
      nir_def *combined = radv_nir_bc250_vrs_combine(b, op1, mid, image);
      result(0, mid);
      result(1, radv_nir_bc250_vrs_finish(b, combined, fine));

      /* Negative control. A premature clamp changes stage one only. */
      nir_def *early = radv_nir_bc250_vrs_finish(b, mid, nir_imm_bool(b, false));
      result(2, early);
      result(3, radv_nir_bc250_vrs_finish(b, radv_nir_bc250_vrs_combine(b, op1, early, image), fine));
      nir_validate_shader(b->shader, "software VRS combiner");
   }

   void run(bc250_dgc_nir_interpreter &vm, uint32_t draw, uint32_t prim, uint32_t image,
            uint32_t op0, uint32_t op1, bool force_fine)
   {
      uint32_t inputs[] = {draw, prim, image, op0, op1, force_fine};
      vm.push_constants.resize(sizeof(inputs));
      memcpy(vm.push_constants.data(), inputs, sizeof(inputs));
      vm.outputs.fill(UINT32_MAX);
      vm.run(b->shader, 0, 0);
   }
};

TEST_F(radv_bc250_vrs_test, both_stages)
{
   build();
   bc250_dgc_nir_interpreter vm(b->shader);
   unsigned cases = 0, bad_c = 0, bad_nir = 0;
   for (unsigned i = 0; i < 5; i++) {
      for (unsigned j = 0; j < 5; j++) {
         for (rate d : rates) {
            for (rate p : rates) {
               for (rate a : rates) {
                  SCOPED_TRACE(cases++);
                  const unsigned w = linear(i, d.w, p.w);
                  const unsigned h = linear(i, d.h, p.h);
                  const unsigned mid = (w == 4 ? 8 : w == 2 ? 4 : 0) + (h == 4 ? 2 : h == 2 ? 1 : 0);
                  const unsigned final = (linear(j, w, a.w) > 1 ? 4 : 0) + (linear(j, h, a.h) > 1 ? 1 : 0);

                  unsigned first = radv_bc250_vrs_combine(i, d.encoded, p.encoded);
                  unsigned second = radv_bc250_vrs_combine(j, first, a.encoded);
                  EXPECT_EQ(first, mid);
                  EXPECT_EQ(radv_bc250_vrs_finish(second, false), final);
                  unsigned early = radv_bc250_vrs_finish(first, false);
                  bad_c += early != mid;
                  EXPECT_EQ(radv_bc250_vrs_finish(radv_bc250_vrs_combine(j, early, a.encoded), false), final);

                  run(vm, d.encoded, p.encoded, a.encoded, i, j, false);
                  EXPECT_EQ(vm.outputs[0], mid);
                  EXPECT_EQ(vm.outputs[4], final);
                  bad_nir += vm.outputs[8] != mid;
                  EXPECT_EQ(vm.outputs[12], final);
               }
            }
         }
      }
   }
   EXPECT_EQ(cases, 1600u);
   EXPECT_EQ(bad_c, 140u);
   EXPECT_EQ(bad_nir, 140u);
}

TEST_F(radv_bc250_vrs_test, reserved_rates_and_forced_fine)
{
   build();
   bc250_dgc_nir_interpreter vm(b->shader);
   for (unsigned byte : {3u, 12u, 15u, 255u}) {
      EXPECT_EQ(radv_bc250_vrs_input(byte), 0u);
      run(vm, 5, byte, byte, 1, 1, false);
      EXPECT_EQ(vm.outputs[0], 0u);
      EXPECT_EQ(vm.outputs[4], 0u);
   }
   EXPECT_EQ(radv_bc250_vrs_finish(5, true), 0u);
   run(vm, 5, 5, 5, 4, 4, true);
   EXPECT_EQ(vm.outputs[0], 10u);
   EXPECT_EQ(vm.outputs[4], 0u);
}

TEST_F(radv_bc250_vrs_test, activation_bound)
{
   unsigned cases = 0, coarse = 0, initially_fine = 0, unnecessary = 0;
   for (rate d : rates) {
      for (unsigned i = 0; i < 5; i++) {
         for (unsigned j = 0; j < 5; j++) {
            for (unsigned sources = 0; sources < 4; sources++) {
               const bool prim = sources & 1;
               const bool image = sources & 2;
               bool required = false;
               for (rate p : rates) {
                  for (rate a : rates) {
                     unsigned w = linear(i, d.w, prim ? p.w : 1);
                     unsigned h = linear(i, d.h, prim ? p.h : 1);
                     required |= linear(j, w, image ? a.w : 1) > 1 || linear(j, h, image ? a.h : 1) > 1;
                  }
               }

               SCOPED_TRACE(cases);
               EXPECT_EQ(radv_bc250_vrs_may_be_coarse(d.encoded, i, j, prim, image, false), required);
               EXPECT_FALSE(radv_bc250_vrs_may_be_coarse(d.encoded, i, j, prim, image, true));
               cases++;
               coarse += required;
               /* Negative controls. Draw size alone misses coarse primitives or
                * tiles. Source presence alone misses the effect of the operations.
                */
               initially_fine += required && !d.encoded;
               unnecessary += !required && (prim || image);
            }
         }
      }
   }
   EXPECT_EQ(cases, 400u);
   EXPECT_EQ(coarse, 255u);
   EXPECT_EQ(initially_fine, 45u);
   EXPECT_EQ(unnecessary, 72u);
}

TEST(radv_bc250_vrs_route_test, dedicated_packed_and_unresolved)
{
   unsigned cases = 0, pairs = 0, old_errors = 0;
   EXPECT_EQ(radv_rate_select(false, 32, 32, nullptr, 0), RADV_RATE_NONE);
   EXPECT_EQ(radv_rate_select(true, 31, 31, nullptr, 0), RADV_RATE_DEDICATED);
   EXPECT_EQ(radv_rate_select(true, 32, 32, nullptr, 0), RADV_RATE_UNRESOLVED);

   for (unsigned s = 0; s < 64; ++s) {
      for (unsigned w = 1; w <= 15; ++w) {
         for (unsigned r = 1; r <= 15; ++r) {
            struct radv_rate_channel c = {(uint8_t)s, (uint8_t)w, (uint8_t)r, true};
            const unsigned mask = 15u & ~w & ~r;
            const unsigned first = (mask & 1) ? 0 : (mask & 2) ? 1 : (mask & 4) ? 2 : 3;
            const unsigned expected = mask ? RADV_RATE_PACKED + s * 4 + first : RADV_RATE_UNRESOLVED;
            /* Priority 1: PACKED_FLAT32 whenever a flat32 spare channel exists (even < 32 PARAMs). */
            EXPECT_EQ(radv_rate_select(true, 32, 32, &c, 1), expected);
            EXPECT_EQ(radv_rate_select(true, 32, 31, &c, 1), expected);
            EXPECT_EQ(radv_rate_select(true, 31, 32, &c, 1), expected);
            EXPECT_EQ(radv_rate_select(true, 31, 31, &c, 1), mask ? expected : RADV_RATE_DEDICATED);
            EXPECT_EQ(radv_rate_select(false, 32, 32, &c, 1), RADV_RATE_NONE);
            /* Priority 2/3: non-flat32 falls back to DEDICATED (< 32) or UNRESOLVED (== 32). */
            c.flat32 = false;
            EXPECT_EQ(radv_rate_select(true, 31, 31, &c, 1), RADV_RATE_DEDICATED);
            EXPECT_EQ(radv_rate_select(true, 32, 32, &c, 1), RADV_RATE_UNRESOLVED);
            ++cases;
         }
      }
   }

   struct radv_rate_channel a[] = {{45, 7, 7, true}, {35, 1, 1, true}};
   struct radv_rate_channel b[] = {a[1], a[0]};
   EXPECT_EQ(radv_rate_select(true, 32, 32, a, 2), radv_rate_select(true, 32, 32, b, 2));
   EXPECT_EQ(radv_rate_select(true, 33, 32, a, 2), RADV_RATE_UNRESOLVED);
   EXPECT_EQ(cases, 64u * 15u * 15u);

   /* Model a shared fragment library linked across every ordered pair of routes. */
   for (unsigned i = 0; i < RADV_RATE_LIMIT; ++i) {
      for (unsigned j = 0; j < RADV_RATE_LIMIT; ++j) {
         unsigned table[RADV_RATE_LIMIT] = {0}, old = 0;
         const unsigned order[] = {i, j, i};
         for (unsigned k = 0; k < 3; ++k) {
            const unsigned slot = order[k], binary = slot + 1;
            if (!old)
               old = binary;
            old_errors += (old != binary);
            if (!table[slot])
               table[slot] = binary;
            EXPECT_EQ(table[slot], binary);
         }
         ++pairs;
      }
   }
   EXPECT_EQ(old_errors, pairs - RADV_RATE_LIMIT);
}

namespace vrs_link_harness {

#define RADV_LINK_TEST_ACQUIRE(a) ((a)->load(std::memory_order_acquire))
#define RADV_LINK_TEST_RELEASE(a, b) ((a)->store(b, std::memory_order_release))
#undef likely
#define likely(x) (x)
#define radv_bc250_acquire_load(a) RADV_LINK_TEST_ACQUIRE(a)
#define radv_bc250_release_store(a, b) RADV_LINK_TEST_RELEASE(a, b)
#define simple_mtx_lock(a) ((a)->lock())
#define simple_mtx_unlock(a) ((a)->unlock())
#undef container_of
#define container_of(p, t, m) reinterpret_cast<t *>(p)

using blake3_hash = unsigned char[32];
struct vk_pipeline_cache {};
struct vk_pipeline_cache_object {
   std::atomic<int> refs{1};
};
struct vk_raw_data_cache_object {
   vk_pipeline_cache_object base;
   const void *data;
   size_t data_size;
};
struct radv_shader {
   vk_pipeline_cache_object base;
   blake3_hash hash{};
   uint16_t route = 0;
};
struct radv_bc250_sw_vrs_lazy {
   int stage_key = 0, layout = 0, gfx_state = 0;
   blake3_hash sw_vrs_fs_blake3{}, sw_vrs_nir_blake3{}, shader_blake3{};
   void *serialized_nir = nullptr;
   size_t serialized_nir_size = 0;
   vk_pipeline_cache_object *nir_cache_obj = nullptr;
   std::atomic<int> ready{0};
   std::mutex mtx;
   radv_shader *fs = nullptr;
};
struct radv_graphics_pipeline {
   radv_bc250_sw_vrs_lazy *bc250_sw_vrs_lazy;
   radv_shader *bc250_rate_fs = nullptr;
};
struct radv_device {
   struct {
      struct {
         bool sw_vrs_tier2 = true;
      } bc250x;
      bool cache_disabled = true;
   } compiler_info;
   vk_pipeline_cache *mem_cache = nullptr;
   int vk = 0;
};
struct radv_bc250_sw_vrs_compile_input {
   const void *serialized_nir;
   size_t serialized_nir_size;
   int stage_key, layout, gfx_state;
   uint16_t rate_route;
   blake3_hash shader_blake3{};
};
int vk_raw_data_cache_object_ops, radv_shader_ops;

vk_pipeline_cache_object *
vk_pipeline_cache_lookup_object(...)
{
   std::abort();
}

vk_pipeline_cache_object *
vk_pipeline_cache_create_and_insert_object(...)
{
   std::abort();
}

void
vk_pipeline_cache_object_unref(int *, vk_pipeline_cache_object *p)
{
   EXPECT_GT(p->refs.fetch_sub(1), 0);
}

std::atomic<unsigned> builds{0};
std::atomic<int> mock_compile_mode{0}; /* 0 = ok, 1 = benign decline, 2 = hard error */

radv_shader *
radv_create_bc250_sw_vrs_fs(radv_device *, const radv_bc250_sw_vrs_compile_input *in, bool *declined_benign)
{
   EXPECT_EQ(in->serialized_nir_size, 4u);
   EXPECT_EQ(std::memcmp(in->serialized_nir, "NIR", 4), 0);
   if (declined_benign)
      *declined_benign = false;
   ++builds;
   const int mode = mock_compile_mode.load();
   if (mode == 1) {
      if (declined_benign)
         *declined_benign = true;
      return nullptr;
   }
   if (mode == 2)
      return nullptr;
   auto *s = new radv_shader;
   s->route = in->rate_route;
   return s;
}

#include "radv_bc250_vrs_link.h"

#undef radv_bc250_acquire_load
#undef radv_bc250_release_store
#undef simple_mtx_lock
#undef simple_mtx_unlock

struct two_thread_gate {
   std::mutex mtx;
   std::condition_variable cv;
   int arrived = 0;
   void arrive_and_wait()
   {
      std::unique_lock<std::mutex> lock(mtx);
      if (++arrived == 2)
         cv.notify_all();
      else
         cv.wait(lock, [&] { return arrived == 2; });
   }
};

} // namespace vrs_link_harness

TEST(radv_bc250_vrs_link_test, two_thread_gpl_and_tier1_release)
{
   using namespace vrs_link_harness;
   unsigned count = 0;
   for (int cached = 0; cached < 2; ++cached) {
      for (int first = 0; first < 3; ++first) {
         for (uint16_t a : {(uint16_t)0, (uint16_t)1, (uint16_t)7}) {
            for (uint16_t b : {(uint16_t)0, (uint16_t)1, (uint16_t)9}) {
               radv_device dev{};
               radv_bc250_sw_vrs_lazy lib;
               vk_raw_data_cache_object obj{{}, "NIR", 4};
               if (cached) {
                  lib.nir_cache_obj = &obj.base;
               } else {
                  lib.serialized_nir = std::malloc(4);
                  std::memcpy(lib.serialized_nir, "NIR", 4);
                  lib.serialized_nir_size = 4;
               }
               radv_graphics_pipeline p[2] = {{&lib}, {&lib}};
               two_thread_gate gate;
               std::mutex order_mtx;
               std::condition_variable order_cv;
               bool done = false;

               auto link = [&](int i, uint16_t route) {
                  gate.arrive_and_wait();
                  if (first != 2 && first != i) {
                     std::unique_lock<std::mutex> lk(order_mtx);
                     order_cv.wait(lk, [&] { return done; });
                  }
                  EXPECT_TRUE(radv_bc250_link_vrs(&dev, &p[i], route));
                  for (int k = 0; k < 8; ++k) {
                     radv_shader *s = radv_graphics_pipeline_get_sw_vrs_fs(&dev, &p[i]);
                     ASSERT_NE(s, nullptr);
                     EXPECT_EQ(s->route, route);
                  }
                  if (first == i) {
                     {
                        std::lock_guard<std::mutex> lk(order_mtx);
                        done = true;
                     }
                     order_cv.notify_one();
                  }
               };

               builds = 0;
               std::thread t(link, 0, a), u(link, 1, b);
               t.join();
               u.join();

               EXPECT_EQ(builds.load(), (unsigned)(!!a + !!b + (!a || !b)));
               if (a && b)
                  EXPECT_EQ(lib.fs, nullptr);
               else {
                  ASSERT_NE(lib.fs, nullptr);
                  EXPECT_EQ(lib.fs->route, 0u);
               }
               if (cached)
                  EXPECT_EQ(obj.base.refs.load(), 1);
               else
                  EXPECT_NE(lib.serialized_nir, nullptr);
               EXPECT_FALSE(radv_bc250_link_vrs(&dev, &p[0], RADV_RATE_UNRESOLVED));

               delete p[0].bc250_rate_fs;
               delete p[1].bc250_rate_fs;
               delete lib.fs;
               std::free(lib.serialized_nir);
               ++count;
            }
         }
      }
   }
   EXPECT_EQ(count, 54u);

   /* Benign decline (!sw_vrs_progress) succeeds keeping fine 1x1 FS; hard errors fail closed. */
   {
      radv_device t2dev{};
      radv_bc250_sw_vrs_lazy t2lib;
      t2lib.serialized_nir = std::malloc(4);
      std::memcpy(t2lib.serialized_nir, "NIR", 4);
      t2lib.serialized_nir_size = 4;
      radv_graphics_pipeline tp{&t2lib};

      mock_compile_mode = 1;
      EXPECT_TRUE(radv_bc250_link_vrs(&t2dev, &tp, RADV_RATE_DEDICATED));
      EXPECT_EQ(tp.bc250_rate_fs, nullptr);

      mock_compile_mode = 2;
      EXPECT_FALSE(radv_bc250_link_vrs(&t2dev, &tp, RADV_RATE_DEDICATED));
      EXPECT_EQ(tp.bc250_rate_fs, nullptr);

      mock_compile_mode = 0;
      std::free(t2lib.serialized_nir);
   }

   /* Tier 1 releases retained NIR immediately and refuses non-zero routes. */
   radv_device dev{};
   dev.compiler_info.bc250x.sw_vrs_tier2 = false;
   radv_bc250_sw_vrs_lazy lib;
   lib.serialized_nir = std::malloc(4);
   std::memcpy(lib.serialized_nir, "NIR", 4);
   lib.serialized_nir_size = 4;
   radv_graphics_pipeline p{&lib};
   EXPECT_FALSE(radv_bc250_link_vrs(&dev, &p, RADV_RATE_DEDICATED));
   EXPECT_NE(radv_graphics_pipeline_get_sw_vrs_fs(&dev, &p), nullptr);
   EXPECT_EQ(lib.serialized_nir, nullptr);
   EXPECT_EQ(lib.serialized_nir_size, 0u);
   delete lib.fs;
}
} // namespace
