/* SPDX-License-Identifier: MIT */
#include "bc250_nir_interpreter.h"
#include "tests/nir_test.h"
#include "nir/radv_nir_sw_vrs_tier2.h"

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
} // namespace
