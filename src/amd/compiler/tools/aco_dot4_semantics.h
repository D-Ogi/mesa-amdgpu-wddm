/* Copyright (c) 2026 D-Ogi
 * SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
 * Included directly by the offline tool. Exercise the *lowered* DAG with
 * runtime operands. Folding a constant dot in the input would miss the path.
 */
#pragma once

static int64_t
signed32(uint32_t x)
{
   return int64_t(x) - ((x & 0x80000000u) ? (INT64_C(1) << 32) : 0);
}

static uint32_t
dot_reference(DotKind kind, bool sat, uint32_t x, uint32_t y, uint32_t acc)
{
   int64_t sum = kind == DotKind::udot ? int64_t(acc) : signed32(acc);
   for (unsigned i = 0; i < 32; i += 8) {
      int a = (x >> i) & 255, b = (y >> i) & 255;
      if (kind != DotKind::udot && a >= 128)
         a -= 256;
      if (kind == DotKind::sdot && b >= 128)
         b -= 256;
      sum += a * b;
   }
   if (sat) {
      const int64_t lo = kind == DotKind::udot ? 0 : INT32_MIN;
      const int64_t hi = kind == DotKind::udot ? int64_t(UINT32_MAX) : INT32_MAX;
      sum = std::min(hi, std::max(lo, sum));
   }
   return uint32_t(sum);
}

/* Interpret a straight-line scalar shader. Only loads tagged with our three
 * distinct base addresses supply inputs. Optimization may reorder or remove
 * any of them. Reject poison, unexpected IR or missing outputs.
 */
struct DotEvaluation {
   struct Step {
      nir_op op;
      unsigned width, dst;
      unsigned inputs[NIR_ALU_MAX_INPUTS];
   };
   std::vector<Step> steps;
   std::vector<nir_const_value> slots;
   std::vector<std::pair<unsigned, unsigned>> loads;
   unsigned stores[4] = {};
   unsigned outputs = 0;

   bool init(nir_shader* shader, unsigned n)
   {
      check_nir(shader);
      nir_function_impl* impl = nir_shader_get_entrypoint(shader);
      nir_index_ssa_defs(impl);
      slots.resize(impl->ssa_alloc);
      unsigned mask = 0;
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            nir_def* def = nir_instr_def(instr);
            if (def && def->num_components != 1)
               return false;
            if (instr->type == nir_instr_type_load_const) {
               slots[def->index] = nir_instr_as_load_const(instr)->value[0];
            } else if (instr->type == nir_instr_type_intrinsic) {
               auto* in = nir_instr_as_intrinsic(instr);
               if (in->intrinsic == nir_intrinsic_load_global_amd && nir_src_is_const(in->src[0])) {
                  uint64_t base = nir_src_as_uint(in->src[0]);
                  if (base < 256 || base > 768 || base % 256 || !nir_src_is_const(in->src[1]) ||
                      nir_src_as_uint(in->src[1]) || nir_intrinsic_base(in))
                     return false;
                  loads.emplace_back(def->index, unsigned(base / 256 - 1));
               } else if (in->intrinsic == nir_intrinsic_store_global_amd && nir_src_is_const(in->src[1])) {
                  uint64_t base = nir_src_as_uint(in->src[1]);
                  if (base < 1024 || base >= 1024 + n * 256 || base % 256 ||
                      !nir_src_is_const(in->src[2]) || nir_src_as_uint(in->src[2]) ||
                      nir_intrinsic_base(in))
                     return false;
                  unsigned dest = (base - 1024) / 256;
                  if (mask & (1u << dest))
                     return false;
                  stores[dest] = in->src[0].ssa->index;
                  mask |= 1u << dest;
               } else {
                  return false;
               }
            } else if (instr->type == nir_instr_type_alu) {
               nir_alu_instr* alu = nir_instr_as_alu(instr);
               auto& info = nir_op_infos[alu->op];
               unsigned width = nir_alu_type_get_type_size(info.output_type) ? 0 : def->bit_size;
               Step step = {};
               step.op = alu->op;
               step.dst = def->index;
               for (unsigned k = 0; k < info.num_inputs; ++k) {
                  if (alu->src[k].swizzle[0] || nir_ssa_alu_instr_src_components(alu, k) != 1)
                     return false;
                  step.inputs[k] = alu->src[k].src.ssa->index;
                  if (!width && !nir_alu_type_get_type_size(info.input_types[k]))
                     width = alu->src[k].src.ssa->bit_size;
               }
               step.width = width ? width : 32;
               steps.push_back(step);
            } else {
               return false;
            }
         }
      }
      outputs = n;
      return !steps.empty() && !loads.empty() && mask == (1u << n) - 1;
   }

   bool eval(uint32_t x, uint32_t y, uint32_t acc)
   {
      uint32_t args[] = {x, y, acc};
      for (auto load : loads)
         slots[load.first] = nir_const_value_for_raw_uint(args[load.second], 32);
      for (const Step& st : steps) {
         nir_const_value* src[NIR_ALU_MAX_INPUTS] = {};
         for (unsigned i = 0; i < nir_op_infos[st.op].num_inputs; ++i)
            src[i] = &slots[st.inputs[i]];
         uint16_t poison = 0;
         nir_eval_const_opcode(st.op, &slots[st.dst], &poison, 1, st.width, src, 0);
         if (poison) {
            fprintf(stderr, "poison: %s\n", nir_op_infos[st.op].name);
            return false;
         }
      }
      return true;
   }
};

static int
check_math(Target& t)
{
   uint32_t rng = 0x2501013;
   auto random_word = [&]() {
      rng ^= rng << 13;
      rng ^= rng >> 17;
      rng ^= rng << 5;
      return rng;
   };
   const uint32_t edge[] = {0, 1, 0xffffffff, 0x80808080, 0x7f7f7f7f, 0x80ff017f, 0x00ff807f,
                            0x7fffffff, 0x80000000, 0x7ffeffff, 0x7fff0000, 0x8000fdff,
                            0x8000fe00, 0x8001fdff, 0x8001fe00, 0x7ffe05fb, 0x7ffe05fc,
                            0xfffc07fb, 0xfffc07fc};
   uint64_t checked = 0;
   unsigned graphs = 0;
   for (DotKind kind : {DotKind::sdot, DotKind::udot, DotKind::sudot}) {
      for (bool sat : {false, true}) {
         for (unsigned variant = 0; variant < 4; ++variant) {
            if (kind != DotKind::sdot && variant >= 2)
               continue;
            defer_sdot = variant != 1;
            dense_prepass = variant == 2 ? Prepass::mad3 :
                            variant == 3 ? Prepass::twochain : Prepass::none;
            /* Dynamic pair, shared constant weights in both orders, and
             * constant accumulators exactly on either side of sat cutoffs.
             */
            unsigned limit = (sat && !variant) ? 3 + ARRAY_SIZE(edge) : 3;
            for (unsigned shape = 0; shape < limit; ++shape) {
               nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                              &t.nir_options, "dot4_math");
               b.shader->info.workgroup_size[0] = 64;
               b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
               nir_def* zero = nir_imm_int(&b, 0);
               nir_def* x = load_global_dwords(&b, 256, 1, zero);
               nir_def* y = load_global_dwords(&b, 512, 1, zero);
               nir_def* acc = load_global_dwords(&b, 768, 1, zero);
               unsigned n = (shape == 1 || shape == 2) ? 4 : 1;
               for (unsigned j = 0; j < n; ++j) {
                  nir_def* a = shape == 2 ? nir_imm_int(&b, weights_main[j]) : x;
                  nir_def* v = shape == 1 ? nir_imm_int(&b, weights_main[j]) : y;
                  nir_def* c = shape >= 3 ? nir_imm_int(&b, edge[shape - 3]) : acc;
                  store_global_dword(&b, 1024 + j * 256, build_dot(&b, kind, sat, a, v, c), zero);
               }
               radv_pipeline(b.shader, GFX10);
               DotEvaluation ev;
               if (b.shader->options != &t.nir_options || !ev.init(b.shader, n)) {
                  nir_print_shader(b.shader, stderr);
                  fprintf(stderr, "unexpected graph for %s shape=%u\n", kind_name(kind), shape);
                  return 2;
               }
               ralloc_free(b.shader);
               ++graphs;
               auto test = [&](uint32_t a, uint32_t v, uint32_t c) {
                  if (!ev.eval(a, v, c))
                     return false;
                  for (unsigned j = 0; j < ev.outputs; ++j) {
                     uint32_t expected = dot_reference(kind, sat, shape == 2 ? weights_main[j] : a,
                                                        shape == 1 ? weights_main[j] : v,
                                                        shape >= 3 ? edge[shape - 3] : c);
                     uint32_t got = ev.slots[ev.stores[j]].u32;
                     if (got != expected) {
                        fprintf(stderr, "%s sat=%u variant=%u shape=%u out=%u x=%08x y=%08x c=%08x "
                                        "got=%08x expected=%08x\n", kind_name(kind), unsigned(sat),
                                variant, shape, j, a, v, c, got, expected);
                        return false;
                     }
                     ++checked;
                  }
                  return true;
               };
               for (uint32_t a : edge)
                  for (uint32_t v : edge)
                     for (uint32_t c : edge)
                        if (!test(a, v, c))
                           return 2;
               for (unsigned i = 0; i < 4096; ++i) {
                  uint32_t a = random_word(), v = random_word(), c = random_word();
                  if (!test(a, v, c))
                     return 2;
               }
               /* Every possible byte pair, once at each lane position. */
               if (!shape && !variant)
                  for (unsigned shift = 0; shift < 32; shift += 8)
                     for (unsigned pair = 0; pair < 65536; ++pair)
                        if (!test((pair & 255) << shift, (pair >> 8) << shift, edge[pair % ARRAY_SIZE(edge)]))
                           return 2;
            }
         }
      }
   }
   printf("graphs=%u checked=%" PRIu64 " mismatches=0\n", graphs, checked);
   return 0;
}
