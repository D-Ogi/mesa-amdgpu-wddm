/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
 *
 * Colour exports to UNORM targets with narrow R, G and B channels: at most 10 bits, but not 8. The
 * FP16_ABGR export packs with round-toward-zero and the CB converts the half floats with ROUND_BY_HALF.
 * Where one fp16 ulp is a large part of a UNORM step, the truncating pack can move a value from just above
 * a midpoint to just below it, and the CB stores it one step low: 0.6 as 613 of 1023 where D3D asks for
 * 614 (BD-049), 218/255 as 26 of 31 where D3D asks for 27 (the D3D9 Color Fill test, HLK 2d43a77b, on
 * R5G6B5 and X1R5G5B5 surfaces). D3D11.3 functional spec, 3.2.3.6 FLOAT -> UNORM: c * (2^n - 1), + 0.5,
 * fraction dropped, within 0.6 ULP; the HLK test compares exactly. radv_generate_ps_epilog_key gives each
 * unblended target of such a format the widths of its R, G and B channels, and the export
 * (ac_nir_lower_ps_late for monolithic shaders, the ACO PS epilog otherwise) rounds R, G and B to their
 * grids before the pack.
 *
 * Checks:
 *  - formats: the formats that must round come from the CB format table (ac_is_colorbuffer_format_supported
 *    for GFX10) and util_format_description, not from a hand list: UNORM, RGB colour space, R, G and B
 *    each at most 10 bits and not 8, each width taken through the swizzle so that it follows the colour
 *    channel. Positive controls: the derivation finds the targets that vkd3d-proton gives D3D's B5G6R5,
 *    B5G5R5A1, B4G4R4A4 and R10G10B10A2 with their widths, and leaves out 8-bit, 16-bit and float targets;
 *  - key: for every colour format of the table, the widths of an unblended target, and none with blending,
 *    with RB+ or without a write mask; a marked target exports FP16_ABGR; radv_aco_convert_ps_epilog_key
 *    hands the widths to ACO;
 *  - NIR, for each width class: the exports of ac_nir_lower_ps_late, evaluated instruction by instruction
 *    with nir_eval_const_opcode and stored through a model of the CB: D3D's value exactly on a marked
 *    channel, the round-toward-zero pack bit for bit for alpha and on the B8G8R8A8 target beside it;
 *  - ACO, for each width class: the PS epilog, compiled for GFX10 as radv_create_ps_epilog does with the
 *    backend IR dumped, its IR after register allocation interpreted for the same inputs, with the same
 *    checks; ACO folds the last multiply into the fp16 conversion (v_fma_mix), which is checked with one
 *    rounding and with an fp32 result rounded again. The same target with blending keeps the plain pack.
 * The inputs of a width class: special values, every c / 255.0f (D3D9On12's colour conversion), the grid
 * points and midpoints of each width with their neighbours, and a fixed-seed sweep of [0, 1]. For the
 * c / 255 inputs the test lists the misses of each path and channel ("c/255 misses" lines).
 *
 * The CB model (fp16 to UNORM with ROUND_BY_HALF, clamped, NaN to 0) is the one assumption:
 * CB_COLOR_INFO.ROUND_MODE is ROUND_BY_HALF for every UNORM format (ac_descriptors.c; PAL documents the
 * same). The rounded export also stays within a quarter step of its grid point, which the test checks, so
 * any round-to-nearest conversion stores it exactly.
 *
 * Built outside meson, like winsys/wddm2/tests: compiled with the compile command of
 * radv_pipeline_graphics.c and linked against the vulkan_radeon.dll objects and the libraries the DLL links.
 *
 * Usage: radv_unorm10_export_test [--no-round] [dump directory]
 *   --no-round: negative control. The marked targets are lowered and compiled without their widths, and
 *   every check still expects D3D's values: it must fail.
 */
#include "radv_formats.h"
#include "radv_pipeline_graphics.h"
#include "radv_shader.h"
#include "radv_shader_args.h"
#include "radv_shader_graphics.h"
/* After radv_shader.h, whose structures its inline functions read. */
#include "radv_aco_shader_info.h"

#include "compiler/glsl_types.h"
#include "nir/nir.h"
#include "nir/nir_builder.h"
#include "nir/nir_constant_expressions.h"
#include "util/format/u_format.h"
#include "util/half_float.h"
#include "ac_formats.h"
#include "ac_gpu_info.h"
#include "ac_nir.h"
#include "ac_shader_util.h"
#include "aco_interface.h"
#include "amdgfxregs.h"
#include "vk_format.h"

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <io.h>
#define dup    _dup
#define dup2   _dup2
#define fileno _fileno
#else
#include <unistd.h>
#endif

static unsigned checks, failures;
static bool no_round;

#define CHECK(cond, ...)                                                                                               \
   do {                                                                                                                \
      checks++;                                                                                                        \
      if (!(cond)) {                                                                                                   \
         if (++failures <= 40) {                                                                                       \
            printf("FAIL %s:%d: %s: ", __func__, __LINE__, #cond);                                                     \
            printf(__VA_ARGS__);                                                                                       \
            printf("\n");                                                                                              \
         }                                                                                                             \
      }                                                                                                                \
   } while (0)

static float
f32(uint32_t bits)
{
   float f;
   memcpy(&f, &bits, 4);
   return f;
}

static uint32_t
bits32(float f)
{
   uint32_t u;
   memcpy(&u, &f, 4);
   return u;
}

/* D3D11.3 3.2.3.6 FLOAT -> UNORM for m = 2^n - 1, each step in fp32. */
static unsigned
d3d_unorm(float c, unsigned m)
{
   if (isnan(c))
      return 0;
   if (c > 1.0f)
      c = 1.0f;
   if (!(c >= 0.0f))
      c = 0.0f;
   volatile float t = c * (float)m;
   volatile float u = t + 0.5f;
   return (unsigned)u;
}

/* The CB storing a half float into an n-bit UNORM channel: ROUND_BY_HALF, clamped, NaN as 0. */
static unsigned
cb_unorm(uint16_t h, unsigned m)
{
   float f = _mesa_half_to_float(h);
   if (isnan(f))
      return 0;
   double s = floor((double)f * m + 0.5);
   return s < 0.0 ? 0 : s > (double)m ? m : (unsigned)s;
}

/* The five fp32 operations of the ACO epilog and of the rounding in ac_nir_lower_ps_late. */
static float
host_round_unorm(float c, unsigned m)
{
   volatile float t = c * (float)m;
   volatile float u = t + 0.5f;
   volatile float k = floorf(u);
   volatile float v = k + 0.25f;
   volatile float q = v * (float)(1.0 / m);
   return q;
}

/* ---- width classes ---- */

/* The widths in bits of R, G and B; 0: not rounded. */
struct widths {
   unsigned n[3];
};

static bool
widths_equal(const struct widths *a, const struct widths *b)
{
   return a->n[0] == b->n[0] && a->n[1] == b->n[1] && a->n[2] == b->n[2];
}

static unsigned
widths_count(const struct widths *w)
{
   return (w->n[0] != 0) + (w->n[1] != 0) + (w->n[2] != 0);
}

static const char *
widths_name(const struct widths *w)
{
   static char buf[4][16];
   static unsigned next;
   char *s = buf[next++ % ARRAY_SIZE(buf)];
   snprintf(s, sizeof(buf[0]), "%u-%u-%u", w->n[0], w->n[1], w->n[2]);
   return s;
}

/* What an unblended target of this format must round R, G and B to: a UNORM format in the RGB colour
 * space whose R, G and B (through the swizzle) are each at most 10 bits and not 8. A colour channel that
 * the format does not store (swizzle 0 or 1) is not rounded. Above 10 bits one fp16 ulp in [0.5, 1) is a
 * whole step or more and the quarter-step margin does not hold; 8-bit targets keep the plain pack (BD-049:
 * the most common target, every c / 255 input is exact there, and the cost is not measured).
 */
static struct widths
expected_widths(enum pipe_format format)
{
   const struct util_format_description *desc = util_format_description(format);
   const struct widths none = {{0}};
   struct widths w = {{0}};

   if (!desc || desc->colorspace != UTIL_FORMAT_COLORSPACE_RGB)
      return none;
   for (unsigned i = 0; i < 3; i++) {
      const unsigned s = desc->swizzle[i];
      if (s > PIPE_SWIZZLE_W)
         continue;
      const struct util_format_channel_description *ch = &desc->channel[s];
      if (ch->type != UTIL_FORMAT_TYPE_UNSIGNED || !ch->normalized || ch->pure_integer || ch->size > 10 ||
          ch->size == 8)
         return none;
      w.n[i] = ch->size;
   }
   return w;
}

/* ---- the fields that carry the rounding (radv_shader.h, ac_nir.h, aco_shader_info.h) ----
 *
 * The only functions of this test that read or write them, so that a change of their form changes these
 * functions only.
 */
static struct widths
key_widths(const struct radv_ps_epilog_key *key, unsigned mrt)
{
   struct widths w;
   for (unsigned i = 0; i < 3; i++)
      w.n[i] = ac_unorm_round_width(key->color_round_unorm_bits[mrt], i);
   return w;
}

static void
key_clear_rounding(struct radv_ps_epilog_key *key)
{
   memset(key->color_round_unorm_bits, 0, sizeof(key->color_round_unorm_bits));
}

/* As radv_postprocess_nir (radv_shader.c) fills the late options of a monolithic fragment shader. */
static void
late_options_set_rounding(ac_nir_lower_ps_late_options *options, const struct radv_ps_epilog_key *key)
{
   memcpy(options->color_round_unorm_bits, key->color_round_unorm_bits, sizeof(options->color_round_unorm_bits));
}

static bool
aco_info_has_rounding(const struct aco_ps_epilog_info *info, const struct radv_ps_epilog_key *key)
{
   return !memcmp(info->color_round_unorm_bits, key->color_round_unorm_bits, sizeof(key->color_round_unorm_bits));
}

/* ---- formats and key ---- */

static struct radeon_info gpu;
static struct radv_compiler_info compiler;

static void
init_compiler(bool rbplus)
{
   memset(&gpu, 0, sizeof(gpu));
   gpu.gfx_level = GFX10;
   gpu.family = CHIP_GFX1013;
   ac_fill_compiler_info(&gpu, NULL, false);

   memset(&compiler, 0, sizeof(compiler));
   compiler.ac = &gpu.compiler_info;
   compiler.hw.rbplus_allowed = rbplus;
   compiler.key.ps_wave_size = 64;
   compiler.debug.family = CHIP_GFX1013;
   radv_init_ps_epilog_format_infos(&compiler);
}

#define NUM_MRTS 2

/* MRT0 the target under test, MRT1 a B8G8R8A8 target, which is never marked. */
static struct radv_ps_epilog_key
epilog_key(VkFormat format, bool blend, uint32_t write_mask)
{
   struct radv_ps_epilog_state state = {0};
   state.color_attachment_count = NUM_MRTS;
   state.color_attachment_formats[0] = format;
   state.color_attachment_formats[1] = VK_FORMAT_B8G8R8A8_UNORM;
   state.color_attachment_mappings[0] = 0;
   state.color_attachment_mappings[1] = 1;
   state.color_write_mask = write_mask | 0xf0;
   state.color_blend_enable = blend ? 0x1 : 0x0;
   state.colors_written = 0xff;
   return radv_generate_ps_epilog_key(&compiler, &state);
}

struct format_case {
   VkFormat vk;
   enum pipe_format pipe;
   struct widths w;
};

static struct format_case formats[PIPE_FORMAT_COUNT];
static unsigned num_formats;

static const struct format_case *
find_format(VkFormat vk)
{
   for (unsigned i = 0; i < num_formats; i++) {
      if (formats[i].vk == vk)
         return &formats[i];
   }
   return NULL;
}

/* Every CB colour format of GFX10 with a VkFormat, as radv_generate_ps_epilog_key looks it up, with the
 * widths it must round to. Only an FP16_ABGR export is rounded (the pack that loses the step); a narrow
 * UNORM format with another export format is listed on the "formats" line. Needs init_compiler(false).
 */
static void
collect_formats(void)
{
   num_formats = 0;
   for (unsigned p = 1; p < PIPE_FORMAT_COUNT; p++) {
      const VkFormat vk = vk_format_from_pipe_format(p);
      if (vk == VK_FORMAT_UNDEFINED || find_format(vk))
         continue;
      const enum pipe_format pipe = radv_format_to_pipe_format(vk);
      if (pipe == PIPE_FORMAT_NONE || !ac_is_colorbuffer_format_supported(GFX10, pipe))
         continue;
      struct widths w = expected_widths(pipe);
      if (widths_count(&w) &&
          compiler.ps_epilog_formats[pipe].spi_color_formats.normal != V_028714_SPI_SHADER_FP16_ABGR) {
         printf("formats: %s is narrow UNORM (%s) but exports 0x%x, not FP16_ABGR: not rounded\n",
                util_format_short_name(pipe), widths_name(&w), compiler.ps_epilog_formats[pipe].spi_color_formats.normal);
         memset(&w, 0, sizeof(w));
      }
      formats[num_formats++] = (struct format_case){vk, pipe, w};
   }
}

/* The derivation must find these, with these widths. The first four are the targets vkd3d-proton gives
 * D3D's B5G6R5, B5G5R5A1, B4G4R4A4 and R10G10B10A2 (libs/vkd3d/utils.c); they also represent their width
 * classes in the value checks.
 */
static const struct {
   VkFormat vk;
   struct widths w;
} controls[] = {
   {VK_FORMAT_R5G6B5_UNORM_PACK16, {{5, 6, 5}}},
   {VK_FORMAT_A1R5G5B5_UNORM_PACK16, {{5, 5, 5}}},
   {VK_FORMAT_A4R4G4B4_UNORM_PACK16, {{4, 4, 4}}},
   {VK_FORMAT_A2B10G10R10_UNORM_PACK32, {{10, 10, 10}}},
   {VK_FORMAT_B5G6R5_UNORM_PACK16, {{5, 6, 5}}},
   {VK_FORMAT_B5G5R5A1_UNORM_PACK16, {{5, 5, 5}}},
   {VK_FORMAT_A2R10G10B10_UNORM_PACK32, {{10, 10, 10}}},
   {VK_FORMAT_B8G8R8A8_UNORM, {{0}}},
   {VK_FORMAT_R8G8B8A8_UNORM, {{0}}},
   {VK_FORMAT_R8_UNORM, {{0}}},
   {VK_FORMAT_R16G16B16A16_UNORM, {{0}}},
   {VK_FORMAT_R16G16B16A16_SFLOAT, {{0}}},
   {VK_FORMAT_A2B10G10R10_UINT_PACK32, {{0}}},
};

static void
test_formats(void)
{
   init_compiler(false);
   collect_formats();
   unsigned marked = 0;
   for (unsigned i = 0; i < num_formats; i++)
      marked += widths_count(&formats[i].w) != 0;
   printf("formats: %u CB colour formats with a VkFormat, %u of them round:", num_formats, marked);
   for (unsigned i = 0; i < num_formats; i++) {
      if (widths_count(&formats[i].w))
         printf(" %s (%s)", util_format_short_name(formats[i].pipe), widths_name(&formats[i].w));
   }
   printf("\n");

   for (unsigned i = 0; i < ARRAY_SIZE(controls); i++) {
      const struct format_case *f = find_format(controls[i].vk);
      CHECK(f, "control %u: VkFormat %d is not a CB colour format of the table", i, controls[i].vk);
      if (f)
         CHECK(widths_equal(&f->w, &controls[i].w), "control %u: %s derives %s, expected %s", i,
               util_format_short_name(f->pipe), widths_name(&f->w), widths_name(&controls[i].w));
   }
}

static void
test_key(void)
{
   static const struct {
      bool blend;
      uint32_t write_mask;
      bool rbplus;
      bool marked; /* the target keeps its widths */
   } variants[] = {
      {false, 0xf, false, true}, {false, 0x7, false, true}, {false, 0x1, false, true},
      {true, 0xf, false, false}, {false, 0xf, true, false}, {false, 0x0, false, false},
   };

   for (unsigned v = 0; v < ARRAY_SIZE(variants); v++) {
      init_compiler(variants[v].rbplus);
      for (unsigned i = 0; i < num_formats; i++) {
         const struct format_case *f = &formats[i];
         const struct widths none = {{0}};
         const struct widths *want = variants[v].marked ? &f->w : &none;
         struct radv_ps_epilog_key key = epilog_key(f->vk, variants[v].blend, variants[v].write_mask);
         struct widths got = key_widths(&key, 0);

         CHECK(widths_equal(&got, want),
               "%s, blend %d, write mask 0x%x, RB+ %d: widths %s, expected %s", util_format_short_name(f->pipe),
               variants[v].blend, variants[v].write_mask, variants[v].rbplus, widths_name(&got), widths_name(want));
         for (unsigned mrt = 1; mrt < MAX_RTS; mrt++) {
            struct widths other = key_widths(&key, mrt);
            CHECK(!widths_count(&other), "%s, variant %u: MRT%u (B8G8R8A8 or unused) has widths %s",
                  util_format_short_name(f->pipe), v, mrt, widths_name(&other));
         }
         if (widths_count(&got))
            CHECK((key.spi_shader_col_format & 0xf) == V_028714_SPI_SHADER_FP16_ABGR, "%s, variant %u: export 0x%x",
                  util_format_short_name(f->pipe), v, key.spi_shader_col_format & 0xf);

         struct radv_shader_args args = {0};
         struct aco_ps_epilog_info info = {0};
         radv_aco_convert_ps_epilog_key(&info, &key, &args);
         CHECK(aco_info_has_rounding(&info, &key), "%s, variant %u: ACO does not get the widths of the key",
               util_format_short_name(f->pipe), v);
      }
   }
}

/* ---- c / 255 misses, for the report ---- */

enum path {
   PATH_NIR,
   PATH_ACO,
   PATH_ACO_TWICE,
   NUM_ROUNDED_PATHS,
   PATH_ACO_BLENDED = NUM_ROUNDED_PATHS,
};

static const char *const path_names[] = {"NIR", "ACO epilog", "ACO epilog, mix rounded twice", "ACO epilog, blended"};

static int current_c = -1; /* c of the input c / 255.0f, -1 for any other input */
static bool c_miss[NUM_ROUNDED_PATHS][3][256];

static void
report_c_misses(const struct widths *w, const char *format)
{
   for (unsigned p = 0; p < NUM_ROUNDED_PATHS; p++) {
      printf("c/255 misses, %s, class %s (%s):", path_names[p], widths_name(w), format);
      bool any = false;
      for (unsigned chan = 0; chan < 3; chan++) {
         bool first = true;
         for (unsigned c = 0; c < 256; c++) {
            if (!c_miss[p][chan][c])
               continue;
            if (first)
               printf(" %c (%u bits)", "RGB"[chan], w->n[chan]);
            printf(" %u", c);
            first = false;
            any = true;
         }
         if (!first)
            printf(";");
      }
      printf(any ? "\n" : " none\n");
   }
   memset(c_miss, 0, sizeof(c_miss));
}

/* ---- the checks of one input ---- */

static uint16_t
half_of(const uint32_t words[2], unsigned chan)
{
   return (uint16_t)(words[chan / 2] >> (chan % 2 * 16));
}

/* The exports of one input x on every channel. target: the target under test, which must round its R, G
 * and B to the widths w (w NULL: must keep the plain pack); other: a B8G8R8A8 target, which never rounds.
 * host: the export must also equal the five operations evaluated on the host (the NIR path; ACO may fuse the
 * last multiply into the pack).
 */
static void
check_exports(enum path path, const struct widths *w, const uint32_t target[2], const uint32_t other[2], float x,
              bool host)
{
   const char *name = path_names[path];
   const uint16_t rtz = _mesa_float_to_float16_rtz(x);
   for (unsigned chan = 0; chan < 3; chan++) {
      const uint16_t h = half_of(target, chan);
      const unsigned n = w ? w->n[chan] : 0;
      if (n) {
         const unsigned m = (1u << n) - 1;
         const unsigned stored = cb_unorm(h, m), want = d3d_unorm(x, m);
         CHECK(stored == want, "%s, %u-bit channel %u: %.9g (0x%08x) stored as %u, D3D %u (export 0x%04x)", name, n,
               chan, x, bits32(x), stored, want, h);
         if (stored != want && current_c >= 0 && path < NUM_ROUNDED_PATHS)
            c_miss[path][chan][current_c] = true;
         if (!isnan(x)) {
            /* The margin that makes the result independent of how the CB breaks ties. */
            const double steps = (double)_mesa_half_to_float(h) * m - (double)want;
            CHECK(x < 0.0f || x > 1.0f || fabs(steps) <= 0.2501, "%s, %u-bit channel %u: %.9g exported %.4f steps off",
                  name, n, chan, x, steps);
         } else {
            CHECK(isnan(_mesa_half_to_float(h)), "%s, channel %u: NaN exported as 0x%04x", name, chan, h);
         }
         if (host)
            CHECK(h == _mesa_float_to_float16_rtz(host_round_unorm(x, m)),
                  "%s, %u-bit channel %u: %.9g: export 0x%04x, the operations on the host 0x%04x", name, n, chan, x, h,
                  _mesa_float_to_float16_rtz(host_round_unorm(x, m)));
      } else {
         CHECK(h == rtz, "%s, channel %u: %.9g exported 0x%04x, pack 0x%04x", name, chan, x, h, rtz);
      }
      CHECK(half_of(other, chan) == rtz, "%s, B8G8R8A8 channel %u: %.9g exported 0x%04x, pack 0x%04x", name, chan, x,
            half_of(other, chan), rtz);
   }
   CHECK(half_of(target, 3) == rtz, "%s, alpha: %.9g exported 0x%04x, pack 0x%04x", name, x, half_of(target, 3), rtz);
   CHECK(half_of(other, 3) == rtz, "%s, B8G8R8A8 alpha: %.9g exported 0x%04x", name, x, half_of(other, 3));
}

/* The inputs of a width class: special values, every c / 255.0f, every grid point and midpoint of each
 * width with 64 fp32 ulps and 64 steps of 128 fp32 ulps (1/64 of an fp16 ulp) on each side, and a
 * fixed-seed sweep of [0, 1].
 */
static unsigned
sweep(const struct widths *w, void (*check)(void *ctx, float x), void *ctx)
{
   unsigned inputs = 0;
   static const float special[] = {0.6f,   0.4f,  0.0f,       -0.0f, 1.0f, 0.5f,  0.25f,  0.75f,   0.1f,
                                   0.2f,   0.3f,  0.7f,       0.8f,  0.9f, 1e-8f, 1e-40f, -1e-40f, -1e-8f,
                                   -0.25f, -1.0f, 1.0000001f, 1.5f,  2.0f, 1e30f, -1e30f};
   for (unsigned i = 0; i < ARRAY_SIZE(special); i++, inputs++)
      check(ctx, special[i]);
   static const uint32_t special_bits[] = {0x7f7fffffu /* FLT_MAX */, 0x7f800000u /* +inf */, 0xff800000u /* -inf */,
                                           0x7fc00000u /* NaN */};
   for (unsigned i = 0; i < ARRAY_SIZE(special_bits); i++, inputs++)
      check(ctx, f32(special_bits[i]));

   for (unsigned c = 0; c <= 255; c++, inputs++) {
      volatile float v = (float)c;
      v = v / 255.0f;
      current_c = c;
      check(ctx, v);
   }
   current_c = -1;

   for (unsigned chan = 0; chan < 3; chan++) {
      const unsigned n = w->n[chan];
      if (!n || (chan > 0 && n == w->n[0]) || (chan > 1 && n == w->n[1]))
         continue;
      const unsigned m = (1u << n) - 1;
      for (unsigned k = 0; k <= m; k++) {
         const float points[2] = {(float)k / (float)m, ((float)k + 0.5f) / (float)m};
         for (unsigned p = 0; p < 2; p++) {
            for (int d = -64; d <= 64; d++) {
               for (int stride = 1; stride <= 128; stride *= 128) {
                  if (stride > 1 && d == 0)
                     continue;
                  int64_t b = (int64_t)bits32(points[p]) + (int64_t)d * stride;
                  if (b < 0)
                     continue;
                  check(ctx, f32((uint32_t)b));
                  inputs++;
               }
            }
         }
      }
   }

   /* Uniform in value, and uniform in bit pattern (which favours small values). */
   uint64_t state = 0x9e3779b97f4a7c15ull;
   for (unsigned i = 0; i < (1u << 19); i++, inputs += 2) {
      state = state * 6364136223846793005ull + 1442695040888963407ull;
      uint32_t r = (uint32_t)(state >> 33);
      check(ctx, (float)(r >> 8) / (float)(1u << 23));
      check(ctx, f32(r % (bits32(1.0f) + 1)));
   }
   return inputs;
}

/* ---- NIR: ac_nir_lower_ps_late, evaluated ---- */

struct nir_case {
   nir_shader *nir;
   nir_instr **instrs;
   unsigned num_instrs;
   nir_const_value (*values)[NIR_MAX_VEC_COMPONENTS];
   float inputs[NUM_MRTS * 4];
   uint32_t exports[NUM_MRTS][2];
   unsigned exported;
   struct widths w; /* what MRT0 must round to */
};

static const nir_shader_compiler_options nir_options = {0};

static void
build_lowered_shader(struct nir_case *c, const struct radv_ps_epilog_key *key)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, &nir_options, "unorm export");

   for (unsigned mrt = 0; mrt < NUM_MRTS; mrt++) {
      nir_def *chan[4];
      for (unsigned i = 0; i < 4; i++)
         chan[i] = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .base = (mrt * 4 + i) * 4, .range = 4);

      nir_io_semantics sem = {0};
      sem.location = FRAG_RESULT_DATA0 + mrt;
      sem.num_slots = 1;
      nir_store_output(&b, nir_vec(&b, chan, 4), nir_imm_int(&b, 0), .base = mrt, .write_mask = 0xf,
                       .src_type = nir_type_float32, .io_semantics = sem);
      b.shader->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_DATA0 + mrt);
   }

   ac_nir_lower_ps_late_options options = {
      .gfx_level = GFX10,
      .use_aco = true,
      .spi_shader_col_format = key->spi_shader_col_format,
   };
   late_options_set_rounding(&options, key);
   ac_nir_lower_ps_late(b.shader, &options);
   nir_validate_shader(b.shader, "after ac_nir_lower_ps_late");

   nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
   nir_index_ssa_defs(impl);

   unsigned n = 0;
   nir_foreach_block (block, impl) {
      nir_foreach_instr (instr, block)
         n++;
   }
   c->nir = b.shader;
   c->instrs = calloc(n, sizeof(*c->instrs));
   c->values = calloc(impl->ssa_alloc, sizeof(*c->values));
   c->num_instrs = 0;
   nir_foreach_block (block, impl) {
      nir_foreach_instr (instr, block)
         c->instrs[c->num_instrs++] = instr;
   }
}

static int
count_alu(const struct nir_case *c, nir_op op)
{
   int n = 0;
   for (unsigned i = 0; i < c->num_instrs; i++)
      n += c->instrs[i]->type == nir_instr_type_alu && nir_instr_as_alu(c->instrs[i])->op == op;
   return n;
}

static bool
evaluate(struct nir_case *c)
{
   c->exported = 0;
   for (unsigned n = 0; n < c->num_instrs; n++) {
      nir_instr *instr = c->instrs[n];
      switch (instr->type) {
      case nir_instr_type_load_const: {
         nir_load_const_instr *lc = nir_instr_as_load_const(instr);
         memcpy(c->values[lc->def.index], lc->value, lc->def.num_components * sizeof(nir_const_value));
         break;
      }
      case nir_instr_type_undef: {
         nir_undef_instr *u = nir_instr_as_undef(instr);
         memset(c->values[u->def.index], 0, sizeof(c->values[0]));
         break;
      }
      case nir_instr_type_alu: {
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         const nir_op_info *info = &nir_op_infos[alu->op];
         nir_const_value src[NIR_ALU_MAX_INPUTS][NIR_MAX_VEC_COMPONENTS];
         nir_const_value *srcs[NIR_ALU_MAX_INPUTS];
         unsigned bit_size = 0;

         if (!nir_alu_type_get_type_size(info->output_type))
            bit_size = alu->def.bit_size;
         for (unsigned i = 0; i < info->num_inputs; i++) {
            if (bit_size == 0 && !nir_alu_type_get_type_size(info->input_types[i]))
               bit_size = alu->src[i].src.ssa->bit_size;
            for (unsigned j = 0; j < nir_ssa_alu_instr_src_components(alu, i); j++)
               src[i][j] = c->values[alu->src[i].src.ssa->index][alu->src[i].swizzle[j]];
            srcs[i] = src[i];
         }
         if (bit_size == 0)
            bit_size = 32;

         nir_const_value dest[NIR_MAX_VEC_COMPONENTS] = {0};
         nir_eval_const_opcode(alu->op, dest, NULL, alu->def.num_components, bit_size, srcs,
                               c->nir->info.float_controls_execution_mode);
         memcpy(c->values[alu->def.index], dest, sizeof(dest));
         break;
      }
      case nir_instr_type_intrinsic: {
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_push_constant) {
            unsigned index = (nir_intrinsic_base(intr) + nir_src_as_uint(intr->src[0])) / 4;
            c->values[intr->def.index][0].u32 = bits32(c->inputs[index]);
         } else if (intr->intrinsic == nir_intrinsic_export_amd) {
            unsigned mrt = nir_intrinsic_target(intr) - V_008DFC_SQ_EXP_MRT;
            if (mrt >= NUM_MRTS || nir_intrinsic_enabled_channels(intr) != 0xf ||
                !(nir_intrinsic_flags(intr) & AC_EXP_FLAG_COMPRESSED)) {
               printf("FAIL: unexpected export: target %u, channels 0x%x, flags 0x%x\n", nir_intrinsic_target(intr),
                      nir_intrinsic_enabled_channels(intr), nir_intrinsic_flags(intr));
               return false;
            }
            nir_const_value *v = c->values[intr->src[0].ssa->index];
            c->exports[mrt][0] = v[0].u32;
            c->exports[mrt][1] = v[1].u32;
            c->exported |= 1u << mrt;
         } else {
            printf("FAIL: the lowered shader has an intrinsic the evaluator does not know: %s\n",
                   nir_intrinsic_infos[intr->intrinsic].name);
            return false;
         }
         break;
      }
      default:
         printf("FAIL: the lowered shader has an instruction the evaluator does not know (type %d)\n", instr->type);
         return false;
      }
   }
   return c->exported == (1u << NUM_MRTS) - 1;
}

static void
check_nir_input(void *ctx, float x)
{
   struct nir_case *c = ctx;
   for (unsigned i = 0; i < NUM_MRTS * 4; i++)
      c->inputs[i] = x;
   if (!evaluate(c)) {
      CHECK(false, "evaluation failed for 0x%08x", bits32(x));
      return;
   }
   check_exports(PATH_NIR, &c->w, c->exports[0], c->exports[1], x, true);
}

static unsigned
test_nir(VkFormat format, const struct widths *w)
{
   init_compiler(false);
   struct radv_ps_epilog_key key = epilog_key(format, false, 0xf);
   CHECK((key.spi_shader_col_format & 0xff) ==
            (V_028714_SPI_SHADER_FP16_ABGR | (V_028714_SPI_SHADER_FP16_ABGR << 4)),
         "class %s: exports 0x%x", widths_name(w), key.spi_shader_col_format & 0xff);
   if (no_round)
      key_clear_rounding(&key);

   struct nir_case c = {0};
   c.w = *w;
   build_lowered_shader(&c, &key);

   const int floors = no_round ? 0 : (int)widths_count(w);
   CHECK(count_alu(&c, nir_op_ffloor) == floors, "class %s: %d ffloor in the lowered shader, expected %d",
         widths_name(w), count_alu(&c, nir_op_ffloor), floors);
   for (unsigned i = 0; i < c.num_instrs; i++) {
      if (c.instrs[i]->type == nir_instr_type_alu && nir_instr_as_alu(c.instrs[i])->op == nir_op_ffloor)
         CHECK(nir_alu_instr_is_exact(nir_instr_as_alu(c.instrs[i])), "the rounding is not marked exact");
   }

   unsigned inputs = sweep(w, check_nir_input, &c);

   ralloc_free(c.nir);
   free(c.instrs);
   free(c.values);
   return inputs;
}

/* ---- ACO: the PS epilog ---- */

struct part {
   unsigned code_dw;
};

static void
build_part(void **priv, const aco_callback_params *params)
{
   ((struct part *)*priv)->code_dw = params->code_dw;
}

/* Compiles the epilog as radv_create_ps_epilog does, with the backend IR dumped to stderr, and returns the dump. */
static char *
compile_epilog(const struct radv_ps_epilog_key *key, const char *dump_path)
{
   struct radv_shader_args args = {0};
   struct radv_shader_info info = {0};
   info.stage = MESA_SHADER_FRAGMENT;
   info.wave_size = 64;
   info.workgroup_size = 64;
   radv_declare_ps_epilog_args(&compiler, key, &args);

   struct aco_shader_info ac_info;
   struct aco_ps_epilog_info ac_epilog_info = {0};
   radv_aco_convert_shader_info(&ac_info, &info, &args, &compiler);
   radv_aco_convert_ps_epilog_key(&ac_epilog_info, key, &args);

   /* radv_aco_fill_compiler_options (static in radv_shader.c) for an epilog, with the backend IR dumped. */
   struct aco_compiler_options ac_opts = {0};
   ac_opts.dump_ir = true;
   ac_opts.compiler_info = compiler.ac;
   ac_opts.gfx_level = compiler.ac->gfx_level;
   ac_opts.family = compiler.debug.family;
   ac_opts.address32_hi = compiler.hw.address32_hi;

   struct part part = {0};
   void *priv = &part;
   fflush(stderr);
   FILE *dump = fopen(dump_path, "w+b");
   if (!dump)
      return NULL;
   int saved = dup(fileno(stderr));
   dup2(fileno(dump), fileno(stderr));
   aco_compile_ps_epilog(&ac_opts, &ac_info, &ac_epilog_info, &args.ac, build_part, &priv);
   fflush(stderr);
   dup2(saved, fileno(stderr));
#ifdef _WIN32
   _close(saved);
#else
   close(saved);
#endif

   fseek(dump, 0, SEEK_END);
   long size = ftell(dump);
   fseek(dump, 0, SEEK_SET);
   char *text = calloc(1, size + 1);
   if (fread(text, 1, size, dump) != (size_t)size)
      text[0] = 0;
   fclose(dump);
   CHECK(part.code_dw > 0, "the epilog has no code");
   return text;
}

/* An interpreter for the straight-line epilog in ACO's IR dump after register allocation: the opcodes an
 * FP16_ABGR colour export needs, nothing else. An opcode it does not know fails the test, which then
 * needs the opcode added here, not a weaker check.
 */
#define IR_MAX_TEMPS 256
#define IR_MAX_OPS   6

enum ir_operand_kind { IR_TEMP, IR_CONST, IR_UNDEF };

struct ir_operand {
   enum ir_operand_kind kind;
   unsigned temp;
   uint32_t value;
   bool neg, abs, lo, hi;
};

struct ir_instr {
   char op[48];
   unsigned num_defs, defs[16], def_halves[16];
   unsigned num_ops;
   struct ir_operand ops[IR_MAX_OPS];
   int mrt;
};

struct ir_program {
   struct ir_instr *instrs;
   unsigned num_instrs;
   unsigned halves[IR_MAX_TEMPS]; /* size of every temp in 16-bit units */
};

static bool
parse_operand(const char *s, struct ir_operand *o)
{
   memset(o, 0, sizeof(*o));
   while (*s == ' ')
      s++;
   for (;;) {
      if (!strncmp(s, "neg(", 4))
         o->neg = true, s += 4;
      else if (!strncmp(s, "abs(", 4))
         o->abs = true, s += 4;
      else if (!strncmp(s, "lo(", 3))
         o->lo = true, s += 3;
      else if (!strncmp(s, "hi(", 3))
         o->hi = true, s += 3;
      else if (!strncmp(s, "(kill)", 6) || !strncmp(s, "(lateKill)", 10))
         s = strchr(s, ')') + 1;
      else
         break;
   }
   if (strstr(s, "undef")) {
      o->kind = IR_UNDEF;
      return true;
   }
   if (*s == '%') {
      o->kind = IR_TEMP;
      o->temp = strtoul(s + 1, NULL, 10);
      return o->temp < IR_MAX_TEMPS;
   }
   o->kind = IR_CONST;
   if (!strncmp(s, "0x", 2)) {
      o->value = strtoul(s, NULL, 16);
      return true;
   }
   static const struct {
      const char *text;
      float value;
   } inline_floats[] = {{"0.5", 0.5f}, {"-0.5", -0.5f}, {"1.0", 1.0f}, {"-1.0", -1.0f},
                        {"2.0", 2.0f}, {"-2.0", -2.0f}, {"4.0", 4.0f}, {"-4.0", -4.0f}};
   for (unsigned i = 0; i < ARRAY_SIZE(inline_floats); i++) {
      size_t n = strlen(inline_floats[i].text);
      if (!strncmp(s, inline_floats[i].text, n) && (s[n] == 0 || s[n] == ')' || s[n] == ' ')) {
         o->value = bits32(inline_floats[i].value);
         return true;
      }
   }
   char *end;
   long v = strtol(s, &end, 10);
   if (end == s)
      return false;
   o->value = (uint32_t)v;
   return true;
}

static unsigned
regclass_halves(const char *rc)
{
   /* "v1", "v4": dwords; "v2b": bytes. */
   char *end;
   unsigned n = strtoul(rc + 1, &end, 10);
   return *end == 'b' ? n / 2 : n * 2;
}

static bool
parse_ir(const char *text, struct ir_program *p)
{
   memset(p, 0, sizeof(*p));
   unsigned capacity = 64;
   p->instrs = calloc(capacity, sizeof(*p->instrs));
   bool after_ra = false;

   for (const char *line = text; line && *line;) {
      const char *end = strchr(line, '\n');
      size_t len = end ? (size_t)(end - line) : strlen(line);
      char buf[1024];
      len = MIN2(len, sizeof(buf) - 1);
      memcpy(buf, line, len);
      buf[len] = 0;
      line = end ? end + 1 : NULL;

      char *s = buf;
      while (*s == ' ' || *s == '\t' || *s == '\r')
         s++;
      if (!strncmp(s, "After ", 6)) {
         if (after_ra)
            break;
         after_ra = !strncmp(s, "After RA", 8);
         continue;
      }
      if (!after_ra || !*s || !strncmp(s, "ACO", 3) || !strncmp(s, "BB", 2) || !strncmp(s, "/*", 2))
         continue;

      if (p->num_instrs == capacity)
         p->instrs = realloc(p->instrs, (capacity *= 2) * sizeof(*p->instrs));
      struct ir_instr *in = &p->instrs[p->num_instrs++];
      memset(in, 0, sizeof(*in));
      in->mrt = -1;

      char *rest = s;
      char *eq = strstr(s, " = ");
      if (eq) {
         *eq = 0;
         rest = eq + 3;
         for (char *d = strtok(s, ","); d; d = strtok(NULL, ",")) {
            while (*d == ' ')
               d++;
            char *pct = strchr(d, '%');
            if (!pct || in->num_defs == ARRAY_SIZE(in->defs))
               return false;
            in->defs[in->num_defs] = strtoul(pct + 1, NULL, 10);
            in->def_halves[in->num_defs] = regclass_halves(d);
            if (in->defs[in->num_defs] >= IR_MAX_TEMPS)
               return false;
            p->halves[in->defs[in->num_defs]] = in->def_halves[in->num_defs];
            in->num_defs++;
         }
      }

      char *sp = strchr(rest, ' ');
      size_t oplen = sp ? (size_t)(sp - rest) : strlen(rest);
      if (oplen >= sizeof(in->op))
         return false;
      memcpy(in->op, rest, oplen);
      in->op[oplen] = 0;
      if (!sp)
         continue;

      char *operands = sp + 1;
      if (!strcmp(in->op, "exp")) {
         char *mrt = strstr(operands, " mrt");
         if (!mrt || !strstr(operands, " compr"))
            return false;
         in->mrt = atoi(mrt + 4);
         *strstr(operands, " compr") = 0;
      }
      for (char *o = strtok(operands, ","); o; o = strtok(NULL, ",")) {
         if (in->num_ops == IR_MAX_OPS || !parse_operand(o, &in->ops[in->num_ops++]))
            return false;
      }
   }
   return after_ra && p->num_instrs > 0;
}

struct ir_state {
   uint32_t v[IR_MAX_TEMPS][8];
   uint32_t exports[MAX_RTS][2];
   unsigned exported;
   /* v_fma_mix with an fp16 result: one rounding (false) or an fp32 result rounded again (true). The
    * export must pass under both.
    */
   bool mix_rounds_twice;
};

static float
operand_f32(const struct ir_state *st, const struct ir_operand *o)
{
   float f;
   if (o->kind == IR_TEMP) {
      uint32_t bits = st->v[o->temp][0];
      f = (o->lo || o->hi) ? _mesa_half_to_float((uint16_t)(o->hi ? bits >> 16 : bits)) : f32(bits);
   } else if (o->kind == IR_CONST) {
      f = (o->lo || o->hi) ? _mesa_half_to_float((uint16_t)(o->hi ? o->value >> 16 : o->value)) : f32(o->value);
   } else {
      f = 0.0f;
   }
   if (o->abs)
      f = fabsf(f);
   if (o->neg)
      f = -f;
   return f;
}

/* v_mad_f32 is the unfused multiply-add, and it flushes fp32 denormals. */
static float
flush(float f)
{
   return fabsf(f) < FLT_MIN ? copysignf(0.0f, f) : f;
}

static bool
interpret(const struct ir_program *p, struct ir_state *st, const float *colors)
{
   st->exported = 0;
   for (unsigned n = 0; n < p->num_instrs; n++) {
      const struct ir_instr *in = &p->instrs[n];
      const char *op = in->op;
      uint32_t *d = in->num_defs ? st->v[in->defs[0]] : NULL;
#define F(i) operand_f32(st, &in->ops[i])

      if (!strcmp(op, "p_startpgm")) {
         /* The colour arguments in MRT order, each v4 (radv_declare_ps_epilog_args). */
         for (unsigned i = 0; i < in->num_defs; i++) {
            if (in->def_halves[i] != 8 || i >= MAX_RTS)
               return false;
            for (unsigned c = 0; c < 4; c++)
               st->v[in->defs[i]][c] = bits32(colors[c]);
         }
      } else if (!strcmp(op, "p_logical_start") || !strcmp(op, "p_logical_end") || !strcmp(op, "s_endpgm")) {
      } else if (!strcmp(op, "p_split_vector")) {
         const uint32_t *src = st->v[in->ops[0].temp];
         unsigned half = 0;
         for (unsigned i = 0; i < in->num_defs; i++) {
            for (unsigned h = 0; h < in->def_halves[i]; h++, half++) {
               uint16_t x = (uint16_t)(src[half / 2] >> (half % 2 * 16));
               uint32_t *dst = &st->v[in->defs[i]][h / 2];
               *dst = (*dst & ~(0xffffu << (h % 2 * 16))) | ((uint32_t)x << (h % 2 * 16));
            }
         }
      } else if (!strcmp(op, "p_create_vector") || !strcmp(op, "p_parallelcopy") || !strcmp(op, "v_mov_b32")) {
         if (strcmp(op, "p_create_vector") && in->num_defs != in->num_ops)
            return false;
         unsigned half = 0, def = 0;
         uint32_t tmp[8] = {0};
         for (unsigned i = 0; i < in->num_ops; i++) {
            const struct ir_operand *o = &in->ops[i];
            unsigned halves = o->kind == IR_TEMP ? p->halves[o->temp] : 2;
            for (unsigned h = 0; h < halves; h++, half++) {
               uint32_t word = o->kind == IR_TEMP ? st->v[o->temp][h / 2] : o->value;
               tmp[half / 2] |= ((word >> (h % 2 * 16)) & 0xffffu) << (half % 2 * 16);
            }
            if (strcmp(op, "p_create_vector")) {
               memcpy(st->v[in->defs[def++]], tmp, sizeof(tmp));
               memset(tmp, 0, sizeof(tmp));
               half = 0;
            }
         }
         if (!strcmp(op, "p_create_vector"))
            memcpy(d, tmp, sizeof(tmp));
      } else if (!strcmp(op, "v_mad_f32")) {
         volatile float t = flush(F(0)) * flush(F(1));
         d[0] = bits32(flush(flush(t) + flush(F(2))));
      } else if (!strcmp(op, "v_fma_f32")) {
         d[0] = bits32(fmaf(F(0), F(1), F(2)));
      } else if (!strcmp(op, "v_mul_f32")) {
         volatile float t = F(0) * F(1);
         d[0] = bits32(t);
      } else if (!strcmp(op, "v_add_f32")) {
         volatile float t = F(0) + F(1);
         d[0] = bits32(t);
      } else if (!strcmp(op, "v_floor_f32")) {
         d[0] = bits32(floorf(F(0)));
      } else if (!strcmp(op, "v_cvt_pkrtz_f16_f32")) {
         d[0] = _mesa_float_to_float16_rtz(F(0)) | (uint32_t)_mesa_float_to_float16_rtz(F(1)) << 16;
      } else if (!strcmp(op, "p_v_fma_mixlo_f16_rtz") || !strcmp(op, "p_v_fma_mixhi_f16_rtz")) {
         /* The double product of two floats is exact; the addend here is a zero. */
         double r = (double)F(0) * (double)F(1) + (double)F(2);
         d[0] = st->mix_rounds_twice ? _mesa_float_to_float16_rtz((float)r) : _mesa_double_to_float16_rtz(r);
      } else if (!strcmp(op, "exp")) {
         if (in->mrt < 0 || in->mrt >= MAX_RTS || in->num_ops < 2)
            return false;
         for (unsigned i = 0; i < 2; i++)
            st->exports[in->mrt][i] = in->ops[i].kind == IR_TEMP ? st->v[in->ops[i].temp][0] : 0;
         st->exported |= 1u << in->mrt;
      } else {
         printf("FAIL: the epilog has an opcode the interpreter does not know: %s\n", op);
         return false;
      }
#undef F
   }
   return true;
}

struct aco_case {
   struct ir_program marked, blended;
   struct ir_state state;
   struct widths w;
};

static void
check_aco_input(void *ctx, float x)
{
   struct aco_case *c = ctx;
   const float colors[4] = {x, x, x, x};

   for (unsigned twice = 0; twice < 2; twice++) {
      c->state.mix_rounds_twice = twice;
      if (!interpret(&c->marked, &c->state, colors) || c->state.exported != 0x3) {
         CHECK(false, "the marked epilog does not run for 0x%08x", bits32(x));
         return;
      }
      check_exports(twice ? PATH_ACO_TWICE : PATH_ACO, &c->w, c->state.exports[0], c->state.exports[1], x, false);
   }

   c->state.mix_rounds_twice = false;
   if (!interpret(&c->blended, &c->state, colors) || c->state.exported != 0x3) {
      CHECK(false, "the blended epilog does not run for 0x%08x", bits32(x));
      return;
   }
   check_exports(PATH_ACO_BLENDED, NULL, c->state.exports[0], c->state.exports[1], x, false);
}

static unsigned
count_lines(const char *text, const char *a)
{
   unsigned n = 0;
   for (const char *s = text; (s = strstr(s, a)); s++)
      n++;
   return n;
}

static unsigned
test_aco(VkFormat format, const struct widths *w, const char *dump_dir)
{
   init_compiler(false);
   char path[1024];

   /* MRT0 a marked target of the class, MRT1 B8G8R8A8. */
   struct radv_ps_epilog_key key = epilog_key(format, false, 0xf);
   struct widths got = key_widths(&key, 0);
   CHECK(widths_equal(&got, w), "class %s: the key has widths %s", widths_name(w), widths_name(&got));
   if (no_round)
      key_clear_rounding(&key);
   snprintf(path, sizeof(path), "%s/epilog-marked-%s.txt", dump_dir, widths_name(w));
   char *marked = compile_epilog(&key, path);

   /* The same target with blending: nothing rounded. */
   struct radv_ps_epilog_key blended = epilog_key(format, true, 0xf);
   snprintf(path, sizeof(path), "%s/epilog-blended-%s.txt", dump_dir, widths_name(w));
   char *plain = compile_epilog(&blended, path);

   struct aco_case *c = calloc(1, sizeof(*c));
   c->w = *w;
   unsigned inputs = 0;
   if (!marked || !plain || !parse_ir(marked, &c->marked) || !parse_ir(plain, &c->blended)) {
      CHECK(false, "no IR dump, or one the parser does not read (see %s)", dump_dir);
   } else {
      CHECK(count_lines(marked, "v_floor_f32") == widths_count(w) && count_lines(plain, "v_floor_f32") == 0,
            "class %s: %u and %u floors in the marked and the blended epilog, expected %u and 0", widths_name(w),
            count_lines(marked, "v_floor_f32"), count_lines(plain, "v_floor_f32"), widths_count(w));
      inputs = sweep(w, check_aco_input, c);
   }

   free(c->marked.instrs);
   free(c->blended.instrs);
   free(c);
   free(marked);
   free(plain);
   return inputs;
}

/* ---- main ---- */

/* The width classes of the table, each with one format: the controls first, so that the D3D targets
 * represent their classes, then any other class the table has.
 */
struct value_class {
   struct widths w;
   VkFormat vk;
   enum pipe_format pipe;
};

static unsigned
collect_classes(struct value_class *classes, unsigned max)
{
   unsigned n = 0;
   for (unsigned pass = 0; pass < 2; pass++) {
      const unsigned count = pass ? num_formats : ARRAY_SIZE(controls);
      for (unsigned i = 0; i < count; i++) {
         const struct format_case *f = pass ? &formats[i] : find_format(controls[i].vk);
         if (!f || !widths_count(&f->w))
            continue;
         bool known = false;
         for (unsigned j = 0; j < n; j++)
            known |= widths_equal(&classes[j].w, &f->w);
         if (!known && n < max)
            classes[n++] = (struct value_class){f->w, f->vk, f->pipe};
      }
   }
   return n;
}

int
main(int argc, char **argv)
{
   const char *dump_dir = ".";
   for (int i = 1; i < argc; i++) {
      if (!strcmp(argv[i], "--no-round"))
         no_round = true;
      else
         dump_dir = argv[i];
   }
   glsl_type_singleton_init_or_ref();

   test_formats();
   struct value_class classes[16];
   const unsigned num_classes = collect_classes(classes, ARRAY_SIZE(classes));
   CHECK(num_classes >= 4, "%u width classes in the table", num_classes);
   test_key();
   const unsigned key_failures = failures;

   unsigned nir_inputs = 0, aco_inputs = 0, nir_failures = 0, aco_failures = 0;
   for (unsigned i = 0; i < num_classes; i++) {
      const struct value_class *cls = &classes[i];
      const char *format = util_format_short_name(cls->pipe);
      unsigned before = failures;
      nir_inputs += test_nir(cls->vk, &cls->w);
      const unsigned nir = failures - before;
      before = failures;
      aco_inputs += test_aco(cls->vk, &cls->w, dump_dir);
      const unsigned aco = failures - before;
      nir_failures += nir;
      aco_failures += aco;
      printf("class %s (%s): NIR %u failures, ACO %u failures\n", widths_name(&cls->w), format, nir, aco);
      report_c_misses(&cls->w, format);
   }

   glsl_type_singleton_decref();
   printf("unorm10 export%s: %u NIR inputs, %u ACO epilog inputs, %u checks, %u failures (key %u, NIR %u, ACO %u)\n",
          no_round ? " (no rounding)" : "", nir_inputs, aco_inputs, checks, failures, key_failures, nir_failures,
          aco_failures);
   return failures ? 1 : 0;
}
