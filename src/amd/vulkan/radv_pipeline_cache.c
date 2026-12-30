/*
 * Copyright © 2015 Intel Corporation
 *
 * SPDX-License-Identifier: MIT
 */
/* Changes for Nagi (amdgpu-wddm): Copyright (c) 2026 D-Ogi. PolyForm Noncommercial License 1.0.0, see NOTICE. */

#include "radv_pipeline_cache.h"
#include "radv_bc250.h"
#include "util/macros.h"
#include "util/mesa-blake3.h"
#include "util/os_time.h"
#include "util/u_atomic.h"
#include "nir.h"
#include "nir_serialize.h"
#include "radv_descriptor_set.h"
#include "radv_device.h"
#include "radv_instance.h"
#include "radv_physical_device.h"
#include "radv_pipeline.h"
#include "radv_pipeline_binary.h"
#include "radv_pipeline_compute.h"
#include "radv_pipeline_graphics.h"
#include "radv_pipeline_rt.h"
#include "radv_pipeline_stage_cover.h"
#include "radv_shader.h"
#include "vk_alloc.h"
#include "vk_pipeline.h"

#include "aco_interface.h"

void
radv_hash_graphics_spirv_to_nir(blake3_hash hash, const struct radv_compiler_info *compiler_info,
                                const struct radv_shader_stage *stage,
                                const struct radv_spirv_to_nir_options *options)
{
   struct mesa_blake3 ctx;
   _mesa_blake3_init(&ctx);
   _mesa_blake3_update(&ctx, &stage->key, sizeof(stage->key));
   _mesa_blake3_update(&ctx, options, sizeof(*options));
   _mesa_blake3_update(&ctx, stage->shader_blake3, sizeof(stage->shader_blake3));
   _mesa_blake3_update(&ctx, &stage->layout.num_sets, sizeof(stage->layout.num_sets));
   for (unsigned i = 0; i < stage->layout.num_sets; i++) {
      if (!stage->layout.set[i].layout)
         continue;
      _mesa_blake3_update(&ctx, stage->layout.set[i].layout->hash, sizeof(stage->layout.set[i].layout->hash));
   }
   /* Immutable sampler conversion affects original SPIR-V translation.
    * Include set positions and absent sets, never pointer values. */
   _mesa_blake3_update(&ctx, &stage->layout.num_sets, sizeof(stage->layout.num_sets));
   for (unsigned i = 0; i < stage->layout.num_sets; i++) {
      const struct radv_descriptor_set_layout *layout = stage->layout.set[i].layout;
      const uint8_t present = layout != NULL;
      _mesa_blake3_update(&ctx, &present, sizeof(present));
      if (layout)
         _mesa_blake3_update(&ctx, layout->hash, sizeof(layout->hash));
   }
   /* Mesh wave32 policy selects subgroup size during SPIR-V to NIR translation
    * (radv_shader_choose_subgroup_size). Separate GFX11+ wave32 mesh NIR entries
    * from wave64 entries without invalidating non-mesh stages or GFX10 keys. */
   if (stage->stage == MESA_SHADER_MESH && compiler_info->key.ms_wave32) {
      static const char tag[] = "radv-ms-wave32";
      _mesa_blake3_update(&ctx, tag, sizeof(tag));
   }
   /* BC-250 SW-VRS Tier 2 preserves raw 4-bit PrimitiveShadingRateKHR during
    * SPIR-V to NIR translation (skipping HW rate lowering in radv_shader.c).
    * Separate Tier 2 pre-raster NIR entries without changing Tier 1 or FS keys. */
   if (compiler_info->bc250x.sw_vrs_tier2 &&
       (stage->stage == MESA_SHADER_VERTEX || stage->stage == MESA_SHADER_GEOMETRY ||
        stage->stage == MESA_SHADER_MESH)) {
      static const char tag[] = "bc250-sw-vrs-t2";
      _mesa_blake3_update(&ctx, tag, sizeof(tag));
   }
   _mesa_blake3_final(&ctx, hash);
}

void
radv_free_binary_debug_info(struct radv_shader_binary_debug_info *dbg)
{
   /* ir_string is always owned by the radv_shader_binary, and disasm_string usually is too. */
   if (dbg->type == RADV_BINARY_TYPE_RTLD)
      free(dbg->disasm_string);
   free(dbg->statistics);
   free(dbg->debug_info);
}

nir_shader *
radv_shader_spirv_to_nir_cached(const struct radv_compiler_info *compiler_info,
                               struct vk_pipeline_cache *cache,
                               struct radv_shader_stage *stage,
                               const struct radv_spirv_to_nir_options *options,
                               bool is_internal)
{
   /* Cache only original application SPIR-V. Mapping objects and generated
    * internal NIR require their own identities and are deliberately excluded. */
   const bool enabled = compiler_info->enable_nir_cache && !is_internal &&
                        !stage->internal_nir && !stage->layout.mapping;
   blake3_hash key;
   nir_shader *nir = NULL;
   if (enabled) {
      radv_hash_graphics_spirv_to_nir(key, compiler_info, stage, options);
      /* The GFX1013 no-op VRS changes the NIR of the same SPIR-V (radv_nir_bc250_vrs_noop); the key
       * is unchanged when it is off (RADV_BC250_VRS_NOOP=0). */
      if (compiler_info->hw.bc250_vrs_noop) {
         static const char tag[] = "bc250-vrs-noop";
         struct mesa_blake3 ctx;
         _mesa_blake3_init(&ctx);
         _mesa_blake3_update(&ctx, key, sizeof(blake3_hash));
         _mesa_blake3_update(&ctx, tag, sizeof(tag));
         _mesa_blake3_final(&ctx, key);
      }
      /* Lookup deserializes into independently owned mutable NIR. */
      nir = radv_pipeline_cache_lookup_nir(compiler_info, cache, stage->stage, key);
   }
   if (BC250_GETENV(BC250_TRACE_COMPILE))
      fprintf(stderr, "BC250 original NIR: stage=%u cache=%s\n", stage->stage,
              !enabled ? "disabled" : nir ? "hit" : "miss");
   if (!nir) {
      nir = radv_shader_spirv_to_nir(compiler_info, stage, options, is_internal);
      if (enabled && nir)
         radv_pipeline_cache_insert_nir(compiler_info, cache, key, nir);
   }
   return nir;
}

static void
radv_shader_destroy(struct vk_device *_device, struct vk_pipeline_cache_object *object)
{
   struct radv_device *device = container_of(_device, struct radv_device, vk);
   struct radv_shader *shader = container_of(object, struct radv_shader, base);

   if (device->shader_use_invisible_vram) {
      /* Wait for any pending upload to complete, or we'll be writing into freed shader memory. */
      radv_shader_wait_for_upload(device, shader->upload_seq);
   }

   radv_free_shader_memory(device, shader->alloc);

   free(shader->dbg.spirv);
   free(shader->dbg.nir_string);
   free(shader->dbg.args_string);
   free(shader->binary);

   vk_pipeline_cache_object_finish(&shader->base);
   free(shader);
}

struct radv_shader *
radv_shader_deserialize(struct radv_device *device, const void *key_data, size_t key_size, struct blob_reader *blob)
{
   const struct radv_shader_binary *binary;

   binary = blob_read_bytes(blob, sizeof(struct radv_shader_binary));
   if (!binary)
      return NULL;

   struct radv_shader *shader;
   radv_shader_create_uncached(device, binary, false, NULL, NULL, &shader);
   if (!shader)
      return NULL;

   assert(key_size == sizeof(shader->hash));
   memcpy(shader->hash, key_data, key_size);
   blob_skip_bytes(blob, binary->total_size - sizeof(struct radv_shader_binary));

   /* serialize_binary() has a fast path for when this debug information doesn't exist. */
   if (blob->current != blob->end) {
      shader->dbg.spirv_size = blob_read_uint32(blob);
      shader->dbg.spirv = malloc(shader->dbg.spirv_size);
      blob_copy_bytes(blob, shader->dbg.spirv, shader->dbg.spirv_size);

      const char *nir_string = blob_read_string(blob);
      const char *args_string = blob_read_string(blob);
      shader->dbg.nir_string = (nir_string && nir_string[0]) ? strdup(nir_string) : NULL;
      shader->dbg.args_string = (args_string && args_string[0]) ? strdup(args_string) : NULL;
   }

   return shader;
}

static struct vk_pipeline_cache_object *
radv_shader_cache_deserialize(struct vk_pipeline_cache *cache, const void *key_data, size_t key_size,
                              struct blob_reader *blob)
{
   struct radv_device *device = container_of(cache->base.device, struct radv_device, vk);
   struct radv_shader *shader;

   shader = radv_shader_deserialize(device, key_data, key_size, blob);

   return shader ? &shader->base : NULL;
}

static void
serialize_shader_debug_info(struct blob *blob, const struct radv_shader_debug_info *dbg)
{
   blob_write_uint32(blob, dbg->spirv_size);
   blob_write_bytes(blob, dbg->spirv, dbg->spirv_size);
   blob_write_string(blob, dbg->nir_string ? dbg->nir_string : "");
   blob_write_string(blob, dbg->args_string ? dbg->args_string : "");
}

static void
serialize_binary(struct blob *blob, const struct radv_shader_binary *binary, const struct radv_shader_debug_info *dbg)
{
   if (dbg && (dbg->spirv_size || dbg->nir_string || dbg->args_string)) {
      blob_init(blob);
      blob_write_bytes(blob, binary, binary->total_size);
      serialize_shader_debug_info(blob, dbg);
      free(dbg->spirv);
      free(dbg->nir_string);
      free(dbg->args_string);
   } else {
      blob_init_fixed(blob, (void *)binary, binary->total_size);
      blob_reserve_bytes(blob, binary->total_size);
   }
}

void
radv_shader_serialize(struct radv_shader *shader, struct blob *blob)
{
   blob_write_bytes(blob, shader->binary, shader->binary->total_size);
   if (shader->dbg.spirv_size || shader->dbg.nir_string || shader->dbg.args_string)
      serialize_shader_debug_info(blob, &shader->dbg);
}

static bool
radv_shader_cache_serialize(struct vk_pipeline_cache_object *object, struct blob *blob)
{
   struct radv_shader *shader = container_of(object, struct radv_shader, base);

   radv_shader_serialize(shader, blob);
   return true;
}

static bool
radv_is_cache_disabled(const struct radv_compiler_info *compiler_info, const struct vk_pipeline_cache *cache)
{
   if (compiler_info->cache_disabled)
      return true;

   if (!cache) {
      /* When the application doesn't provide a pipeline cache and the in-memory cache is also
       * disabled.
       */
      cache = compiler_info->mem_cache;
      if (!cache)
         return true;
   }

   return false;
}

struct radv_shader *
radv_shader_create(struct radv_device *device, struct vk_pipeline_cache *cache, const struct radv_shader_binary *binary,
                   bool skip_cache, struct radv_shader_debug_info *dbg)
{
   if (radv_is_cache_disabled(&device->compiler_info, cache) || skip_cache || (dbg && dbg->dump_shader)) {
      struct radv_shader *shader;
      radv_shader_create_uncached(device, binary, false, NULL, dbg, &shader);
      return shader;
   }

   if (!cache)
      cache = device->mem_cache;

   blake3_hash hash;
   _mesa_blake3_compute(binary, binary->total_size, hash);

   struct blob blob;
   serialize_binary(&blob, binary, dbg);

   struct vk_pipeline_cache_object *shader_obj;
   shader_obj =
      vk_pipeline_cache_create_and_insert_object(cache, hash, sizeof(hash), blob.data, blob.size, &radv_shader_ops);

   blob_finish(&blob);

   return shader_obj ? container_of(shader_obj, struct radv_shader, base) : NULL;
}

const struct vk_pipeline_cache_object_ops radv_shader_ops = {
   .serialize = radv_shader_cache_serialize,
   .deserialize = radv_shader_cache_deserialize,
   .destroy = radv_shader_destroy,
};

struct radv_pipeline_cache_object {
   struct vk_pipeline_cache_object base;
   unsigned num_shaders;
   uint32_t data_size;
   void *data; /* Generic data stored alongside the shaders */
   uint8_t blake3[BLAKE3_KEY_LEN];
   struct radv_shader *shaders[];
};

const struct vk_pipeline_cache_object_ops radv_pipeline_ops;

static struct radv_pipeline_cache_object *
radv_pipeline_cache_object_create(struct vk_device *device, unsigned num_shaders, const void *hash, unsigned data_size)
{
   const size_t size =
      sizeof(struct radv_pipeline_cache_object) + (num_shaders * sizeof(struct radv_shader *)) + data_size;

   struct radv_pipeline_cache_object *object = vk_zalloc(&device->alloc, size, 8, VK_SYSTEM_ALLOCATION_SCOPE_CACHE);
   if (!object)
      return NULL;

   vk_pipeline_cache_object_init(device, &object->base, &radv_pipeline_ops, object->blake3, BLAKE3_KEY_LEN);
   object->num_shaders = num_shaders;
   object->data = &object->shaders[num_shaders];
   object->data_size = data_size;
   memcpy(object->blake3, hash, BLAKE3_KEY_LEN);

   return object;
}

static void
radv_pipeline_cache_object_destroy(struct vk_device *_device, struct vk_pipeline_cache_object *object)
{
   struct radv_device *device = container_of(_device, struct radv_device, vk);
   struct radv_pipeline_cache_object *pipeline_obj = container_of(object, struct radv_pipeline_cache_object, base);

   for (unsigned i = 0; i < pipeline_obj->num_shaders; i++) {
      if (pipeline_obj->shaders[i])
         radv_shader_unref(device, pipeline_obj->shaders[i]);
   }

   vk_pipeline_cache_object_finish(&pipeline_obj->base);
   vk_free(&_device->alloc, pipeline_obj);
}

static struct vk_pipeline_cache_object *
radv_pipeline_cache_object_deserialize(struct vk_pipeline_cache *cache, const void *key_data, size_t key_size,
                                       struct blob_reader *blob)
{
   struct radv_device *device = container_of(cache->base.device, struct radv_device, vk);
   assert(key_size == BLAKE3_KEY_LEN);
   unsigned total_size = blob->end - blob->current;
   unsigned num_shaders = blob_read_uint32(blob);
   unsigned data_size = blob_read_uint32(blob);

   /* session 486: an entry with neither a shader nor data was written by a driver that cached a
    * pipeline whose shaders could not be created. Refusing it here makes vk_pipeline_cache_lookup_object
    * remove it from the disk cache, so the next run of the application does not read it again.
    *
    * An entry with no shader but with data is legal and must be kept: a ray tracing pipeline stores its
    * stage and group table in data, and a library whose stages are all imported from other libraries
    * has no compiled shader of its own (radv_ray_tracing_pipeline_cache_insert). Deleting those would
    * make such a pipeline compile again at every launch. */
   if (!num_shaders && !data_size)
      return NULL;

   struct radv_pipeline_cache_object *object;
   object = radv_pipeline_cache_object_create(&device->vk, num_shaders, key_data, data_size);
   if (!object)
      return NULL;

   object->base.data_size = total_size;

   for (unsigned i = 0; i < num_shaders; i++) {
      struct vk_pipeline_cache_object *shader;
      const uint8_t *hash;

      hash = blob_read_bytes(blob, sizeof(blake3_hash));
      if (!hash)
         goto fail;

      shader = vk_pipeline_cache_lookup_object(cache, hash, sizeof(blake3_hash), &radv_shader_ops, NULL);
      if (!shader)
         goto fail;

      object->shaders[i] = container_of(shader, struct radv_shader, base);
   }

   blob_copy_bytes(blob, object->data, data_size);

   return &object->base;

fail:
   /* If some shader could not be created from cache, better return NULL here than having
    * an incomplete cache object which needs to be fixed up later.
    */
   vk_pipeline_cache_object_unref(&device->vk, &object->base);
   return NULL;
}

static bool
radv_pipeline_cache_object_serialize(struct vk_pipeline_cache_object *object, struct blob *blob)
{
   struct radv_pipeline_cache_object *pipeline_obj = container_of(object, struct radv_pipeline_cache_object, base);

   blob_write_uint32(blob, pipeline_obj->num_shaders);
   blob_write_uint32(blob, pipeline_obj->data_size);

   for (unsigned i = 0; i < pipeline_obj->num_shaders; i++)
      blob_write_bytes(blob, pipeline_obj->shaders[i]->hash, sizeof(pipeline_obj->shaders[i]->hash));

   blob_write_bytes(blob, pipeline_obj->data, pipeline_obj->data_size);

   return true;
}

const struct vk_pipeline_cache_object_ops radv_pipeline_ops = {
   .serialize = radv_pipeline_cache_object_serialize,
   .deserialize = radv_pipeline_cache_object_deserialize,
   .destroy = radv_pipeline_cache_object_destroy,
};

static void
radv_report_pso_cache_stats(struct radv_device *device, const struct radv_pipeline *pipeline, bool cache_hit)
{
   const struct radv_physical_device *pdev = radv_device_physical(device);
   const struct radv_instance *instance = radv_physical_device_instance(pdev);

   if (!(RADV_DEBUG(instance, PSO_CACHE_STATS)))
      return;

   /* Only gather PSO cache stats for application pipelines. */
   if (pipeline->is_internal)
      return;

   assert(pipeline->type < ARRAY_SIZE(device->pso_cache_stats));

   simple_mtx_lock(&device->pso_cache_stats_mtx);

   if (cache_hit) {
      device->pso_cache_stats[pipeline->type].hits++;
   } else {
      device->pso_cache_stats[pipeline->type].misses++;
   }

   fprintf(
      stderr,
      "radv: PSO cache stats: gfx (hits=%d, misses=%d), gfx_lib (hits=%d, misses=%d), compute (hits=%d, misses=%d), rt "
      "(hits=%d, misses=%d)\n",
      device->pso_cache_stats[RADV_PIPELINE_GRAPHICS].hits, device->pso_cache_stats[RADV_PIPELINE_GRAPHICS].misses,
      device->pso_cache_stats[RADV_PIPELINE_GRAPHICS_LIB].hits,
      device->pso_cache_stats[RADV_PIPELINE_GRAPHICS_LIB].misses, device->pso_cache_stats[RADV_PIPELINE_COMPUTE].hits,
      device->pso_cache_stats[RADV_PIPELINE_COMPUTE].misses, device->pso_cache_stats[RADV_PIPELINE_RAY_TRACING].hits,
      device->pso_cache_stats[RADV_PIPELINE_RAY_TRACING].misses);

   simple_mtx_unlock(&device->pso_cache_stats_mtx);
}

static struct radv_pipeline_cache_object *
radv_pipeline_cache_object_search(struct radv_device *device, struct vk_pipeline_cache *cache,
                                  const struct radv_pipeline *pipeline, bool *found_in_application_cache)
{
   *found_in_application_cache = false;

   if (radv_is_cache_disabled(&device->compiler_info, cache))
      return NULL;

   bool *found = found_in_application_cache;
   if (!cache) {
      cache = device->mem_cache;
      found = NULL;
   }

   struct vk_pipeline_cache_object *object =
      vk_pipeline_cache_lookup_object(cache, pipeline->blake3, BLAKE3_KEY_LEN, &radv_pipeline_ops, found);

   radv_report_pso_cache_stats(device, pipeline, !!object);

   if (!object)
      return NULL;

   return container_of(object, struct radv_pipeline_cache_object, base);
}

/* Legacy switch-off plan. The opt-in version additionally retains producer
 * executables and the full private draw state. */
struct radv_bc250_cached_plan {
   uint32_t version;
   uint32_t direct_pieces;
};
#define RADV_BC250_PLAN_VERSION 1u

bool
radv_graphics_pipeline_cache_search(struct radv_device *device, struct vk_pipeline_cache *cache,
                                    struct radv_graphics_pipeline *pipeline, const struct radv_pipeline_layout *layout,
                                    bool *found_in_application_cache)
{
   struct radv_pipeline_cache_object *pipeline_obj;

   pipeline_obj = radv_pipeline_cache_object_search(device, cache, &pipeline->base, found_in_application_cache);
   if (!pipeline_obj)
      return false;

   /* session 486: read the entry before it touches the pipeline. An entry may come from the disk cache
    * of an earlier run, possibly of a driver that cached a pipeline whose shaders could not be created,
    * so it is input and not an invariant. It must hold at least one shader, name each slot once, place
    * the geometry copy shader last and behind a geometry shader, and cover every stage the application
    * asked for (radv_pipeline_stage_cover.h). Anything else is a miss: the shaders are compiled again
    * instead of handing the caller a pipeline that the state setup and the draw read without a null
    * check. The shape rules stood in an assert, which a build with NDEBUG drops and a build without it
    * turns into an abort inside the application. */
   uint32_t slots = 0;
   bool has_gs_copy = false;
   bool usable = pipeline_obj->num_shaders > 0;

   for (unsigned i = 0; i < pipeline_obj->num_shaders && usable; i++) {
      const mesa_shader_stage s = pipeline_obj->shaders[i]->info.stage;

      if ((unsigned)s >= MESA_VULKAN_SHADER_STAGES) {
         usable = false;
      } else if (s == MESA_SHADER_VERTEX && i > 0) {
         /* The GS copy shader is a vertex shader placed after all other stages. */
         usable = !has_gs_copy && i == pipeline_obj->num_shaders - 1 && (slots & BITFIELD_BIT(MESA_SHADER_GEOMETRY));
         has_gs_copy = true;
      } else if (slots & BITFIELD_BIT(s)) {
         usable = false; /* two shaders for one slot */
      } else {
         slots |= BITFIELD_BIT(s);
      }
   }

   if (usable)
      usable = radv_pipeline_stages_covered(pipeline->active_stages, slots);

   if (!usable) {
      vk_pipeline_cache_object_unref(&device->vk, &pipeline_obj->base);
      *found_in_application_cache = false;
      return false;
   }

   unsigned graphics_shaders = pipeline_obj->num_shaders;
   if (device->bc250_env.pipeline_plan && pipeline->base.type == RADV_PIPELINE_GRAPHICS &&
       (pipeline->active_stages & VK_SHADER_STAGE_MESH_BIT_EXT)) {
      const struct radv_bc250_pipeline_plan *plan = pipeline_obj->data;
      if (pipeline_obj->data_size != sizeof(*plan) || !radv_bc250_pipeline_plan_valid(plan))
         goto invalid_plan;
      const unsigned private_shaders = (plan->flags & RADV_BC250_PLAN_TASK) ? 2 : 0;
      if (graphics_shaders <= private_shaders)
         goto invalid_plan;
      graphics_shaders -= private_shaders;
      /* Validate before reconstructing helpers or publishing shader references. */
      const struct radv_shader *mesh = NULL, *fragment = NULL;
      uint32_t stages = 0;
      for (unsigned i = 0; i < graphics_shaders; i++) {
         const struct radv_shader *shader = pipeline_obj->shaders[i];
         if (!shader || shader->info.stage >= MESA_VULKAN_SHADER_STAGES ||
             shader->info.stage == MESA_SHADER_COMPUTE || shader->info.stage == MESA_SHADER_TASK)
            goto invalid_plan;
         const uint32_t stage = 1u << shader->info.stage;
         if (stages & stage)
            goto invalid_plan;
         stages |= stage;
         if (shader->info.stage == MESA_SHADER_MESH)
            mesh = shader;
         if (shader->info.stage == MESA_SHADER_FRAGMENT)
            fragment = shader;
      }
      if (!mesh)
         goto invalid_plan;
      struct radv_shader *producer = private_shaders ? pipeline_obj->shaders[graphics_shaders] : NULL;
      struct radv_shader *setup = private_shaders ? pipeline_obj->shaders[graphics_shaders + 1] : NULL;
      if (radv_bc250_restore_cached_plan(device, pipeline, layout, plan, mesh, fragment, producer, setup) != VK_SUCCESS)
         goto invalid_plan;
   } else if (device->compiler_info.key.bc250_cache_plan &&
       pipeline->base.type == RADV_PIPELINE_GRAPHICS &&
       (pipeline->active_stages & VK_SHADER_STAGE_MESH_BIT_EXT)) {
      const struct radv_bc250_cached_plan *plan = pipeline_obj->data;
      if (pipeline_obj->data_size != sizeof(*plan) ||
          plan->version != RADV_BC250_PLAN_VERSION || plan->direct_pieces > RADV_BC250_MAX_SPLIT_PIECES) {
         vk_pipeline_cache_object_unref(&device->vk, &pipeline_obj->base);
         return false;
      }
      if (plan->direct_pieces && radv_bc250_prepare_direct_split(device, pipeline) != VK_SUCCESS) {
         vk_pipeline_cache_object_unref(&device->vk, &pipeline_obj->base);
         return false;
      }
      pipeline->bc250_direct_split_pieces = plan->direct_pieces;
   }

   for (unsigned i = 0; i < graphics_shaders; i++) {
      mesa_shader_stage s = pipeline_obj->shaders[i]->info.stage;
      if (s == MESA_SHADER_VERTEX && i > 0) {
         pipeline->base.gs_copy_shader = radv_shader_ref(pipeline_obj->shaders[i]);
      } else {
         pipeline->base.shaders[s] = radv_shader_ref(pipeline_obj->shaders[i]);
      }
   }

   pipeline->base.cache_object = &pipeline_obj->base;
   return true;

invalid_plan:
   vk_pipeline_cache_object_unref(&device->vk, &pipeline_obj->base);
   return false;
}

bool
radv_compute_pipeline_cache_search(struct radv_device *device, struct vk_pipeline_cache *cache,
                                   struct radv_compute_pipeline *pipeline, bool *found_in_application_cache)
{
   struct radv_pipeline_cache_object *pipeline_obj;

   pipeline_obj = radv_pipeline_cache_object_search(device, cache, &pipeline->base, found_in_application_cache);
   if (!pipeline_obj)
      return false;

   /* session 486: an entry of another shape than one compute shader cannot build this pipeline. Treat it
    * as a miss instead of reading a shader that is not there. This stood behind an assert, which a build
    * with NDEBUG removes and a build without it turns into an abort inside the application. */
   if (pipeline_obj->num_shaders != 1) {
      vk_pipeline_cache_object_unref(&device->vk, &pipeline_obj->base);
      *found_in_application_cache = false;
      return false;
   }

   pipeline->base.shaders[MESA_SHADER_COMPUTE] = radv_shader_ref(pipeline_obj->shaders[0]);

   pipeline->base.cache_object = &pipeline_obj->base;
   return true;
}

void
radv_pipeline_cache_insert(struct radv_device *device, struct vk_pipeline_cache *cache, struct radv_pipeline *pipeline)
{
   if (radv_is_cache_disabled(&device->compiler_info, cache))
      return;

   if (!cache)
      cache = device->mem_cache;

   /* Count shaders */
   unsigned num_shaders = 0;
   for (unsigned i = 0; i < MESA_VULKAN_SHADER_STAGES; ++i)
      num_shaders += pipeline->shaders[i] ? 1 : 0;
   num_shaders += pipeline->gs_copy_shader ? 1 : 0;

   /* session 486: never cache a pipeline that has no shader. Such an entry carries nothing, and a later
    * search that hit it would return a pipeline without shaders. A graphics pipeline library that
    * holds only state has no shaders by design and loses nothing by compiling nothing again. */
   if (!num_shaders)
      return;

   const struct radv_graphics_pipeline *graphics = pipeline->type == RADV_PIPELINE_GRAPHICS ?
      container_of(pipeline, struct radv_graphics_pipeline, base) : NULL;
   const bool portable_plan = device->bc250_env.pipeline_plan && graphics &&
                              (graphics->active_stages & VK_SHADER_STAGE_MESH_BIT_EXT);
   if (portable_plan && !radv_bc250_pipeline_plan_valid(&graphics->bc250_plan))
      return;
   const bool private_shaders = portable_plan && (graphics->bc250_plan.flags & RADV_BC250_PLAN_TASK);
   if (private_shaders && (!graphics->bc250_task_pipeline || !graphics->bc250_setup_pipeline))
      return;
   num_shaders += private_shaders ? 2 : 0;

   struct radv_pipeline_cache_object *pipeline_obj;
   const bool store_plan = device->compiler_info.key.bc250_cache_plan &&
                           pipeline->type == RADV_PIPELINE_GRAPHICS &&
                           (container_of(pipeline, struct radv_graphics_pipeline, base)->active_stages & VK_SHADER_STAGE_MESH_BIT_EXT);
   pipeline_obj = radv_pipeline_cache_object_create(&device->vk, num_shaders, pipeline->blake3,
                                                    portable_plan ? sizeof(struct radv_bc250_pipeline_plan) :
                                                    store_plan ? sizeof(struct radv_bc250_cached_plan) : 0);

   if (!pipeline_obj)
      return;
   if (portable_plan) {
      memcpy(pipeline_obj->data, &graphics->bc250_plan, sizeof(graphics->bc250_plan));
   } else if (store_plan) {
      struct radv_bc250_cached_plan *plan = pipeline_obj->data;
      plan->version = RADV_BC250_PLAN_VERSION;
      plan->direct_pieces = container_of(pipeline, struct radv_graphics_pipeline, base)->bc250_direct_split_pieces;
   }

   unsigned idx = 0;
   for (unsigned i = 0; i < MESA_VULKAN_SHADER_STAGES; ++i) {
      if (pipeline->shaders[i])
         pipeline_obj->shaders[idx++] = radv_shader_ref(pipeline->shaders[i]);
   }
   /* Place the GS copy-shader after all other stages */
   if (pipeline->gs_copy_shader)
      pipeline_obj->shaders[idx++] = radv_shader_ref(pipeline->gs_copy_shader);

   if (private_shaders) {
      VK_FROM_HANDLE(radv_pipeline, producer, graphics->bc250_task_pipeline);
      VK_FROM_HANDLE(radv_pipeline, setup, graphics->bc250_setup_pipeline);
      /* A pipeline reference alone does not serialize a shader into an
       * application cache: these shaders were created in the meta cache. */
      struct radv_shader *shaders[2] = {producer->shaders[MESA_SHADER_COMPUTE], setup->shaders[MESA_SHADER_COMPUTE]};
      for (unsigned i = 0; i < 2; i++) {
         struct vk_pipeline_cache_object *object =
            vk_pipeline_cache_add_object(cache, &radv_shader_ref(shaders[i])->base);
         pipeline_obj->shaders[idx++] = container_of(object, struct radv_shader, base);
      }
   }

   assert(idx == num_shaders);

   /* Add the object to the cache */
   pipeline->cache_object = vk_pipeline_cache_add_object(cache, &pipeline_obj->base);
}

struct radv_ray_tracing_group_cache_data {
   uint32_t ahit_isec_stack_size : 31;
   uint32_t has_shader : 1;
};

struct radv_ray_tracing_stage_cache_data {
   uint32_t stack_size : 30;
   uint32_t has_shader : 1;
   uint32_t needs_nir : 1;
   uint8_t blake3[BLAKE3_KEY_LEN];
   struct radv_ray_tracing_stage_info info;
};

struct radv_ray_tracing_pipeline_cache_data {
   uint32_t has_traversal_shader : 1;
   uint32_t is_library : 1;
   uint32_t num_stages;
   uint32_t num_groups;
   uint32_t traversal_stack_size;
   struct radv_ray_tracing_stage_cache_data stages[];
};

static struct vk_pipeline_cache_object *
radv_pipeline_cache_lookup_nir_handle(const struct radv_compiler_info *compiler_info, struct vk_pipeline_cache *cache,
                                      const uint8_t *blake3)
{
   if (radv_is_cache_disabled(compiler_info, cache))
      return NULL;

   if (!cache)
      cache = compiler_info->mem_cache;

   return vk_pipeline_cache_lookup_object(cache, blake3, BLAKE3_KEY_LEN, &vk_raw_data_cache_object_ops, NULL);
}

bool
radv_ray_tracing_pipeline_cache_search(struct radv_device *device, struct vk_pipeline_cache *cache,
                                       struct radv_ray_tracing_pipeline *pipeline, bool *found_in_application_cache)
{
   struct radv_pipeline_cache_object *pipeline_obj;

   pipeline_obj = radv_pipeline_cache_object_search(device, cache, &pipeline->base.base, found_in_application_cache);
   if (!pipeline_obj)
      return false;

   struct radv_ray_tracing_pipeline_cache_data *data = pipeline_obj->data;
   struct radv_ray_tracing_group_cache_data *group_data = (void *)&data->stages[data->num_stages];

   bool complete = true;
   unsigned idx = 0;

   if (data->has_traversal_shader) {
      pipeline->base.base.shaders[MESA_SHADER_INTERSECTION] = radv_shader_ref(pipeline_obj->shaders[idx++]);
      pipeline->traversal_stack_size = data->traversal_stack_size;
   }

   const uint32_t num_stages = data->num_stages;
   for (unsigned i = 0; i < num_stages; i++) {
      pipeline->stages[i].stack_size = data->stages[i].stack_size;
      pipeline->stages[i].info = data->stages[i].info;
      memcpy(pipeline->stages[i].blake3, data->stages[i].blake3, sizeof(pipeline->stages[i].blake3));
      pipeline->stages[i].needs_nir = data->stages[i].needs_nir;

      if (data->stages[i].has_shader)
         pipeline->stages[i].shader = radv_shader_ref(pipeline_obj->shaders[idx++]);

      if (pipeline->stages[i].needs_nir) {
         pipeline->stages[i].nir =
            radv_pipeline_cache_lookup_nir_handle(&device->compiler_info, cache, pipeline->stages[i].blake3);
         complete &= pipeline->stages[i].nir != NULL;
      }
   }
   for (unsigned i = 0; i < data->num_groups; ++i) {
      if (group_data[i].has_shader) {
         pipeline->groups[i].ahit_isec_shader = radv_shader_ref(pipeline_obj->shaders[idx++]);
         if (pipeline->groups[i].any_hit_shader != VK_SHADER_UNUSED_KHR)
            pipeline->stages[pipeline->groups[i].any_hit_shader].stack_size = group_data[i].ahit_isec_stack_size;
         if (pipeline->groups[i].intersection_shader != VK_SHADER_UNUSED_KHR)
            pipeline->stages[pipeline->groups[i].intersection_shader].stack_size = group_data[i].ahit_isec_stack_size;
      }
   }

   assert(idx == pipeline_obj->num_shaders);

   pipeline->base.base.cache_object = &pipeline_obj->base;
   return complete;
}

void
radv_ray_tracing_pipeline_cache_insert(struct radv_device *device, struct vk_pipeline_cache *cache,
                                       struct radv_ray_tracing_pipeline *pipeline, unsigned num_stages,
                                       unsigned num_groups)
{
   if (radv_is_cache_disabled(&device->compiler_info, cache))
      return;

   if (!cache)
      cache = device->mem_cache;

   /* Skip insertion on cache hit.
    * This branch can be triggered if a cache_object was found but not all NIR shaders could be
    * looked up. The cache_object is already complete in that case.
    */
   if (pipeline->base.base.cache_object)
      return;

   /* Count compiled shaders excl. library shaders */
   unsigned num_shaders = pipeline->base.base.shaders[MESA_SHADER_INTERSECTION] ? 1 : 0;
   for (unsigned i = 0; i < num_stages; ++i)
      num_shaders += pipeline->stages[i].shader ? 1 : 0;
   for (unsigned i = 0; i < num_groups; ++i)
      num_shaders += pipeline->groups[i].ahit_isec_shader ? 1 : 0;

   uint32_t data_size = sizeof(struct radv_ray_tracing_pipeline_cache_data) +
                        num_stages * sizeof(struct radv_ray_tracing_stage_cache_data) +
                        num_groups * sizeof(struct radv_ray_tracing_group_cache_data);

   struct radv_pipeline_cache_object *pipeline_obj =
      radv_pipeline_cache_object_create(&device->vk, num_shaders, pipeline->base.base.blake3, data_size);
   struct radv_ray_tracing_pipeline_cache_data *data = pipeline_obj->data;
   struct radv_ray_tracing_group_cache_data *group_data = (void *)&data->stages[num_stages];

   data->is_library = !!(pipeline->base.base.create_flags & VK_PIPELINE_CREATE_2_LIBRARY_BIT_KHR);
   data->has_traversal_shader = !!pipeline->base.base.shaders[MESA_SHADER_INTERSECTION];

   unsigned idx = 0;
   if (data->has_traversal_shader) {
      pipeline_obj->shaders[idx++] = radv_shader_ref(pipeline->base.base.shaders[MESA_SHADER_INTERSECTION]);
      data->traversal_stack_size = pipeline->traversal_stack_size;
   }

   data->num_stages = num_stages;
   data->num_groups = num_groups;

   for (unsigned i = 0; i < num_stages; ++i) {
      data->stages[i].stack_size = pipeline->stages[i].stack_size;
      data->stages[i].info = pipeline->stages[i].info;
      data->stages[i].has_shader = !!pipeline->stages[i].shader;
      data->stages[i].needs_nir = data->is_library && pipeline->stages[i].nir;
      memcpy(data->stages[i].blake3, pipeline->stages[i].blake3, sizeof(pipeline->stages[i].blake3));

      if (pipeline->stages[i].shader)
         pipeline_obj->shaders[idx++] = radv_shader_ref(pipeline->stages[i].shader);
   }
   for (unsigned i = 0; i < num_groups; ++i) {
      if (pipeline->groups[i].ahit_isec_shader) {
         group_data[i].has_shader = true;
         pipeline_obj->shaders[idx++] = radv_shader_ref(pipeline->groups[i].ahit_isec_shader);

         uint32_t shader_idx = pipeline->groups[i].any_hit_shader;
         if (shader_idx == VK_SHADER_UNUSED_KHR)
            shader_idx = pipeline->groups[i].intersection_shader;
         assert(shader_idx != VK_SHADER_UNUSED_KHR);
         assert(pipeline->stages[shader_idx].stack_size < (1u << 31));
         group_data[i].ahit_isec_stack_size = pipeline->stages[shader_idx].stack_size;
      }
   }
   assert(idx == num_shaders);

   /* Add the object to the cache */
   pipeline->base.base.cache_object = vk_pipeline_cache_add_object(cache, &pipeline_obj->base);
}

nir_shader *
radv_pipeline_cache_lookup_nir(const struct radv_compiler_info *compiler_info, struct vk_pipeline_cache *cache,
                               mesa_shader_stage stage, const blake3_hash key)
{
   if (radv_is_cache_disabled(compiler_info, cache))
      return NULL;

   if (!cache)
      cache = compiler_info->mem_cache;

   return vk_pipeline_cache_lookup_nir(cache, key, sizeof(blake3_hash), &compiler_info->nir_options[stage], NULL, NULL);
}

void
radv_pipeline_cache_insert_nir(const struct radv_compiler_info *compiler_info, struct vk_pipeline_cache *cache,
                               const blake3_hash key, const nir_shader *nir)
{
   if (radv_is_cache_disabled(compiler_info, cache))
      return;

   if (!cache)
      cache = compiler_info->mem_cache;

   vk_pipeline_cache_add_nir(cache, key, sizeof(blake3_hash), nir);
}

VkShaderStageFlags
radv_graphics_shaders_lookup_nir(const struct radv_compiler_info *compiler_info, struct vk_pipeline_cache *cache,
                                 struct radv_shader_stage *stages)
{
   VkShaderStageFlags misses = 0;

   if (!compiler_info->enable_nir_cache)
      return 0;

   for (unsigned s = 0; s < MESA_VULKAN_SHADER_STAGES; s++) {
      /* NIR might already have been imported from a library. */
      if (stages[s].stage == MESA_SHADER_NONE || stages[s].nir)
         continue;

      int64_t stage_start = os_time_get_nano();

      const struct radv_spirv_to_nir_options options = radv_get_graphics_spirv_to_nir_options(&stages[s]);
      blake3_hash key;

      radv_hash_graphics_spirv_to_nir(key, compiler_info, &stages[s], &options);
      stages[s].nir = radv_pipeline_cache_lookup_nir(compiler_info, cache, s, key);
      if (!stages[s].nir)
         misses |= mesa_to_vk_shader_stage(s);

      stages[s].feedback.duration += os_time_get_nano() - stage_start;
   }

   return misses;
}

void
radv_graphics_shaders_insert_nir(const struct radv_compiler_info *compiler_info, struct vk_pipeline_cache *cache,
                                 struct radv_shader_stage *stages, VkShaderStageFlags nir_cache_misses)
{
   if (!compiler_info->enable_nir_cache)
      return;

   radv_foreach_stage (s, nir_cache_misses) {
      int64_t stage_start = os_time_get_nano();

      const struct radv_spirv_to_nir_options options = radv_get_graphics_spirv_to_nir_options(&stages[s]);
      blake3_hash key;

      radv_hash_graphics_spirv_to_nir(key, compiler_info, &stages[s], &options);
      radv_pipeline_cache_insert_nir(compiler_info, cache, key, stages[s].nir);

      stages[s].feedback.duration += os_time_get_nano() - stage_start;
   }
}

struct nir_shader *
radv_pipeline_cache_handle_to_nir(const struct radv_compiler_info *compiler_info,
                                  struct vk_pipeline_cache_object *object)
{
   struct blob_reader blob;
   struct vk_raw_data_cache_object *nir_object = container_of(object, struct vk_raw_data_cache_object, base);
   blob_reader_init(&blob, nir_object->data, nir_object->data_size);
   nir_shader *nir = nir_deserialize(NULL, NULL, &blob);

   if (blob.overrun) {
      ralloc_free(nir);
      return NULL;
   }
   nir->options = &compiler_info->nir_options[nir->info.stage];

   return nir;
}

struct vk_pipeline_cache_object *
radv_pipeline_cache_create_nir_handle(struct radv_device *device, const uint8_t *blake3, const void *data, size_t size)
{
   struct vk_raw_data_cache_object *object =
      vk_raw_data_cache_object_create(&device->vk, blake3, BLAKE3_KEY_LEN, data, size);
   return object ? &object->base : NULL;
}

struct vk_pipeline_cache_object *
radv_pipeline_cache_nir_to_handle(struct radv_device *device, struct nir_shader *nir, const uint8_t *blake3)
{
   struct blob blob;
   blob_init(&blob);
   nir_serialize(&blob, nir, true);

   if (blob.out_of_memory) {
      blob_finish(&blob);
      return NULL;
   }

   struct vk_pipeline_cache_object *object =
      radv_pipeline_cache_create_nir_handle(device, blake3, blob.data, blob.size);
   blob_finish(&blob);

   return object;
}

struct vk_pipeline_cache_object *
radv_pipeline_cache_insert_nir_handle(struct radv_device *device, struct vk_pipeline_cache *cache,
                                      struct vk_pipeline_cache_object *object)
{
   if (radv_is_cache_disabled(&device->compiler_info, cache))
      return object;

   if (!cache)
      cache = device->mem_cache;

   return vk_pipeline_cache_add_object(cache, object);
}

VkResult
radv_pipeline_cache_get_binaries(struct radv_device *device, const VkAllocationCallbacks *pAllocator,
                                 const unsigned char *blake3, struct util_dynarray *pipeline_binaries,
                                 uint32_t *num_binaries, bool *found_in_internal_cache)
{
   struct vk_pipeline_cache *cache = device->mem_cache;
   VkResult result;

   *found_in_internal_cache = false;

   if (radv_is_cache_disabled(&device->compiler_info, cache))
      return VK_SUCCESS;

   struct vk_pipeline_cache_object *object =
      vk_pipeline_cache_lookup_object(cache, blake3, BLAKE3_KEY_LEN, &radv_pipeline_ops, NULL);
   if (!object)
      return VK_SUCCESS;

   struct radv_pipeline_cache_object *pipeline_obj = container_of(object, struct radv_pipeline_cache_object, base);

   bool complete = true;
   bool is_rt = false;
   for (unsigned i = 0; i < pipeline_obj->num_shaders; i++) {
      if (mesa_shader_stage_is_rt(pipeline_obj->shaders[i]->info.stage)) {
         is_rt = true;
         break;
      }
   }

   if (is_rt) {
      struct radv_ray_tracing_pipeline_cache_data *data = pipeline_obj->data;
      struct radv_shader *traversal_shader = NULL;
      unsigned idx = 0;

      if (data->has_traversal_shader)
         traversal_shader = pipeline_obj->shaders[idx++];

      for (unsigned i = 0; i < data->num_stages; i++) {
         const struct radv_ray_tracing_stage_cache_data *stage_data = &data->stages[i];
         struct vk_pipeline_cache_object *nir = NULL;
         struct radv_shader *shader = NULL;

         if (stage_data->has_shader)
            shader = pipeline_obj->shaders[idx++];

         if (data->is_library)
            nir = radv_pipeline_cache_lookup_nir_handle(&device->compiler_info, cache, data->stages[i].blake3);

         result = radv_create_pipeline_binary_from_rt_shader(device, pAllocator, shader, false, data->stages[i].blake3,
                                                             &stage_data->info, stage_data->stack_size, nir,
                                                             pipeline_binaries, num_binaries);

         if (data->is_library)
            complete &= nir != NULL;

         if (nir)
            vk_pipeline_cache_object_unref(&device->vk, nir);

         if (result != VK_SUCCESS)
            goto fail;
      }

      if (traversal_shader) {
         result = radv_create_pipeline_binary_from_rt_shader(device, pAllocator, traversal_shader, true,
                                                             traversal_shader->hash, NULL, 0, NULL, pipeline_binaries,
                                                             num_binaries);
         if (result != VK_SUCCESS)
            goto fail;
      }
   } else {
      struct radv_shader *gs_copy_shader = NULL;
      const struct radv_bc250_pipeline_plan *plan = device->bc250_env.pipeline_plan &&
         pipeline_obj->data_size == sizeof(struct radv_bc250_pipeline_plan) ? pipeline_obj->data : NULL;
      const unsigned private_shaders = plan && (plan->flags & RADV_BC250_PLAN_TASK) ? 2 : 0;
      if (plan && (!radv_bc250_pipeline_plan_valid(plan) || pipeline_obj->num_shaders <= private_shaders)) {
         result = VK_ERROR_FEATURE_NOT_PRESENT;
         goto fail;
      }
      const unsigned graphics_shaders = pipeline_obj->num_shaders - private_shaders;

      for (unsigned i = 0; i < graphics_shaders; i++) {
         struct radv_shader *shader = pipeline_obj->shaders[i];
         mesa_shader_stage s = shader->info.stage;

         if (s == MESA_SHADER_VERTEX && i > 0) {
            /* The GS copy-shader is a VS placed after all other stages */
            gs_copy_shader = shader;
         } else {
            result =
               radv_create_pipeline_binary_from_shader(device, pAllocator, shader, pipeline_binaries, num_binaries);
            if (result != VK_SUCCESS)
               goto fail;
         }
      }

      if (gs_copy_shader) {
         result = radv_create_pipeline_binary_from_shader(device, pAllocator, gs_copy_shader, pipeline_binaries,
                                                          num_binaries);
         if (result != VK_SUCCESS)
            goto fail;
      }
      if (plan) {
         result = radv_create_pipeline_binary_from_bc250_plan(device, pAllocator, plan,
            private_shaders ? pipeline_obj->shaders[graphics_shaders] : NULL,
            private_shaders ? pipeline_obj->shaders[graphics_shaders + 1] : NULL,
            pipeline_binaries, num_binaries);
         if (result != VK_SUCCESS)
            goto fail;
      }
   }

   *found_in_internal_cache = complete;

fail:
   vk_pipeline_cache_object_unref(&device->vk, &pipeline_obj->base);
   return result;
}
