/* SPDX-License-Identifier: MIT */
/* Included by radv_pipeline_graphics.c and by unit tests exercising the exact
 * GPL library linking and lazy-FS lifetime logic under concurrency.
 */

static struct radv_shader *
radv_bc250_vrs_from_library(struct radv_device *device, const struct radv_bc250_sw_vrs_lazy *lazy, uint16_t route,
                            bool *declined_benign)
{
   struct vk_pipeline_cache *mem_cache = device->mem_cache;
   struct radv_shader *fs = NULL;
   const void *nir_data = lazy->serialized_nir;
   size_t nir_size = lazy->serialized_nir_size;
   struct vk_pipeline_cache_object *looked_up_nir = NULL;

   if (declined_benign)
      *declined_benign = false;

   if (!nir_data && lazy->nir_cache_obj) {
      struct vk_raw_data_cache_object *raw = container_of(lazy->nir_cache_obj, struct vk_raw_data_cache_object, base);
      nir_data = raw->data;
      nir_size = raw->data_size;
   } else if (!nir_data && !device->compiler_info.cache_disabled && mem_cache) {
      looked_up_nir = vk_pipeline_cache_lookup_object(
         mem_cache, lazy->sw_vrs_nir_blake3, sizeof(lazy->sw_vrs_nir_blake3), &vk_raw_data_cache_object_ops, NULL);
      if (looked_up_nir) {
         struct vk_raw_data_cache_object *raw = container_of(looked_up_nir, struct vk_raw_data_cache_object, base);
         nir_data = raw->data;
         nir_size = raw->data_size;
      }
   }

   if (nir_data && nir_size) {
      struct radv_bc250_sw_vrs_compile_input input = {
         .serialized_nir = nir_data,
         .serialized_nir_size = nir_size,
         .stage_key = lazy->stage_key,
         .layout = lazy->layout,
         .gfx_state = lazy->gfx_state,
         .rate_route = route,
      };
      memcpy(input.shader_blake3, lazy->shader_blake3, sizeof(input.shader_blake3));
      fs = radv_create_bc250_sw_vrs_fs(device, &input, declined_benign);
   }

   if (looked_up_nir)
      vk_pipeline_cache_object_unref(&device->vk, looked_up_nir);

   return fs;
}

static bool
radv_bc250_link_vrs(struct radv_device *device, struct radv_graphics_pipeline *pipeline, uint16_t route)
{
   if (route == RADV_RATE_NONE)
      return true;
   if (!device->compiler_info.bc250x.sw_vrs_tier2 || !pipeline->bc250_sw_vrs_lazy || route >= RADV_RATE_LIMIT)
      return false;
   bool declined_benign = false;
   pipeline->bc250_rate_fs = radv_bc250_vrs_from_library(device, pipeline->bc250_sw_vrs_lazy, route, &declined_benign);
   return pipeline->bc250_rate_fs != NULL || declined_benign;
}

struct radv_shader *
radv_graphics_pipeline_get_sw_vrs_fs(struct radv_device *device, struct radv_graphics_pipeline *pipeline)
{
   struct radv_bc250_sw_vrs_lazy *lazy = pipeline->bc250_sw_vrs_lazy;
   if (pipeline->bc250_rate_fs)
      return pipeline->bc250_rate_fs;
   if (!lazy)
      return NULL;

   if (likely(radv_bc250_acquire_load(&lazy->ready)))
      return lazy->fs;

   simple_mtx_lock(&lazy->mtx);
   if (radv_bc250_acquire_load(&lazy->ready)) {
      simple_mtx_unlock(&lazy->mtx);
      return lazy->fs;
   }

   struct radv_shader *fs = NULL;
   struct vk_pipeline_cache *mem_cache = device->mem_cache;

   /* Fast lookup of a previously compiled SW-VRS FS binary in the device cache. */
   if (!device->compiler_info.cache_disabled && mem_cache) {
      struct vk_pipeline_cache_object *hash_obj = vk_pipeline_cache_lookup_object(
         mem_cache, lazy->sw_vrs_fs_blake3, sizeof(lazy->sw_vrs_fs_blake3), &vk_raw_data_cache_object_ops, NULL);
      if (hash_obj) {
         struct vk_raw_data_cache_object *raw = container_of(hash_obj, struct vk_raw_data_cache_object, base);
         if (raw->data_size == sizeof(blake3_hash)) {
            struct vk_pipeline_cache_object *shader_obj =
               vk_pipeline_cache_lookup_object(mem_cache, raw->data, sizeof(blake3_hash), &radv_shader_ops, NULL);
            if (shader_obj)
               fs = container_of(shader_obj, struct radv_shader, base);
         }
         vk_pipeline_cache_object_unref(&device->vk, hash_obj);
      }
   }

   if (!fs) {
      fs = radv_bc250_vrs_from_library(device, lazy, RADV_RATE_NONE, NULL);

      if (fs && !device->compiler_info.cache_disabled && mem_cache) {
         struct vk_pipeline_cache_object *hash_obj = vk_pipeline_cache_create_and_insert_object(
            mem_cache, lazy->sw_vrs_fs_blake3, sizeof(lazy->sw_vrs_fs_blake3), fs->hash, sizeof(fs->hash),
            &vk_raw_data_cache_object_ops);
         if (hash_obj)
            vk_pipeline_cache_object_unref(&device->vk, hash_obj);
      }
   }

   /* Tier 2 producers can still link a private variant from this library. */
   if (!device->compiler_info.bc250x.sw_vrs_tier2) {
      free(lazy->serialized_nir);
      lazy->serialized_nir = NULL;
      lazy->serialized_nir_size = 0;
      if (lazy->nir_cache_obj) {
         vk_pipeline_cache_object_unref(&device->vk, lazy->nir_cache_obj);
         lazy->nir_cache_obj = NULL;
      }
   }

   lazy->fs = fs;
   radv_bc250_release_store(&lazy->ready, 1);
   simple_mtx_unlock(&lazy->mtx);
   return fs;
}
