# Copyright © 2017 Intel Corporation
# SPDX-License-Identifier: MIT
# Changes for Nagi (amdgpu-wddm): Copyright (c) 2026 D-Ogi. PolyForm Noncommercial License 1.0.0, see NOTICE.

radv_tracepoints = custom_target(
  'radv_tracepoints.[ch]',
  input: ['radv_tracepoints.py', vk_api_xml],
  output: ['radv_tracepoints.c', 'radv_entrypoint_tracepoints.c', 'radv_tracepoints_perfetto.h', 'radv_tracepoints.h'],
  command: [
    prog_python, '@INPUT0@',
    '--import-path', mesa_python_path,
    '--src','@OUTPUT0@',
    '--entrypoints-src', '@OUTPUT1@',
    '--perfetto-hdr', '@OUTPUT2@',
    '--hdr', '@OUTPUT3@',
    '--xml', '@INPUT1@',
  ],
  depend_files: u_trace_py,
)

idep_radv_tracepoints = declare_dependency(
  sources: radv_tracepoints,
)

radv_entrypoints_gen_command = [
  prog_python, '@INPUT0@', '--xml', '@INPUT1@', '--proto', '--weak',
  '--out-h', '@OUTPUT0@', '--out-c', '@OUTPUT1@', vulkan_gen_beta_arg,
]

radv_entrypoints_gen_command += [
  # RADV entrypooints
  '--prefix', 'radv',

  # Tracing layer entrypoints
  '--device-prefix', 'sqtt',
  '--device-prefix', 'rra',
  '--device-prefix', 'rmv',
  '--device-prefix', 'ctx_roll',
  '--device-prefix', 'utrace',

  # Command buffer annotation layer entrypoints
  '--device-prefix', 'annotate',
]

radv_entrypoints = custom_target(
  'radv_entrypoints',
  input : [vk_entrypoints_gen, vk_api_xml],
  output : ['radv_entrypoints.h', 'radv_entrypoints.c'],
  command : radv_entrypoints_gen_command,
  depend_files : vk_entrypoints_gen_depend_files,
)

radv_drirc = custom_target(
  'radv_drirc',
  input  : [files('radv_drirc_gen.py'), drirc_gen, '00-radv-defaults.conf', '01-radv-performance.conf'],
  output : ['radv_drirc.c', 'radv_drirc.h'],
  command : [
    prog_python, '@INPUT0@',
    '--import-path', join_paths(dir_source_root, 'src/util'),
    '--drirc-src', '@OUTPUT0@',
    '--drirc-hdr', '@OUTPUT1@',
    '--validate', '@INPUT2@', '@INPUT3@',
  ],
)

inc_radv_winsys_common = include_directories('winsys/common')

libradv_files = files(
  'bvh/bvh_defines.h',
  'layers/radv_app_workarounds.c',
  'layers/radv_ctx_roll_layer.c',
  'layers/radv_rmv_layer.c',
  'layers/radv_rra_layer.c',
  'layers/radv_sqtt_layer.c',
  'layers/radv_utrace_layer.c',
  'meta/radv_meta.c',
  'meta/radv_meta.h',
  'meta/radv_meta_astc_decode.c',
  'meta/radv_meta_blit.c',
  'meta/radv_meta_blit2d.c',
  'meta/radv_meta_buffer.c',
  'meta/radv_meta_bufimage.c',
  'meta/radv_meta_clear.c',
  'meta/radv_meta_clear_hiz.c',
  'meta/radv_meta_copy.c',
  'meta/radv_meta_copy_indirect_cs.c',
  'meta/radv_meta_copy_indirect_fs.c',
  'meta/radv_meta_copy_vrs_htile.c',
  'meta/radv_meta_cs_blit.c',
  'meta/radv_meta_dcc_retile.c',
  'meta/radv_meta_decompress.c',
  'meta/radv_meta_etc_decode.c',
  'meta/radv_meta_fast_clear.c',
  'meta/radv_meta_fmask_expand.c',
  'meta/radv_meta_resolve.c',
  'meta/radv_meta_resolve_fs.c',
  'nir/radv_meta_nir.c',
  'nir/radv_meta_nir.h',
  'nir/radv_nir.h',
  'nir/radv_nir_export_multiview.c',
  'nir/radv_nir_lower_abi.c',
  'nir/radv_nir_lower_call_abi.c',
  'nir/radv_nir_lower_cooperative_matrix.c',
  'nir/radv_nir_lower_descriptors.c',
  'nir/radv_nir_lower_null_shadow_tex.c',
  'nir/radv_nir_lower_point_rounding.c',
  'nir/radv_nir_lower_fs_barycentric.c',
  'nir/radv_nir_lower_fs_intrinsics.c',
  'nir/radv_nir_lower_hit_attrib_derefs.c',
  'nir/radv_nir_lower_hit_objects.c',
  'nir/radv_nir_lower_immediate_samplers.c',
  'nir/radv_nir_lower_intrinsics_early.c',
  'nir/radv_nir_lower_io.c',
  'nir/radv_nir_lower_opt_fs_frag_pos.c',
  'nir/radv_nir_lower_primitive_shading_rate.c',
  'nir/radv_nir_lower_sw_vrs.c',
  'nir/radv_nir_lower_printf.c',
  'nir/radv_nir_lower_ray_queries.c',
  'nir/radv_nir_lower_vs_inputs.c',
  'nir/radv_nir_opt_tid_function.c',
  'nir/radv_nir_remap_color_attachment.c',
  'nir/radv_nir_rt_common.c',
  'nir/radv_nir_rt_stage_common.c',
  'nir/radv_nir_rt_stage_cps.c',
  'nir/radv_nir_optimize.c',
  'nir/radv_nir_rt_stage_functions.c',
  'nir/radv_nir_rt_stage_monolithic.c',
  'nir/radv_nir_rt_traversal_shader.c',
  'tools/radv_debug_hang.c',
  'tools/radv_debug_hang.h',
  'tools/radv_debug_nir.c',
  'tools/radv_debug_nir.h',
  'tools/radv_debug.c',
  'tools/radv_debug.h',
  'tools/radv_rmv.c',
  'tools/radv_rmv.h',
  'tools/radv_rra_gfx10_3.c',
  'tools/radv_rra_gfx12.c',
  'tools/radv_rra.c',
  'tools/radv_rra.h',
  'tools/radv_spm.c',
  'tools/radv_spm.h',
  'tools/radv_sqtt.c',
  'tools/radv_sqtt.h',
  'winsys/common/radv_winsys_bo.h',
  'radv_acceleration_structure.c',
  'radv_android.c',
  'radv_android.h',
  'radv_anti_lag.c',
  'radv_buffer.c',
  'radv_bc250.c',
  'radv_bc250_idx.c',
  'radv_bc250_idx_cost.c',
  'radv_bc250_mesh_contract.c',
  'radv_bc250_refusal.c',
  'radv_bc250_surface.c',
  'radv_bc250_surface.h',
  'radv_buffer.h',
  'radv_buffer_view.c',
  'radv_buffer_view.h',
  'radv_cmd_buffer.c',
  'radv_cmd_buffer.h',
  'radv_cp_dma.c',
  'radv_cp_dma.h',
  'radv_cp_reg_shadowing.c',
  'radv_cp_reg_shadowing.h',
  'radv_cs.c',
  'radv_cs.h',
  'radv_device.c',
  'radv_device.h',
  'radv_device_memory.c',
  'radv_device_memory.h',
  'radv_host_import.h',
  'radv_descriptors.c',
  'radv_descriptors.h',
  'radv_descriptor_pool.c',
  'radv_descriptor_pool.h',
  'radv_descriptor_set.c',
  'radv_descriptor_set.h',
  'radv_descriptor_update_template.c',
  'radv_descriptor_update_template.h',
  'radv_dgc.c',
  'radv_bc250_dgc.c',
  'radv_dgc.h',
  'radv_event.c',
  'radv_event.h',
  'radv_formats.c',
  'radv_formats.h',
  'radv_graphics_state.c',
  'radv_graphics_state.h',
  'radv_host_image_copy.c',
  'radv_image.c',
  'radv_image.h',
  'radv_image_view.c',
  'radv_image_view.h',
  'radv_instance.c',
  'radv_instance.h',
  'radv_perfcounter.c',
  'radv_physical_device.c',
  'radv_pipeline.c',
  'radv_pipeline.h',
  'radv_pipeline_binary.c',
  'radv_pipeline_binary.h',
  'radv_pipeline_cache.c',
  'radv_pipeline_cache.h',
  'radv_pipeline_compute.c',
  'radv_pipeline_compute.h',
  'radv_pipeline_graphics.c',
  'radv_pipeline_layout.c',
  'radv_pipeline_layout.h',
  'radv_pipeline_rt.c',
  'radv_pipeline_rt.h',
  'radv_ps_front_face.h',
  'radv_queue.c',
  'radv_queue.h',
  'radv_radeon_winsys.h',
  'radv_sampler.c',
  'radv_sampler.h',
  'radv_sdma.c',
  'radv_sdma.h',
  'radv_shader.c',
  'radv_shader.h',
  'radv_shader_args.c',
  'radv_shader_args.h',
  'radv_shader_compute.c',
  'radv_shader_compute.h',
  'radv_shader_graphics.c',
  'radv_shader_graphics.h',
  'radv_shader_info.c',
  'radv_shader_info.h',
  'radv_shader_object.c',
  'radv_shader_object.h',
  'radv_query.c',
  'radv_query.h',
  'radv_video.c',
  'radv_video.h',
  'radv_video_enc.c',
  'radv_wsi.c',
  'radv_wsi.h',
)

if not with_platform_windows
  libradv_files += files(
    'winsys/amdgpu/radv_amdgpu_bo.c',
    'winsys/amdgpu/radv_amdgpu_bo.h',
    'winsys/amdgpu/radv_amdgpu_cs.c',
    'winsys/amdgpu/radv_amdgpu_cs.h',
    'winsys/amdgpu/radv_amdgpu_winsys.c',
    'winsys/amdgpu/radv_amdgpu_winsys.h',
    'winsys/amdgpu/radv_amdgpu_winsys_public.h',
  )
endif

radv_deps = []

# Automatic no-output16 path (radv_no16.h), in both flavours.
libradv_files += files(
  'nir/radv_nir_no16.c',
  'nir/radv_nir_no16.h',
  'radv_no16.h',
)

if with_vulkan_dx
  libradv_files += files(
    'winsys/wddm2/radv_wddm2_bo.c',
    'winsys/wddm2/radv_wddm2_bo.h',
    'winsys/wddm2/radv_wddm2_budget.h',
    'winsys/wddm2/radv_wddm2_cs.c',
    'winsys/wddm2/radv_wddm2_cs.h',
    'winsys/wddm2/radv_wddm2_winsys.c',
    'winsys/wddm2/radv_wddm2_winsys_public.h',
    'winsys/wddm2/radv_wddm2_wsi.c',
    'winsys/wddm2/radv_wddm2_wsi.h',
  )
  radv_deps += dep_dxheaders
endif

radv_with_llvm_backend = amd_with_llvm and not with_mesa_ndebug

if radv_with_llvm_backend
  libradv_files += files(
    'radv_llvm_helper.cpp',
    'radv_llvm_helper.h',
    'radv_nir_to_llvm.c',
    'radv_nir_to_llvm.h',
  )
endif

subdir('bvh')

subdir('layers')

radv_flags = cc.get_supported_arguments(['-Wimplicit-fallthrough', '-Wshadow'])
radv_flags += '-DRADV_LLVM_BACKEND=@0@'.format(radv_with_llvm_backend.to_int())

if with_amdgpu_virtio
  radv_flags += '-DHAVE_AMDGPU_VIRTIO'
endif

if with_amd_rdp
  radv_flags += '-DRADV_SUPPORT_RDP'
endif

if with_platform_x11
  radv_deps += dep_xcb_dri3
endif

if with_platform_wayland
  radv_deps += dep_wayland_client
endif

if with_xlib_lease
  radv_deps += [dep_xlib_xrandr]
endif

if with_platform_android
  radv_deps += dep_android
endif

radv_build_id = get_option('radv-build-id')
if radv_build_id != ''
  radv_flags += '-DRADV_BUILD_ID_OVERRIDE="' + radv_build_id + '"'
endif

radv_u_trace = get_option('radv-u_trace')
if radv_u_trace
  radv_flags += '-DRADV_U_TRACE=1'
endif

radv_link_args = [ld_args_build_id, ld_args_bsymbolic, ld_args_gc_sections, vulkan_icd_link_args]
radv_vscrt_link_args = []
if cc.get_argument_syntax() == 'msvc'
  # Keep the other C runtime out of the link: a static archive may still name it as a default library.
  if get_option('b_vscrt') in ['mt', 'mtd', 'static_from_buildtype']
    radv_vscrt_link_args += ['/NODEFAULTLIB:msvcrt.lib']
  else
    radv_vscrt_link_args += ['/NODEFAULTLIB:libcmt.lib']
  endif
  radv_link_args += radv_vscrt_link_args
endif
radv_link_args += mesa_win32_dll_entry_link_args

if with_platform_windows
  # MinGW appears to link a dynamic version implicitly which is not desired for cross builds
  radv_deps += cc.find_library('winpthread', static: true, required: false)
endif

libvulkan_radeon = shared_library(
  'vulkan_radeon',
  [libradv_files, radv_entrypoints, radv_drirc, sha1_h, bvh_spv, radv_annotate_layer],
  vs_module_defs : vulkan_api_def,
  include_directories : [
    inc_include, inc_src, inc_amd, inc_amd_common, inc_amd_common_llvm, inc_radv_winsys_common,
    inc_util, inc_virtio_gpu
  ],
  link_with : [
    libamd_common, libamd_common_llvm, libamd_common_rdp, libamdgpu_addrlib,
    libmesa_win32_dll_entry,
  ],
  dependencies : [
    dep_llvm, dep_libdrm_amdgpu, dep_thread, dep_elf, dep_dl, dep_m,
    dep_valgrind, radv_deps, idep_aco,
    idep_mesautil, idep_nir, idep_vulkan_util, idep_vulkan_wsi,
    idep_vulkan_runtime, idep_amd_generated_headers, idep_xmlconfig,
    idep_radv_tracepoints,
  ],
  c_args : [no_override_init_args, radv_flags, c_msvc_compat_args],
  cpp_args : [radv_flags, cpp_msvc_compat_args],
  link_args : radv_link_args,
  link_depends : vulkan_icd_link_depends,
  gnu_symbol_visibility : 'hidden',
  name_prefix : host_machine.system() == 'windows' ? '' : [],
  install : true,
)

if with_symbols_check
  test(
    'radv symbols check',
    symbols_check,
    args : [
      '--lib', libvulkan_radeon,
      '--symbols-file', vulkan_icd_symbols,
      '--ignore-symbol', 'ac_init_shared_llvm_once',
      symbols_check_args,
    ],
    suite : ['amd'],
  )
endif

icd_file_name = libname_prefix + 'vulkan_radeon.' + libname_suffix

icd_command = [
  prog_python, '@INPUT0@',
  '--api-version', '1.4', '--xml', '@INPUT1@',
  '--sizeof-pointer', sizeof_pointer,
  '--icd-lib-path', vulkan_icd_lib_path,
  '--icd-filename', icd_file_name,
  '--out', '@OUTPUT@',
]
if with_platform_windows
  icd_command += '--use-backslash'
endif

radeon_icd = custom_target(
  'radeon_icd',
  input : [vk_icd_gen, vk_api_xml],
  output : 'radeon_icd.' + vulkan_manifest_suffix,
  command : icd_command,
  build_by_default : true,
  install_dir : with_vulkan_icd_dir,
  install_tag : 'runtime',
  install : true,
)

_dev_icdname = 'radeon_devenv_icd.@0@.json'.format(host_machine.cpu())
_dev_icd = custom_target(
  'radeon_devenv_icd',
  input : [vk_icd_gen, vk_api_xml],
  output : _dev_icdname,
  command : [
    prog_python, '@INPUT0@',
    '--api-version', '1.4', '--xml', '@INPUT1@',
    '--sizeof-pointer', sizeof_pointer,
    '--icd-lib-path', meson.current_build_dir(),
    '--icd-filename', icd_file_name,
    '--out', '@OUTPUT@',
  ],
  build_by_default : true,
)

devenv.append('VK_DRIVER_FILES', _dev_icd.full_path())

if with_radv_tests
  test(
    'radv_perspective_offset_test',
    executable(
      'radv_perspective_offset_test',
      files('nir/radv_nir_lower_fs_barycentric.c', 'nir/radv_nir_lower_io.c',
            'tests/radv_nir_perspective_offset_test.c'),
      include_directories : [inc_include, inc_src, inc_amd, inc_amd_common,
                             inc_compiler, include_directories('nir', '../compiler')],
      link_with : [libamd_common],
      dependencies : [dep_thread, idep_nir, idep_mesautil, idep_vulkan_runtime_headers,
                      idep_amd_generated_headers],
    ),
    suite : ['compiler', 'nir'],
  )
  test(
    'radv_tests',
    executable(
      'radv_tests',
      files(
        'nir/radv_nir_lower_hit_attrib_derefs.c',
        'nir/radv_nir_lower_opt_fs_frag_pos.c',
        'tests/radv_nir_lower_hit_attrib_derefs_tests.cpp',
        'tests/radv_nir_lower_opt_fs_frag_pos_tests.cpp',
        'tests/helpers.cpp',
        'tests/helpers.h',
        'tests/drirc.cpp',
        'tests/misc.cpp',
      ),
      cpp_args : [cpp_msvc_compat_args],
      gnu_symbol_visibility : 'hidden',
      include_directories : [
        inc_include,
        inc_src,
        inc_amd,
        inc_amd_common,
        inc_compiler,
        inc_util,
        include_directories('.'),
      ],
      link_with  : [ libamd_common, libvulkan_radeon, libamdgpu_noop_drm_shim ],
      dependencies : [dep_llvm, dep_thread, idep_gtest, idep_nir, idep_mesautil, idep_vulkan_util_headers],
    ),
    suite : ['compiler', 'nir'],
    protocol : 'gtest',
    env : [
      'LD_PRELOAD=@0@'.format(libamdgpu_noop_drm_shim.full_path()),
      'AMDGPU_GPU_ID=navi21',
    ],
  )
endif

# These NIR and dispatch contracts do not need DRM or a GPU. Keep them runnable
# on the Windows build host as well as on Linux.
if with_tests
  test(
    'radv_ray_query_cull_mask',
    executable(
      'radv_ray_query_cull_mask',
      files('nir/tests/ray_query_cull_mask_test.cpp'),
      cpp_args : [cpp_msvc_compat_args],
      include_directories : [inc_include, inc_src, inc_compiler, inc_util],
      dependencies : [dep_thread, idep_nir, idep_mesautil],
    ),
    suite : ['compiler', 'nir'],
  )
  test(
    'radv_ray_query_lowering',
    executable(
      'radv_ray_query_lowering',
      files('nir/tests/ray_query_lowering_test.c',
            'nir/radv_nir_lower_ray_queries.c', 'nir/radv_nir_rt_common.c'),
      c_args : [radv_flags, c_msvc_compat_args],
      include_directories : [inc_include, inc_src, inc_amd, inc_amd_common, inc_radv_winsys_common,
                             inc_compiler, inc_util, include_directories('.', 'nir', '../compiler')],
      link_with : [libamd_common],
      dependencies : [dep_thread, idep_nir, idep_mesautil, idep_vulkan_runtime_headers,
                      idep_amd_generated_headers, idep_vulkan_util_headers, idep_vulkan_wsi_headers, radv_deps],
    ),
    suite : ['compiler', 'nir'],
    timeout : 3,
  )
  test(
    'radv_bc250_indirect_test',
    executable(
      'radv_bc250_indirect_test',
      files('tests/radv_bc250_indirect_test.c'),
      c_args : [c_msvc_compat_args],
      include_directories : [include_directories('.')],
      dependencies : [idep_mesautil],
    ),
    suite : ['amd', 'bc250'],
    timeout : 3,
  )
  test(
    'radv_bc250_dgc_push_test',
    executable(
      'radv_bc250_dgc_push_test',
      files('tests/radv_bc250_dgc_push_test.c'),
      c_args : [c_msvc_compat_args],
      include_directories : [include_directories('.')],
      dependencies : [idep_mesautil],
    ),
    suite : ['amd', 'bc250'],
    timeout : 3,
  )
  test(
    'radv_bc250_dgc_query_test',
    executable(
      'radv_bc250_dgc_query_test',
      files('tests/radv_bc250_dgc_query_test.c'),
      c_args : [c_msvc_compat_args],
      include_directories : [include_directories('.')],
      dependencies : [idep_mesautil],
    ),
    suite : ['amd', 'bc250'],
    timeout : 3,
  )
  test(
    'radv_predicated_transfers_test',
    executable(
      'radv_predicated_transfers_test',
      files('tests/radv_predicated_transfers_test.c'),
      c_args : [c_msvc_compat_args],
      include_directories : [inc_include, include_directories('.')],
      dependencies : [idep_mesautil],
    ),
    suite : ['amd', 'bc250'],
    timeout : 3,
  )
  test(
    'radv_nggc_clip_cull_test',
    executable(
      'radv_nggc_clip_cull_test',
      files('tests/radv_nggc_clip_cull_test.c'),
      c_args : [radv_flags, c_msvc_compat_args],
      include_directories : [inc_include, inc_src, inc_amd, inc_amd_common, inc_radv_winsys_common,
                             inc_compiler, inc_util, include_directories('.', 'nir', '../compiler')],
      dependencies : [dep_thread, idep_nir, idep_mesautil, idep_vulkan_runtime_headers,
                      idep_amd_generated_headers, idep_vulkan_util_headers, idep_vulkan_wsi_headers, radv_deps],
    ),
    suite : ['amd', 'bc250'],
    timeout : 3,
  )
  test(
    'radv_ps_front_face_test',
    executable(
      'radv_ps_front_face_test',
      files('tests/radv_ps_front_face_test.c'),
      c_args : [c_msvc_compat_args],
      include_directories : [inc_include],
      dependencies : [idep_mesautil],
    ),
    suite : ['amd'],
    timeout : 3,
  )
  if with_vulkan_dx
    test(
      'radv_wddm2_budget_test',
      executable(
        'radv_wddm2_budget_test',
        files('winsys/wddm2/tests/radv_wddm2_budget_test.c'),
        c_args : [c_msvc_compat_args],
        include_directories : [include_directories('.')],
        dependencies : [idep_mesautil],
      ),
      suite : ['amd'],
      timeout : 3,
    )
    test(
      'radv_wddm2_wsi_route_test',
      executable(
        'radv_wddm2_wsi_route_test',
        files('winsys/wddm2/tests/radv_wddm2_wsi_route_test.c'),
        c_args : [c_msvc_compat_args],
        include_directories : [inc_include, include_directories('.')],
        dependencies : [idep_mesautil],
      ),
      suite : ['amd'],
      timeout : 3,
    )
    test(
      'radv_wddm2_app_settings_test',
      executable(
        'radv_wddm2_app_settings_test',
        files('winsys/wddm2/tests/radv_wddm2_app_settings_test.c'),
        c_args : [c_msvc_compat_args],
        include_directories : [inc_include, include_directories('.')],
        dependencies : [idep_mesautil],
      ),
      suite : ['amd'],
      timeout : 3,
    )
    test(
      'radv_wddm2_phoenix_caps_test',
      executable(
        'radv_wddm2_phoenix_caps_test',
        files('winsys/wddm2/tests/radv_wddm2_phoenix_caps_test.c'),
        c_args : [c_msvc_compat_args],
        include_directories : [inc_include, inc_src, inc_amd, inc_amd_common, include_directories('.')],
        link_with : [libamd_common],
        dependencies : [idep_mesautil, idep_amd_generated_headers],
      ),
      suite : ['amd'],
      timeout : 3,
    )
    test(
      'radv_wddm2_open_refusal_test',
      executable(
        'radv_wddm2_open_refusal_test',
        [files('winsys/wddm2/tests/radv_wddm2_open_refusal_test.c', 'winsys/wddm2/radv_wddm2_winsys.c'), radv_drirc[1], radv_entrypoints[0]],
        c_args : [c_msvc_compat_args],
        include_directories : [
          include_directories('winsys/wddm2/tests/open_refusal_mock', '.', 'winsys/wddm2', 'nir', '../compiler'),
          inc_include, inc_src, inc_amd, inc_amd_common, inc_radv_winsys_common,
          inc_compiler, inc_util,
        ],
        link_with : [libamd_common],
        dependencies : [dep_dxheaders, idep_mesautil, idep_amd_generated_headers, idep_vulkan_util,
                        idep_vulkan_runtime_headers, idep_vulkan_wsi_headers, idep_nir_headers],
      ),
      suite : ['amd'],
      timeout : 5,
    )
  endif
  test(
    'radv_compute_border_color_test',
    executable(
      'radv_compute_border_color_test',
      files('tests/radv_compute_border_color_test.c'),
      c_args : [radv_flags, c_msvc_compat_args],
      include_directories : [inc_include, inc_src, inc_amd, inc_amd_common, inc_radv_winsys_common,
                             inc_compiler, inc_util, include_directories('.', 'nir', '../compiler')],
      link_with : [libamd_common],
      dependencies : [dep_thread, idep_nir, idep_mesautil, idep_vulkan_runtime_headers,
                      idep_amd_generated_headers, idep_vulkan_util_headers, idep_vulkan_wsi_headers, radv_deps],
    ),
    suite : ['amd'],
    timeout : 3,
  )
  test(
    'radv_d3d_sample_shading_test',
    executable(
      'radv_d3d_sample_shading_test',
      [files('tests/radv_d3d_sample_shading_test.c'), radv_drirc],
      c_args : [radv_flags, c_msvc_compat_args],
      include_directories : [inc_include, inc_src, inc_amd, inc_amd_common, inc_radv_winsys_common,
                             inc_compiler, inc_util, include_directories('.', 'nir', '../compiler')],
      link_with : [libamd_common],
      dependencies : [dep_thread, idep_nir, idep_mesautil, idep_xmlconfig, idep_vulkan_runtime_headers,
                      idep_amd_generated_headers, idep_vulkan_util_headers, idep_vulkan_wsi_headers, radv_deps],
    ),
    suite : ['amd'],
    timeout : 3,
  )
  test(
    'radv_pgp_so_table_test',
    executable(
      'radv_pgp_so_table_test',
      files('tests/radv_pgp_so_table_test.c'),
      c_args : [radv_flags, c_msvc_compat_args],
      include_directories : [inc_include, inc_src, inc_amd, inc_amd_common],
      dependencies : [idep_mesautil],
    ),
    suite : ['amd'],
    timeout : 3,
  )
  test(
    'ac_sampler_prt_test',
    executable(
      'ac_sampler_prt_test',
      files('tests/ac_sampler_prt_test.c'),
      c_args : [radv_flags, c_msvc_compat_args],
      include_directories : [inc_include, inc_src, inc_amd, inc_amd_common],
      link_with : [libamd_common],
      dependencies : [dep_thread, idep_mesautil, idep_amd_generated_headers],
    ),
    suite : ['amd'],
    timeout : 3,
  )
  test(
    'radv_spirv_fail_test',
    executable(
      'radv_spirv_fail_test',
      files('tests/radv_spirv_fail_test.c'),
      c_args : [radv_flags, c_msvc_compat_args],
      include_directories : [inc_include, inc_src, inc_compiler, inc_util],
      dependencies : [dep_thread, idep_vtn, idep_nir, idep_mesautil],
    ),
    suite : ['amd'],
    timeout : 3,
  )
  test(
    'radv_gs_multistream_test',
    executable(
      'radv_gs_multistream_test',
      files('tests/radv_gs_multistream_test.c', 'radv_shader_info.c'),
      c_args : [radv_flags, c_msvc_compat_args],
      include_directories : [inc_include, inc_src, inc_amd, inc_amd_common, inc_radv_winsys_common,
                             inc_compiler, inc_util, include_directories('.', 'nir', '../compiler')],
      link_with : [libamd_common],
      dependencies : [dep_thread, idep_nir, idep_mesautil, idep_vulkan_runtime_headers,
                      idep_amd_generated_headers, idep_vulkan_util_headers, idep_vulkan_wsi_headers, radv_deps],
    ),
    suite : ['amd'],
    timeout : 5,
  )
  test(
    'radv_depth_copy_and_planar_test',
    executable(
      'radv_depth_copy_and_planar_test',
      files('tests/radv_depth_copy_and_planar_test.c', 'radv_image_view.c'),
      c_args : [radv_flags, c_msvc_compat_args],
      include_directories : [inc_include, inc_src, inc_amd, inc_amd_common, inc_radv_winsys_common,
                             inc_compiler, inc_util, include_directories('.', 'nir', '../compiler')],
      link_with : [libamd_common],
      dependencies : [dep_thread, idep_nir, idep_mesautil, idep_vulkan_runtime,
                      idep_amd_generated_headers, idep_vulkan_util, idep_vulkan_wsi_headers, radv_deps],
    ),
    suite : ['amd'],
    timeout : 5,
  )
  test(
    'radv_msaa_center_sample_locs_test',
    executable(
      'radv_msaa_center_sample_locs_test',
      files('tests/radv_msaa_center_sample_locs_test.c', 'radv_image_view.c'),
      c_args : [radv_flags, c_msvc_compat_args],
      include_directories : [inc_include, inc_src, inc_amd, inc_amd_common, inc_radv_winsys_common,
                             inc_compiler, inc_util, include_directories('.', 'nir', '../compiler')],
      link_with : [libamd_common],
      dependencies : [dep_thread, idep_nir, idep_mesautil, idep_vulkan_runtime,
                      idep_amd_generated_headers, idep_vulkan_util, idep_vulkan_wsi_headers, radv_deps],
    ),
    suite : ['compiler', 'nir', 'amd'],
    timeout : 5,
  )
  test(
    'radv_96bit_cs_blit_test',
    executable(
      'radv_96bit_cs_blit_test',
      files('tests/radv_96bit_cs_blit_test.c'),
      c_args : [radv_flags, c_msvc_compat_args],
      include_directories : [inc_include, inc_src, inc_amd, inc_amd_common, inc_radv_winsys_common,
                             inc_compiler, inc_util, include_directories('.', 'nir', '../compiler')],
      link_with : [libamd_common],
      dependencies : [dep_thread, idep_nir, idep_mesautil, idep_vulkan_runtime_headers,
                      idep_amd_generated_headers, idep_vulkan_util_headers, idep_vulkan_wsi_headers, radv_deps],
    ),
    suite : ['amd'],
    timeout : 5,
  )
  test(
    'radv_point_rounding_test',
    executable(
      'radv_point_rounding_test',
      files('nir/radv_nir_lower_point_rounding.c', 'tests/radv_nir_point_rounding_test.c'),
      c_args : [radv_flags, c_msvc_compat_args],
      include_directories : [inc_include, inc_src, inc_amd, inc_amd_common, inc_radv_winsys_common,
                             inc_compiler, inc_util, include_directories('.', 'nir', '../compiler')],
      link_with : [libamd_common],
      dependencies : [dep_thread, idep_nir, idep_mesautil, idep_vulkan_runtime_headers,
                      idep_amd_generated_headers, idep_vulkan_util_headers, idep_vulkan_wsi_headers, radv_deps],
    ),
    suite : ['compiler', 'nir', 'amd'],
    timeout : 5,
  )
  test(
    'radv_nir_null_shadow_tex_test',
    executable(
      'radv_nir_null_shadow_tex_test',
      files('nir/radv_nir_lower_null_shadow_tex.c', 'tests/radv_nir_null_shadow_tex_test.c'),
      c_args : [radv_flags, c_msvc_compat_args],
      include_directories : [inc_include, inc_src, inc_amd, inc_amd_common,
                             inc_compiler, include_directories('.', 'nir')],
      link_with : [libamd_common],
      dependencies : [dep_thread, idep_nir, idep_mesautil, idep_amd_generated_headers],
    ),
    suite : ['compiler', 'nir', 'amd'],
    timeout : 5,
  )
  test(
    'radv_aco_fdiv64_test',
    executable(
      'radv_aco_fdiv64_test',
      files('tests/radv_aco_fdiv64_test.cpp'),
      cpp_args : [radv_flags, cpp_msvc_compat_args],
      include_directories : [inc_include, inc_src, inc_amd, inc_amd_common,
                             inc_compiler, inc_util, include_directories('.', '../compiler')],
      link_with : [libamd_common],
      dependencies : [dep_thread, idep_aco, idep_nir, idep_mesautil, idep_amd_generated_headers],
    ),
    suite : ['compiler', 'amd'],
    timeout : 10,
  )
  test(
    'radv_dgc_rt_test',
    executable(
      'radv_dgc_rt_test',
      files('tests/radv_dgc_rt_test.c'),
      c_args : [radv_flags, c_msvc_compat_args],
      include_directories : [inc_include, inc_src, inc_amd, inc_amd_common, inc_radv_winsys_common,
                             inc_compiler, inc_util, include_directories('.', 'nir', '../compiler')],
      link_with : [libamd_common],
      dependencies : [dep_thread, idep_nir, idep_mesautil, idep_vulkan_runtime,
                      idep_amd_generated_headers, idep_vulkan_util, idep_vulkan_wsi_headers, radv_deps],
    ),
    suite : ['compiler', 'nir', 'amd'],
    timeout : 5,
  )
  test(
    'radv_descriptor_heap_reentry_test',
    executable(
      'radv_descriptor_heap_reentry_test',
      files('tests/radv_descriptor_heap_reentry_test.c'),
      c_args : [radv_flags, c_msvc_compat_args],
      include_directories : [inc_include, inc_src, inc_amd, inc_amd_common, inc_radv_winsys_common,
                             inc_compiler, inc_util, include_directories('.', 'nir', '../compiler')],
      link_with : [libamd_common],
      dependencies : [dep_thread, idep_nir, idep_mesautil, idep_vulkan_runtime,
                      idep_amd_generated_headers, idep_vulkan_util, idep_vulkan_wsi_headers, radv_deps],
    ),
    suite : ['compiler', 'nir', 'amd'],
    timeout : 5,
  )
  test(
    'radv_rtas_tools_vis_test',
    executable(
      'radv_rtas_tools_vis_test',
      [files('tests/radv_rtas_tools_vis_test.c'), bvh_spv],
      c_args : [radv_flags, c_msvc_compat_args],
      include_directories : [inc_include, inc_src, inc_amd, inc_amd_common,
                             inc_compiler, inc_util, include_directories('.', 'bvh')],
      link_with : [libvulkan_radeon],
      dependencies : [dep_thread, idep_vtn, idep_nir, idep_mesautil, idep_vulkan_runtime_headers],
    ),
    suite : ['amd'],
    timeout : 5,
  )
  test(
    'radv_mesh_query_and_split_test',
    executable(
      'radv_mesh_query_and_split_test',
      files('tests/radv_mesh_query_and_split_test.c'),
      objects : libvulkan_radeon.extract_all_objects(recursive : false),
      c_args : [radv_flags, c_msvc_compat_args],
      include_directories : [inc_include, inc_src, inc_amd, inc_amd_common, inc_radv_winsys_common,
                             inc_compiler, inc_util, include_directories('.', 'nir', '../compiler')],
      link_with : [libamd_common, libamd_common_llvm, libamd_common_rdp, libamdgpu_addrlib],
      dependencies : [dep_llvm, dep_libdrm_amdgpu, dep_thread, dep_elf, dep_dl, dep_m,
                      dep_valgrind, radv_deps, idep_aco,
                      idep_mesautil, idep_nir, idep_vulkan_util, idep_vulkan_wsi,
                      idep_vulkan_runtime, idep_amd_generated_headers, idep_xmlconfig],
    ),
    suite : ['compiler', 'nir', 'amd', 'bc250'],
    timeout : 10,
  )
  test(
    'radv_unbound_descriptor_test',
    executable(
      'radv_unbound_descriptor_test',
      files('tests/radv_unbound_descriptor_test.c'),
      objects : libvulkan_radeon.extract_all_objects(recursive : false),
      c_args : [radv_flags, c_msvc_compat_args],
      include_directories : [inc_include, inc_src, inc_amd, inc_amd_common, inc_radv_winsys_common,
                             inc_compiler, inc_util, include_directories('.', 'nir', '../compiler')],
      link_with : [libamd_common, libamd_common_llvm, libamd_common_rdp, libamdgpu_addrlib],
      dependencies : [dep_llvm, dep_libdrm_amdgpu, dep_thread, dep_elf, dep_dl, dep_m,
                      dep_valgrind, radv_deps, idep_aco,
                      idep_mesautil, idep_nir, idep_vulkan_util, idep_vulkan_wsi,
                      idep_vulkan_runtime, idep_amd_generated_headers, idep_xmlconfig],
    ),
    suite : ['compiler', 'nir', 'amd'],
    timeout : 10,
  )
  test(
    'radv_push_data_test',
    executable(
      'radv_push_data_test',
      files('tests/radv_push_data_test.c'),
      objects : libvulkan_radeon.extract_all_objects(recursive : false),
      c_args : [radv_flags, c_msvc_compat_args],
      include_directories : [inc_include, inc_src, inc_amd, inc_amd_common, inc_radv_winsys_common,
                             inc_compiler, inc_util, include_directories('.', 'nir', '../compiler')],
      link_with : [libamd_common, libamd_common_llvm, libamd_common_rdp, libamdgpu_addrlib],
      dependencies : [dep_llvm, dep_libdrm_amdgpu, dep_thread, dep_elf, dep_dl, dep_m,
                      dep_valgrind, radv_deps, idep_aco,
                      idep_mesautil, idep_nir, idep_vulkan_util, idep_vulkan_wsi,
                      idep_vulkan_runtime, idep_amd_generated_headers, idep_xmlconfig],
    ),
    suite : ['compiler', 'nir', 'amd'],
    timeout : 10,
  )
  test(
    'radv_bc250_surface_query_test',
    executable(
      'radv_bc250_surface_query_test',
      files('tests/radv_bc250_surface_query_test.c'),
      objects : libvulkan_radeon.extract_all_objects(recursive : false),
      c_args : [radv_flags, c_msvc_compat_args],
      include_directories : [inc_include, inc_src, inc_amd, inc_amd_common, inc_radv_winsys_common,
                             inc_compiler, inc_util, include_directories('.', 'nir', '../compiler')],
      link_with : [libamd_common, libamd_common_llvm, libamd_common_rdp, libamdgpu_addrlib],
      dependencies : [dep_llvm, dep_libdrm_amdgpu, dep_thread, dep_elf, dep_dl, dep_m,
                      dep_valgrind, radv_deps, idep_aco,
                      idep_mesautil, idep_nir, idep_vulkan_util, idep_vulkan_wsi,
                      idep_vulkan_runtime, idep_amd_generated_headers, idep_xmlconfig],
    ),
    suite : ['amd', 'bc250'],
    timeout : 60,
  )
  test(
    'radv_sw_vrs_test',
    executable(
      'radv_sw_vrs_test',
      files('tests/radv_sw_vrs_test.c'),
      objects : libvulkan_radeon.extract_all_objects(recursive : false),
      c_args : [radv_flags, c_msvc_compat_args],
      include_directories : [inc_include, inc_src, inc_amd, inc_amd_common, inc_radv_winsys_common,
                             inc_compiler, inc_util, include_directories('.', 'nir', '../compiler')],
      link_with : [libamd_common, libamd_common_llvm, libamd_common_rdp, libamdgpu_addrlib],
      dependencies : [dep_llvm, dep_libdrm_amdgpu, dep_thread, dep_elf, dep_dl, dep_m,
                      dep_valgrind, radv_deps, idep_aco,
                      idep_mesautil, idep_nir, idep_vulkan_util, idep_vulkan_wsi,
                      idep_vulkan_runtime, idep_amd_generated_headers, idep_xmlconfig],
    ),
    suite : ['compiler', 'nir', 'amd', 'bc250'],
    timeout : 10,
  )
  test(
    'radv_fs_peephole_licm_test',
    executable(
      'radv_fs_peephole_licm_test',
      files('tests/radv_fs_peephole_licm_test.c'),
      objects : libvulkan_radeon.extract_all_objects(recursive : false),
      c_args : [radv_flags, c_msvc_compat_args],
      include_directories : [inc_include, inc_src, inc_amd, inc_amd_common, inc_radv_winsys_common,
                             inc_compiler, inc_util, include_directories('.', 'nir', '../compiler')],
      link_with : [libamd_common, libamd_common_llvm, libamd_common_rdp, libamdgpu_addrlib],
      dependencies : [dep_llvm, dep_libdrm_amdgpu, dep_thread, dep_elf, dep_dl, dep_m,
                      dep_valgrind, radv_deps, idep_aco,
                      idep_mesautil, idep_nir, idep_vulkan_util, idep_vulkan_wsi,
                      idep_vulkan_runtime, idep_amd_generated_headers, idep_xmlconfig],
    ),
    suite : ['compiler', 'nir', 'amd'],
    timeout : 10,
  )
  test(
    'radv_tc_compat_htile_test',
    executable(
      'radv_tc_compat_htile_test',
      files('tests/radv_tc_compat_htile_test.c'),
      objects : libvulkan_radeon.extract_all_objects(recursive : false),
      c_args : [radv_flags, c_msvc_compat_args],
      include_directories : [inc_include, inc_src, inc_amd, inc_amd_common, inc_radv_winsys_common,
                             inc_compiler, inc_util, include_directories('.', 'nir', '../compiler')],
      link_with : [libamd_common, libamd_common_llvm, libamd_common_rdp, libamdgpu_addrlib],
      dependencies : [dep_llvm, dep_libdrm_amdgpu, dep_thread, dep_elf, dep_dl, dep_m,
                      dep_valgrind, radv_deps, idep_aco,
                      idep_mesautil, idep_nir, idep_vulkan_util, idep_vulkan_wsi,
                      idep_vulkan_runtime, idep_amd_generated_headers, idep_xmlconfig],
    ),
    suite : ['amd'],
    timeout : 10,
  )
  test(
    'radv_depth_1d_and_sparse_test',
    executable(
      'radv_depth_1d_and_sparse_test',
      files('tests/radv_depth_1d_and_sparse_test.c'),
      objects : libvulkan_radeon.extract_all_objects(recursive : false),
      c_args : [radv_flags, c_msvc_compat_args],
      include_directories : [inc_include, inc_src, inc_amd, inc_amd_common, inc_radv_winsys_common,
                             inc_compiler, inc_util, include_directories('.', 'nir', '../compiler')],
      link_with : [libamd_common, libamd_common_llvm, libamd_common_rdp, libamdgpu_addrlib],
      dependencies : [dep_llvm, dep_libdrm_amdgpu, dep_thread, dep_elf, dep_dl, dep_m,
                      dep_valgrind, radv_deps, idep_aco,
                      idep_mesautil, idep_nir, idep_vulkan_util, idep_vulkan_wsi,
                      idep_vulkan_runtime, idep_amd_generated_headers, idep_xmlconfig],
    ),
    suite : ['amd', 'bc250'],
    timeout : 10,
  )
  test(
    'radv_barrier_track_cp_write_test',
    executable(
      'radv_barrier_track_cp_write_test',
      files('tests/radv_barrier_track_cp_write_test.c'),
      objects : libvulkan_radeon.extract_all_objects(recursive : false),
      c_args : [radv_flags, c_msvc_compat_args],
      include_directories : [inc_include, inc_src, inc_amd, inc_amd_common, inc_radv_winsys_common,
                             inc_compiler, inc_util, include_directories('.', 'nir', '../compiler')],
      link_with : [libamd_common, libamd_common_llvm, libamd_common_rdp, libamdgpu_addrlib],
      dependencies : [dep_llvm, dep_libdrm_amdgpu, dep_thread, dep_elf, dep_dl, dep_m,
                      dep_valgrind, radv_deps, idep_aco,
                      idep_mesautil, idep_nir, idep_vulkan_util, idep_vulkan_wsi,
                      idep_vulkan_runtime, idep_amd_generated_headers, idep_xmlconfig],
    ),
    suite : ['amd', 'bc250'],
    timeout : 10,
  )
  if with_vulkan_dx
    test(
      'radv_wddm2_history_buffer_test',
      executable(
        'radv_wddm2_history_buffer_test',
        files('tests/radv_wddm2_history_buffer_test.c'),
        objects : libvulkan_radeon.extract_all_objects(recursive : false),
        c_args : [radv_flags, c_msvc_compat_args],
        include_directories : [inc_include, inc_src, inc_amd, inc_amd_common, inc_radv_winsys_common,
                               inc_compiler, inc_util, include_directories('.', 'nir', '../compiler')],
        link_with : [libamd_common, libamd_common_llvm, libamd_common_rdp, libamdgpu_addrlib],
        dependencies : [dep_llvm, dep_libdrm_amdgpu, dep_thread, dep_elf, dep_dl, dep_m,
                        dep_valgrind, radv_deps, idep_aco,
                        idep_mesautil, idep_nir, idep_vulkan_util, idep_vulkan_wsi,
                        idep_vulkan_runtime, idep_amd_generated_headers, idep_xmlconfig],
      ),
      suite : ['amd', 'bc250'],
      timeout : 10,
    )
    test(
      'radv_wddm2_written_primaries_test',
      executable(
        'radv_wddm2_written_primaries_test',
        files('tests/radv_wddm2_written_primaries_test.c'),
        objects : libvulkan_radeon.extract_all_objects(recursive : false),
        c_args : [radv_flags, c_msvc_compat_args],
        include_directories : [inc_include, inc_src, inc_amd, inc_amd_common, inc_radv_winsys_common,
                               inc_compiler, inc_util, include_directories('.', 'nir', '../compiler')],
        link_with : [libamd_common, libamd_common_llvm, libamd_common_rdp, libamdgpu_addrlib],
        dependencies : [dep_llvm, dep_libdrm_amdgpu, dep_thread, dep_elf, dep_dl, dep_m,
                        dep_valgrind, radv_deps, idep_aco,
                        idep_mesautil, idep_nir, idep_vulkan_util, idep_vulkan_wsi,
                        idep_vulkan_runtime, idep_amd_generated_headers, idep_xmlconfig],
      ),
      suite : ['amd', 'bc250'],
      timeout : 30,
    )
    test(
      'radv_bc250_idx_dynamic_desc_test',
      executable(
        'radv_bc250_idx_dynamic_desc_test',
        files('tests/radv_bc250_idx_dynamic_desc_test.c'),
        objects : libvulkan_radeon.extract_all_objects(recursive : false),
        c_args : [radv_flags, c_msvc_compat_args],
        include_directories : [inc_include, inc_src, inc_amd, inc_amd_common, inc_radv_winsys_common,
                               inc_compiler, inc_util, include_directories('.', 'nir', '../compiler')],
        link_with : [libamd_common, libamd_common_llvm, libamd_common_rdp, libamdgpu_addrlib],
        dependencies : [dep_llvm, dep_libdrm_amdgpu, dep_thread, dep_elf, dep_dl, dep_m,
                        dep_valgrind, radv_deps, idep_aco,
                        idep_mesautil, idep_nir, idep_vulkan_util, idep_vulkan_wsi,
                        idep_vulkan_runtime, idep_amd_generated_headers, idep_xmlconfig],
      ),
      suite : ['amd', 'bc250'],
      timeout : 30,
    )
    test(
      'radv_wddm2_gfx11_prep_test',
      executable(
        'radv_wddm2_gfx11_prep_test',
        files('tests/radv_wddm2_gfx11_prep_test.c'),
        objects : libvulkan_radeon.extract_all_objects(recursive : false),
        c_args : [radv_flags, c_msvc_compat_args],
        include_directories : [inc_include, inc_src, inc_amd, inc_amd_common, inc_radv_winsys_common,
                               inc_compiler, inc_util, include_directories('.', 'nir', '../compiler')],
        link_with : [libamd_common, libamd_common_llvm, libamd_common_rdp, libamdgpu_addrlib],
        dependencies : [dep_llvm, dep_libdrm_amdgpu, dep_thread, dep_elf, dep_dl, dep_m,
                        dep_valgrind, radv_deps, idep_aco,
                        idep_mesautil, idep_nir, idep_vulkan_util, idep_vulkan_wsi,
                        idep_vulkan_runtime, idep_amd_generated_headers, idep_xmlconfig],
      ),
      suite : ['amd'],
      timeout : 10,
    )
    test(
      'radv_wddm2_pipeline_sync_test',
      executable(
        'radv_wddm2_pipeline_sync_test',
        files('tests/radv_wddm2_pipeline_sync_test.c'),
        objects : libvulkan_radeon.extract_all_objects(recursive : false),
        c_args : [radv_flags, c_msvc_compat_args],
        include_directories : [inc_include, inc_src, inc_amd, inc_amd_common, inc_radv_winsys_common,
                               inc_compiler, inc_util, include_directories('.', 'nir', '../compiler')],
        link_with : [libamd_common, libamd_common_llvm, libamd_common_rdp, libamdgpu_addrlib],
        dependencies : [dep_llvm, dep_libdrm_amdgpu, dep_thread, dep_elf, dep_dl, dep_m,
                        dep_valgrind, radv_deps, idep_aco,
                        idep_mesautil, idep_nir, idep_vulkan_util, idep_vulkan_wsi,
                        idep_vulkan_runtime, idep_amd_generated_headers, idep_xmlconfig],
      ),
      suite : ['amd', 'bc250'],
      timeout : 10,
    )
    test(
      'radv_wddm2_conditional_loop_test',
      executable(
        'radv_wddm2_conditional_loop_test',
        files('tests/radv_wddm2_conditional_loop_test.c'),
        objects : libvulkan_radeon.extract_all_objects(recursive : false),
        c_args : [radv_flags, c_msvc_compat_args],
        include_directories : [inc_include, inc_src, inc_amd, inc_amd_common, inc_radv_winsys_common,
                               inc_compiler, inc_util, include_directories('.', 'nir', '../compiler')],
        link_with : [libamd_common, libamd_common_llvm, libamd_common_rdp, libamdgpu_addrlib],
        dependencies : [dep_llvm, dep_libdrm_amdgpu, dep_thread, dep_elf, dep_dl, dep_m,
                        dep_valgrind, radv_deps, idep_aco,
                        idep_mesautil, idep_nir, idep_vulkan_util, idep_vulkan_wsi,
                        idep_vulkan_runtime, idep_amd_generated_headers, idep_xmlconfig],
      ),
      suite : ['amd', 'bc250'],
      timeout : 10,
    )
    test(
      'radv_wddm2_vcn_test',
      executable(
        'radv_wddm2_vcn_test',
        files('winsys/wddm2/tests/radv_wddm2_vcn_test.c'),
        objects : libvulkan_radeon.extract_all_objects(recursive : false),
        c_args : [radv_flags, c_msvc_compat_args],
        include_directories : [inc_include, inc_src, inc_amd, inc_amd_common, inc_radv_winsys_common,
                               inc_compiler, inc_util, include_directories('.', 'nir', '../compiler')],
        link_with : [libamd_common, libamd_common_llvm, libamd_common_rdp, libamdgpu_addrlib],
        dependencies : [dep_llvm, dep_libdrm_amdgpu, dep_thread, dep_elf, dep_dl, dep_m,
                        dep_valgrind, radv_deps, idep_aco,
                        idep_mesautil, idep_nir, idep_vulkan_util, idep_vulkan_wsi,
                        idep_vulkan_runtime, idep_amd_generated_headers, idep_xmlconfig],
      ),
      suite : ['amd'],
      timeout : 10,
    )
  endif
  test(
    'radv_omm_build_skip_test',
    executable(
      'radv_omm_build_skip_test',
      files('tests/radv_omm_build_skip_test.c'),
      objects : libvulkan_radeon.extract_all_objects(recursive : false),
      c_args : [radv_flags, c_msvc_compat_args],
      include_directories : [inc_include, inc_src, inc_amd, inc_amd_common, inc_radv_winsys_common,
                             inc_compiler, inc_util, include_directories('.', 'nir', '../compiler')],
      link_with : [libamd_common, libamd_common_llvm, libamd_common_rdp, libamdgpu_addrlib],
      dependencies : [dep_llvm, dep_libdrm_amdgpu, dep_thread, dep_elf, dep_dl, dep_m,
                      dep_valgrind, radv_deps, idep_aco,
                      idep_mesautil, idep_nir, idep_vulkan_util, idep_vulkan_wsi,
                      idep_vulkan_runtime, idep_amd_generated_headers, idep_xmlconfig],
    ),
    suite : ['amd', 'bc250'],
    timeout : 10,
  )
  test(
    'radv_aco_mad24_test',
    executable(
      'radv_aco_mad24_test',
      files('tests/radv_aco_mad24_test.c'),
      objects : libvulkan_radeon.extract_all_objects(recursive : false),
      c_args : [radv_flags, c_msvc_compat_args],
      include_directories : [inc_include, inc_src, inc_amd, inc_amd_common, inc_radv_winsys_common,
                             inc_compiler, inc_util, include_directories('.', 'nir', '../compiler')],
      link_with : [libamd_common, libamd_common_llvm, libamd_common_rdp, libamdgpu_addrlib],
      dependencies : [dep_llvm, dep_libdrm_amdgpu, dep_thread, dep_elf, dep_dl, dep_m,
                      dep_valgrind, radv_deps, idep_aco,
                      idep_mesautil, idep_nir, idep_vtn, idep_vulkan_util, idep_vulkan_wsi,
                      idep_vulkan_runtime, idep_amd_generated_headers, idep_xmlconfig],
    ),
    suite : ['compiler', 'nir', 'amd'],
    timeout : 60,
  )
  test(
    'radv_cmat_ip_table_test',
    executable(
      'radv_cmat_ip_table_test',
      files('tests/radv_cmat_ip_table_test.c'),
      objects : libvulkan_radeon.extract_all_objects(recursive : false),
      c_args : [radv_flags, c_msvc_compat_args],
      include_directories : [inc_include, inc_src, inc_amd, inc_amd_common, inc_radv_winsys_common,
                             inc_compiler, inc_util, include_directories('.', 'nir', '../compiler')],
      link_with : [libamd_common, libamd_common_llvm, libamd_common_rdp, libamdgpu_addrlib],
      dependencies : [dep_llvm, dep_libdrm_amdgpu, dep_thread, dep_elf, dep_dl, dep_m,
                      dep_valgrind, radv_deps, idep_aco,
                      idep_mesautil, idep_nir, idep_vulkan_util, idep_vulkan_wsi,
                      idep_vulkan_runtime, idep_amd_generated_headers, idep_xmlconfig],
    ),
    suite : ['compiler', 'nir', 'amd'],
    timeout : 120,
  )
  test(
    'radv_bc250_refusal_test',
    executable(
      'radv_bc250_refusal_test',
      files('tests/radv_bc250_refusal_test.c'),
      objects : libvulkan_radeon.extract_all_objects(recursive : false),
      c_args : [radv_flags, c_msvc_compat_args],
      include_directories : [inc_include, inc_src, inc_amd, inc_amd_common, inc_radv_winsys_common,
                             inc_compiler, inc_util, include_directories('.', 'nir', '../compiler')],
      link_with : [libamd_common, libamd_common_llvm, libamd_common_rdp, libamdgpu_addrlib],
      dependencies : [dep_llvm, dep_libdrm_amdgpu, dep_thread, dep_elf, dep_dl, dep_m,
                      dep_valgrind, radv_deps, idep_aco,
                      idep_mesautil, idep_nir, idep_vulkan_util, idep_vulkan_wsi,
                      idep_vulkan_runtime, idep_amd_generated_headers, idep_xmlconfig],
    ),
    suite : ['amd', 'bc250'],
    timeout : 10,
  )
  # The CPU NIR interpreter reports unsupported operations with exceptions.
  bc250_test_cpp_args = cpp_msvc_compat_args
  if cc.get_argument_syntax() == 'msvc'
    bc250_test_cpp_args += ['/U_HAS_EXCEPTIONS', '/D_HAS_EXCEPTIONS=1']
  endif
  test(
    'radv_bc250_contract_tests',
    executable(
      'radv_bc250_contract_tests',
      files(
        'radv_bc250_mesh_contract.c',
        'radv_bc250_idx.c',
        'radv_bc250_idx_cost.c',
        'tests/radv_bc250_dgc_table_tests.cpp',
        'tests/radv_bc250_dispatch_tests.cpp',
        'tests/radv_bc250_idx_cost_tests.cpp',
        'tests/radv_bc250_idx_prune_tests.cpp',
        'tests/radv_bc250_idx_tests.cpp',
        'tests/radv_bc250_mesh_contract_tests.cpp',
        'tests/radv_bc250_primitive_tests.cpp',
        'tests/radv_bc250_vrs_tests.cpp',
      ),
      cpp_args : [bc250_test_cpp_args],
      include_directories : [inc_include, inc_src, inc_amd, inc_amd_common,
                             inc_compiler, inc_util, include_directories('.')],
      dependencies : [dep_thread, idep_gtest, idep_nir, idep_mesautil,
                      idep_vulkan_util_headers],
    ),
    suite : ['compiler', 'nir', 'bc250'],
    protocol : 'gtest',
  )
  if host_machine.system() == 'windows' and cc.get_argument_syntax() == 'msvc'
    radv_detach_fixed_dll = shared_library(
      'radv_wddm2_dll_detach_fixed',
      files('tests/radv_wddm2_dll_detach_helper.c'),
      include_directories : [inc_include, inc_src, inc_util],
      link_with : [libmesa_win32_dll_entry],
      dependencies : [dep_thread, idep_mesautil],
      c_args : [c_msvc_compat_args],
      link_args : [radv_vscrt_link_args, mesa_win32_dll_entry_link_args],
      name_prefix : '',
    )
    radv_detach_unpatched_dll = shared_library(
      'radv_wddm2_dll_detach_unpatched',
      files('tests/radv_wddm2_dll_detach_helper.c'),
      include_directories : [inc_include, inc_src, inc_util],
      dependencies : [dep_thread, idep_mesautil],
      c_args : [c_msvc_compat_args],
      link_args : [radv_vscrt_link_args],
      name_prefix : '',
    )
    radv_detach_test_exe = executable(
      'radv_wddm2_dll_detach_test',
      files('tests/radv_wddm2_dll_detach_test.c'),
      include_directories : [inc_include, inc_src],
      dependencies : [idep_mesautil],
      c_args : [c_msvc_compat_args],
      link_args : [radv_vscrt_link_args],
    )
    test(
      'radv_wddm2_dll_detach_test',
      radv_detach_test_exe,
      depends : [libvulkan_radeon, radv_detach_fixed_dll, radv_detach_unpatched_dll],
      suite : ['amd', 'bc250'],
      timeout : 30,
    )
  endif
endif
