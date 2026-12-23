# Copyright © 2017 Intel Corporation
# SPDX-License-Identifier: MIT
# Changes for Nagi (amdgpu-wddm): Copyright (c) 2026 D-Ogi. PolyForm Noncommercial License 1.0.0, see NOTICE.

files_vulkan_wsi = files('wsi_common.c')
links_vulkan_wsi = []
platform_deps = []

if dep_libdrm.found()
  files_vulkan_wsi += files('wsi_common_drm.c')
endif

if with_platform_x11
  files_vulkan_wsi += files('wsi_common_x11.c')
  links_vulkan_wsi += libloader_x11
  links_vulkan_wsi += libloader
endif

if with_platform_wayland
  files_vulkan_wsi += files('wsi_common_wayland.c')
  files_vulkan_wsi += wp_files['fifo-v1']
  files_vulkan_wsi += wp_files['commit-timing-v1']
  files_vulkan_wsi += wp_files['linux-dmabuf-v1']
  files_vulkan_wsi += wp_files['presentation-time']
  files_vulkan_wsi += wp_files['tearing-control-v1']
  links_vulkan_wsi += libloader_wayland_helper
  files_vulkan_wsi += wp_files['linux-drm-syncobj-v1']
  files_vulkan_wsi += wp_files['color-management-v1']
endif

if with_platform_windows
  files_vulkan_wsi += files('wsi_common_win32.cpp', 'wsi_win32_deadline.h')
  platform_deps += [dep_dxheaders, cc.find_library('dwmapi')]
  if with_tests
    win32_image_lifetime_source = custom_target(
      'wsi_win32_image_lifetime_source',
      input : ['wsi_common_win32.cpp', 'tests/wsi_win32_image_lifetime_test.py'],
      output : 'wsi_win32_image_lifetime_test.cpp',
      command : [prog_python, '@INPUT1@', '--source', '@INPUT0@', '--output', '@OUTPUT@'],
    )
    test('wsi_win32_image_lifetime', executable(
      'wsi_win32_image_lifetime_test', win32_image_lifetime_source,
      cpp_args : cpp.get_supported_arguments('-Wno-unused-parameter', '-Wno-missing-field-initializers'),
      dependencies : [idep_mesautil],
    ))
    test('wsi_win32_cpu_copy', executable(
      'wsi_win32_cpu_copy_test', 'tests/wsi_win32_cpu_copy_test.cpp',
      cpp_args : cpp.get_supported_arguments('-Wno-unused-parameter', '-Wno-missing-field-initializers'),
      dependencies : [idep_mesautil],
    ))
    test('wsi_win32_formats', executable(
      'wsi_win32_formats_test', 'tests/wsi_win32_formats_test.cpp',
      include_directories : [inc_include, inc_src],
      cpp_args : cpp.get_supported_arguments('-Wno-unused-parameter', '-Wno-missing-field-initializers'),
      dependencies : [idep_mesautil, dep_dxheaders],
    ))
    test('wsi_win32_iflip', executable(
      'wsi_win32_iflip_test', 'tests/wsi_win32_iflip_test.cpp',
      cpp_args : cpp.get_supported_arguments('-Wno-unused-parameter', '-Wno-missing-field-initializers'),
      dependencies : [idep_mesautil],
    ))
    test('wsi_win32_shared_fence', executable(
      'wsi_win32_shared_fence_test', 'tests/wsi_win32_shared_fence_test.cpp',
      cpp_args : cpp.get_supported_arguments('-Wno-unused-parameter', '-Wno-missing-field-initializers'),
      dependencies : [idep_mesautil],
    ))
  endif
else
  files_vulkan_wsi += files('wsi_common_headless.c')
endif

if with_platform_macos
  files_vulkan_wsi += files('wsi_common_metal.c', 'wsi_common_metal_layer.m')
endif

if with_platform_display
  files_vulkan_wsi += files('wsi_common_display.c')
endif

wsi_entrypoints = custom_target(
  'wsi_entrypoints',
  input : [vk_entrypoints_gen, vk_api_xml],
  output : ['wsi_common_entrypoints.h', 'wsi_common_entrypoints.c'],
  command : [
    prog_python, '@INPUT0@', '--xml', '@INPUT1@', '--proto', '--weak',
    '--out-h', '@OUTPUT0@', '--out-c', '@OUTPUT1@', '--prefix', 'wsi',
    vulkan_gen_beta_arg,
  ],
  depend_files : vk_entrypoints_gen_depend_files,
)

libvulkan_wsi = static_library(
  'vulkan_wsi',
  [files_vulkan_wsi, wsi_entrypoints],
  include_directories : [inc_include, inc_src],
  dependencies : [
    vulkan_wsi_deps, dep_libdrm, dep_libudev, idep_vulkan_util_headers,
    idep_vulkan_runtime_headers, idep_xmlconfig, idep_mesautil, platform_deps,
    idep_blake3
  ],
  link_with: links_vulkan_wsi,
  gnu_symbol_visibility : 'hidden',
  build_by_default : false,
)

idep_vulkan_wsi_headers = declare_dependency(
  sources : wsi_entrypoints[0],
  dependencies : idep_vulkan_wsi_defines,
  include_directories : include_directories('.')
)

# This is likely a bug in the Meson VS backend, as MSVC with ninja works fine.
# See this discussion here:
# https://gitlab.freedesktop.org/mesa/mesa/-/merge_requests/10506
if get_option('backend').startswith('vs')
  idep_vulkan_wsi = declare_dependency(
    link_with : libvulkan_wsi,
    dependencies : idep_vulkan_wsi_headers
  )
else
  idep_vulkan_wsi = declare_dependency(
    # Instruct users of this library to link with --whole-archive.  Otherwise,
    # our weak function overloads may not resolve properly.
    link_whole : libvulkan_wsi,
    dependencies : [
      idep_vulkan_wsi_headers, dep_libudev
    ]
  )
endif
