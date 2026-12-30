# Copyright © Microsoft Corporation
# SPDX-License-Identifier: MIT

gallium_wgl_link_args = [mesa_win32_dll_entry_link_args]

if with_unified_zink_wgl_d3d10
  wgl_def = custom_target(
    'gallium_wgl_d3d10.def',
    input: 'gallium_wgl_d3d10.def.in',
    output : 'gallium_wgl_d3d10.def',
    command : gen_vs_module_defs_normal_command,
  )
  gallium_wgl_sources = ['wgl.c', 'zink_d3d10/d3d10_gdi.c']
  gallium_wgl_includes = [
    inc_include, inc_src, inc_mesa, inc_gallium, inc_gallium_aux, inc_wgl,
    inc_d3d10umd_zink, inc_gallium_winsys, inc_gallium_winsys_sw, inc_gallium_drivers, inc_winddk,
  ]
  gallium_wgl_link_whole = [libwgl, libd3d10umd_zink]
  gallium_wgl_deps = [
    dep_ws2_32, idep_nir, idep_vtn, idep_xmlconfig, idep_mesautil, driver_swrast,
    driver_d3d12, driver_zink, winsys_d3d12_wgl,
  ]
else
  wgl_def = custom_target(
    'gallium_wgl.def',
    input: 'gallium_wgl.def.in',
    output : 'gallium_wgl.def',
    command : gen_vs_module_defs_normal_command,
  )
  gallium_wgl_sources = ['wgl.c']
  gallium_wgl_includes = [
    inc_include, inc_src, inc_mesa, inc_gallium, inc_gallium_aux, inc_wgl,
    inc_gallium_winsys, inc_gallium_winsys_sw, inc_gallium_drivers,
  ]
  gallium_wgl_link_whole = [libwgl]
  gallium_wgl_deps = [
    dep_ws2_32, idep_nir, idep_mesautil, driver_swrast,
    driver_d3d12, driver_zink, winsys_d3d12_wgl,
  ]
endif

gallium_wgl_name = get_option('gallium-wgl-dll-name')
if with_unified_zink_wgl_d3d10 and gallium_wgl_name == 'libgallium_wgl' and get_option('gallium-d3d10-dll-name') != 'libgallium_d3d10'
  gallium_wgl_name = get_option('gallium-d3d10-dll-name')
endif

libgallium_wgl = shared_library(
  gallium_wgl_name,
  gallium_wgl_sources,
  vs_module_defs : wgl_def,
  include_directories : gallium_wgl_includes,
  link_whole : gallium_wgl_link_whole,
  link_with : [
    libgallium, libglsl, libmesa, libwsgdi, libglapi_bridge, libglapi, libgalliumvl_stub,
    libmesa_win32_dll_entry,
  ],
  dependencies : gallium_wgl_deps,
  link_args : gallium_wgl_link_args,
  name_prefix : '',
  install : true,
)
libgallium_wgl_build_dir = meson.current_build_dir()

shared_glapi_lib = libgallium_wgl

if with_unified_zink_wgl_d3d10
  zink_d3d10_test_includes = [
    inc_include, inc_src, inc_gallium, inc_gallium_aux, inc_d3d10umd_zink,
    inc_gallium_winsys, inc_gallium_winsys_sw, inc_gallium_drivers, inc_winddk,
  ]
  zink_d3d10_test_link_with = [libd3d10umd_zink, libgallium, libwsgdi, libgalliumvl_stub]
  zink_d3d10_test_deps = [
    dep_ws2_32, idep_nir, idep_vtn, idep_xmlconfig, driver_swrast, driver_zink, idep_mesautil,
  ]

  executable('bc250_open_resource_test',
    ['zink_d3d10/bc250_open_resource_test.cpp', 'zink_d3d10/d3d10_gdi.c'],
    include_directories: zink_d3d10_test_includes,
    link_with: zink_d3d10_test_link_with,
    dependencies: zink_d3d10_test_deps)

  executable('bc250_ensure_surface_test',
    ['zink_d3d10/bc250_ensure_surface_test.cpp', 'zink_d3d10/d3d10_gdi.c'],
    include_directories: zink_d3d10_test_includes,
    link_with: zink_d3d10_test_link_with,
    dependencies: zink_d3d10_test_deps)

  executable('bc250_present_mpo_test',
    ['zink_d3d10/bc250_present_mpo_test.cpp', 'zink_d3d10/d3d10_gdi.c'],
    include_directories: zink_d3d10_test_includes,
    link_with: zink_d3d10_test_link_with,
    dependencies: zink_d3d10_test_deps)

  bc250_unified_zink_test = executable('bc250_unified_zink_test',
    ['zink_d3d10/bc250_unified_zink_test.c'],
    dependencies: [cc.find_library('user32'), idep_mesautil])

  if with_tests
    test('bc250_unified_zink',
      bc250_unified_zink_test,
      args: [libgallium_wgl.full_path()],
      depends: [libgallium_wgl],
      suite: ['wgl'])
  endif
endif

if with_tests and host_machine.system() == 'windows' and cc.get_argument_syntax() == 'msvc' and with_gallium_softpipe
  wgl_opengl32_sim_dll = shared_library(
    'wgl_opengl32_sim',
    files('tests/wgl_opengl32_sim.c'),
    c_args : [c_msvc_compat_args],
    include_directories : [inc_include, inc_src, inc_wgl],
    name_prefix : '',
    install : false,
  )

  wgl_dll_detach_test = executable(
    'wgl_dll_detach_test',
    files('tests/wgl_dll_detach_test.c'),
    c_args : [c_msvc_compat_args],
    include_directories : [
      inc_include, inc_src, inc_mesa, inc_gallium, inc_gallium_aux, inc_wgl,
    ],
    dependencies : [cc.find_library('user32'), cc.find_library('gdi32'), idep_nir_headers, idep_mesautil],
    install : false,
  )

  test(
    'wgl_dll_detach',
    wgl_dll_detach_test,
    args : [libgallium_wgl.full_path(), wgl_opengl32_sim_dll.full_path()],
    depends : [libgallium_wgl, wgl_opengl32_sim_dll],
    suite : ['wgl'],
  )
endif
