# Copyright © 2018 Valve Corporation
# SPDX-License-Identifier: MIT
# Changes for Nagi (amdgpu-wddm): Copyright (c) 2026 D-Ogi. PolyForm Noncommercial License 1.0.0, see NOTICE.

aco_depends = files('aco_opcodes.py')

aco_opcodes_h = custom_target(
  'aco_opcodes.h',
  input : 'aco_opcodes_h.py',
  output : 'aco_opcodes.h',
  command : [prog_python, '@INPUT@'],
  capture : true,
  depend_files : aco_depends,
)

aco_opcodes_c = custom_target(
  'aco_opcodes.cpp',
  input : 'aco_opcodes_cpp.py',
  output : 'aco_opcodes.cpp',
  command : [prog_python, '@INPUT@'],
  capture : true,
  depend_files : aco_depends,
)

aco_builder_h = custom_target(
  'aco_builder.h',
  input : 'aco_builder_h.py',
  output : 'aco_builder.h',
  command : [prog_python, '@INPUT@'],
  capture : true,
  depend_files : aco_depends,
)

libaco_files = files(
  'instruction_selection/aco_instruction_selection.h',
  'instruction_selection/aco_isel_cfg.cpp',
  'instruction_selection/aco_isel_helpers.cpp',
  'instruction_selection/aco_isel_setup.cpp',
  'instruction_selection/aco_select_nir_alu.cpp',
  'instruction_selection/aco_select_nir_intrinsics.cpp',
  'instruction_selection/aco_select_nir.cpp',
  'instruction_selection/aco_select_ps_epilog.cpp',
  'instruction_selection/aco_select_ps_prolog.cpp',
  'instruction_selection/aco_select_trap_handler.cpp',
  'instruction_selection/aco_select_vs_prolog.cpp',
  'util/aco_bitfield.h',
  'util/aco_bitset.h',
  'util/aco_helpers.h',
  'util/aco_idset.h',
  'util/aco_monotonic_allocator.h',
  'util/aco_smallvec.h',
  'util/aco_span.h',
  'util/aco_util.h',
  'aco_dead_code_analysis.cpp',
  'aco_dominance.cpp',
  'aco_elf.cpp',
  'aco_interface.cpp',
  'aco_interface.h',
  'aco_ir.cpp',
  'aco_ir.h',
  'aco_assembler.cpp',
  'aco_form_hard_clauses.cpp',
  'aco_insert_delay_alu.cpp',
  'aco_insert_exec_mask.cpp',
  'aco_insert_fp_mode.cpp',
  'aco_insert_NOPs.cpp',
  'aco_insert_waitcnt.cpp',
  'aco_reduce_assign.cpp',
  'aco_register_allocation.cpp',
  'aco_live_var_analysis.cpp',
  'aco_lower_branches.cpp',
  'aco_lower_phis.cpp',
  'aco_lower_subdword.cpp',
  'aco_lower_to_cssa.cpp',
  'aco_lower_to_hw_instr.cpp',
  'aco_optimizer.cpp',
  'aco_optimizer_postRA.cpp',
  'aco_opt_value_numbering.cpp',
  'aco_print_asm.cpp',
  'aco_print_ir.cpp',
  'aco_reindex_ssa.cpp',
  'aco_repair_ssa.cpp',
  'aco_scheduler.cpp',
  'aco_scheduler_ilp.cpp',
  'aco_spill.cpp',
  'aco_spill_preserved.cpp',
  'aco_ssa_elimination.cpp',
  'aco_statistics.cpp',
  'aco_validate.cpp',
)

cpp_args_aco = cpp.get_supported_arguments(['-fno-exceptions', '-fno-rtti', '-Wimplicit-fallthrough', '-Wshadow'])

# Avoid losing modifier bits when updating overlapping bitfield helpers.
cpp_args_aco += cpp.get_supported_arguments(['-fno-strict-aliasing'])

if get_option('build-aco-dot4-count')
  cpp_args_aco += ['-DACO_DOT4_COUNT']
endif

_libaco = static_library(
  'aco',
  [libaco_files, aco_opcodes_c, aco_opcodes_h, aco_builder_h],
  include_directories : [
   inc_include, inc_src, inc_amd, inc_amd_common,
  ],
  dependencies : [
    dep_llvm, dep_thread, dep_valgrind, idep_nir_headers, idep_amd_generated_headers, idep_mesautil,
  ],
  gnu_symbol_visibility : 'hidden',
  build_by_default : false,
  cpp_args : [cpp_args_aco, cpp_msvc_compat_args],
)

# Also link with aco
idep_aco = declare_dependency(
  include_directories : include_directories('.'),
  link_with : _libaco,
  sources : [aco_opcodes_h, aco_builder_h],
)

# Offline instruction-count harness for the packed 4x8 integer dot products on
# parts whose hardware dot instructions are unusable. No GPU, no Vulkan driver, no
# glslang, no LLVM; off by default, so a release build is unaffected.
if get_option('build-aco-dot4-count')
  dot4_count = executable(
    'aco_dot4_count',
    files('tools/aco_dot4_count.cpp', '../vulkan/nir/radv_nir_optimize.c',
          '../vulkan/nir/radv_nir_dot4_lab.c'),
    include_directories : [inc_include, inc_src, inc_amd, inc_amd_common],
    link_with : [libamd_common, libamd_common_llvm],
    dependencies : [
      idep_aco, idep_nir, idep_vtn, idep_mesautil, idep_amd_generated_headers, dep_llvm, dep_thread,
      dep_valgrind,
    ],
    cpp_args : [cpp_args_aco, cpp_msvc_compat_args],
    build_by_default : true,
  )
  if meson.can_run_host_binaries()
    dot4_test = files('tools/dot4/run.py')
    test('aco-dot4-math', dot4_count, args : ['--check-math'], suite : 'aco-dot4', timeout : 300)
    test('aco-dot4-synthetic', prog_python,
         args : [dot4_test, dot4_count, '--synthetic'], suite : 'aco-dot4', timeout : 1800)
    dot4_val = find_program('spirv-val', native : true, required : false)
    if dot4_val.found()
      test('aco-dot4-spirv', prog_python,
           args : [dot4_test, dot4_count, '--validator', dot4_val.full_path(),
                   '--baseline', files('tools/dot4/reference.csv')],
           suite : 'aco-dot4', timeout : 1200)
    else
      warning('spirv-val is required to run the aco-dot4-spirv corpus test')
    endif
  endif
endif
