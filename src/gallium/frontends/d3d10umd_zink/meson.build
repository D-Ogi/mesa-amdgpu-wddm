inc_d3d10umd_zink = include_directories('.')
_c_args_d3d10umd_zink = ['-DBC250_ZINK_OFFSCREEN_PROBE=1']

if cc.get_argument_syntax() == 'gcc'
  _c_args_d3d10umd_zink += '-Wno-unknown-pragmas'
endif

libd3d10umd_zink = static_library(
  'd3d10umd_zink',
  files(
    'Adapter.cpp',
    'Bc250Config.cpp',
    'Debug.cpp',
    'Device.cpp',
    'Draw.cpp',
    'DxgiFns.cpp',
    'Format.cpp',
    'InputAssembly.cpp',
    'OutputMerger.cpp',
    'Query.cpp',
    'Rasterizer.cpp',
    'Resource.cpp',
    'Shader.cpp',
    'ShaderDump.cpp',
    'ShaderParse.c',
    'ShaderTGSI.c',
    'D3DKMT.cpp',
  ),
  c_args : _c_args_d3d10umd_zink,
  cpp_args : _c_args_d3d10umd_zink,
  include_directories : [
    inc_include, inc_src, inc_gallium, inc_gallium_aux, inc_winddk,
  ],
  dependencies: idep_mesautilformat,
)
