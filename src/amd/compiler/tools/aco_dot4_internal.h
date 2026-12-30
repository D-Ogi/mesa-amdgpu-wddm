/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 */
#pragma once
#include "aco_ir.h"
#include <memory>

namespace aco {
void dot4_postprocess(const aco_compiler_options* options, std::unique_ptr<Program>& program);
}
