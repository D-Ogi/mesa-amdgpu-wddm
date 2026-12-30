/*
 * Copyright ?? 2020 Intel Corporation
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice (including the next
 * paragraph) shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 */
/* Copyright (c) 2026 D-Ogi */
/* SPDX-License-Identifier: MIT AND PolyForm-Noncommercial-1.0.0 */

#ifndef VK_DXCORE_H
#define VK_DXCORE_H

#include "vk_dx_adapter_info.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef VkResult (*vk_dxcore_adapter_cb)(const struct vk_dx_adapter_info *info,
                                         IUnknown *adapter, void *user_data);

VkResult vk_dxcore_adapter_foreach(vk_dxcore_adapter_cb func, void *user_data);

#ifdef __cplusplus
}
#endif

#endif /* VK_DXCORE_H */
