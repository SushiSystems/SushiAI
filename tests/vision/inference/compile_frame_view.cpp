/**************************************************************************/
/* compile_frame_view.cpp                                                 */
/**************************************************************************/
/*                          This file is part of:                         */
/*                                 SushiAI                                */
/*                 https://github.com/SushiSystems/SushiAI                */
/*                         https://sushisystems.io                        */
/**************************************************************************/
/* Copyright (c) 2026-present Mustafa Garip & Sushi Systems               */
/*                                                                        */
/* Licensed under the Apache License, Version 2.0 (the "License"); you    */
/* may not use this file except in compliance with the License. You may   */
/* obtain a copy of the License at                                        */
/*                                                                        */
/*     https://www.apache.org/licenses/LICENSE-2.0                        */
/*                                                                        */
/* Unless required by applicable law or agreed to in writing, software    */
/* distributed under the License is distributed on an "AS IS" BASIS,      */
/* WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or        */
/* implied. See the License for the specific language governing           */
/* permissions and limitations under the License.                         */
/**************************************************************************/

/**
 * @file compile_frame_view.cpp
 * @brief Compile-time checks for PixelFormat and FrameView layout invariants.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/inference/frame_view.hpp>

#include <type_traits>

static_assert(std::is_trivially_copyable_v<SushiAI::Vision::Inference::FrameView>,
              "FrameView must remain trivially copyable");
static_assert(std::is_enum_v<SushiAI::Vision::Inference::PixelFormat>,
              "PixelFormat must be an enum");
