/**************************************************************************/
/* compile_detection_decoder.cpp                                          */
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
 * @file compile_detection_decoder.cpp
 * @brief Compile-time checks for the DetectionDecoder abstract interface.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/inference/detection_decoder.hpp>

#include <type_traits>

static_assert(std::is_abstract_v<SushiAI::Vision::Inference::DetectionDecoder>,
              "DetectionDecoder must be an abstract interface");
static_assert(std::has_virtual_destructor_v<SushiAI::Vision::Inference::DetectionDecoder>,
              "DetectionDecoder must have a virtual destructor");
