/**************************************************************************/
/* compile_detection_step.cpp                                             */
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
 * @file compile_detection_step.cpp
 * @brief Checks at compile time that both detection steps are DetectionSteps.
 * @author Mustafa Garip
 */

#include <type_traits>

#include <SushiAI/vision/training/anchor_training_step.hpp>
#include <SushiAI/vision/training/detection_step.hpp>
#include <SushiAI/vision/training/two_pass_detection_step.hpp>

using namespace SushiAI;

static_assert(std::is_base_of<Vision::Training::DetectionStep,
                              Vision::Training::AnchorTrainingStep>::value,
              "an anchor step is a DetectionStep");
static_assert(std::is_base_of<Vision::Training::DetectionStep,
                              Vision::Training::TwoPassDetectionStep>::value,
              "a two-pass step is a DetectionStep");
static_assert(std::is_abstract<Vision::Training::DetectionStep>::value,
              "a DetectionStep is an interface");
