/**************************************************************************/
/* test_detection_session.cpp                                             */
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
 * @file test_detection_session.cpp
 * @brief Unit tests for DetectionSession non-copyable move semantics and option defaults.
 * @author Mustafa Garip
 */

#include <type_traits>
#include <gtest/gtest.h>

#include <SushiAI/vision/inference/detection_session.hpp>

namespace SushiAI::Vision::Inference
{
    namespace
    {
        static_assert(std::is_final_v<DetectionSession>, "DetectionSession must be final");
        static_assert(!std::is_copy_constructible_v<DetectionSession>,
                      "DetectionSession must not be copyable");
        static_assert(!std::is_copy_assignable_v<DetectionSession>,
                      "DetectionSession must not be copy-assignable");

        TEST(Small_DetectionSession, DetectOptionsDefaultToModelDefaults)
        {
            DetectOptions opts;
            EXPECT_FALSE(opts.score_threshold.has_value());
            EXPECT_FALSE(opts.suppression_threshold.has_value());
            EXPECT_FALSE(opts.class_mode.has_value());
            EXPECT_EQ(opts.max_detections, 300);
        }
    } // namespace
} // namespace SushiAI::Vision::Inference
