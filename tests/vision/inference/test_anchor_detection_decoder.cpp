/**************************************************************************/
/* test_anchor_detection_decoder.cpp                                      */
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
 * @file test_anchor_detection_decoder.cpp
 * @brief Unit tests for AnchorDetectionDecoder identity and type guarantees.
 * @author Mustafa Garip
 */

#include <type_traits>
#include <gtest/gtest.h>

#include <SushiAI/vision/inference/anchor_detection_decoder.hpp>

namespace SushiAI::Vision::Inference
{
    namespace
    {
        static_assert(std::is_final_v<AnchorDetectionDecoder>,
                      "AnchorDetectionDecoder must be final");

        TEST(Small_AnchorDetectionDecoder, ReportsExpectedDefaults)
        {
            AnchorDetectionDecoder decoder;
            EXPECT_FLOAT_EQ(decoder.default_score_threshold(), K_ANCHOR_DEFAULT_SCORE_THRESHOLD);
            EXPECT_FLOAT_EQ(decoder.default_suppression_threshold(),
                            K_ANCHOR_DEFAULT_SUPPRESSION_THRESHOLD);
        }
    } // namespace
} // namespace SushiAI::Vision::Inference
