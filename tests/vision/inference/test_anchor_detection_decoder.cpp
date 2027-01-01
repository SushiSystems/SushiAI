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

#include <algorithm>
#include <cmath>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/vision/inference/anchor_detection_decoder.hpp>

#include "decoded_ports.hpp"

namespace SushiAI::Vision::Inference
{
    namespace
    {
        static_assert(std::is_final_v<AnchorDetectionDecoder>,
                      "AnchorDetectionDecoder must be final");

        /** @brief Holds the task section of a head of two anchors and two classes. */
        constexpr const char* K_TASK = R"({"type": "anchor_detection", "classes": 2,
            "anchors": [[0.25, 0.25], [0.5, 0.5]],
            "heads": [{"output": "head.0", "anchors": [0, 1], "coding": "logit", "scale_xy": 1.0}],
            "suppression": {"criterion": "iou"}})";

        /** @brief Gives each case an engine on the shared test runtime. */
        class Medium_AnchorDetectionDecoder : public SushiAI::Test::EngineTest
        {

        };
    } // namespace

    /** @brief Tests that the unbound decoder states the thresholds of its family. */
    TEST(Small_AnchorDetectionDecoder, ReportsExpectedDefaults)
    {
        AnchorDetectionDecoder decoder;
        EXPECT_FLOAT_EQ(decoder.default_score_threshold(), K_ANCHOR_DEFAULT_SCORE_THRESHOLD);
        EXPECT_FLOAT_EQ(decoder.default_suppression_threshold(),
                        K_ANCHOR_DEFAULT_SUPPRESSION_THRESHOLD);
    }

    /**
     * @brief Tests that a slot above the floor gives its box under each class above it.
     *
     * Cell (0, 1) of 8 pixels holds anchor 1 of 8 by 8, so its centre is (12, 4); the objectness is
     * 1/2 and the classes are 3/4 and 1/2.
     */
    TEST_F(Medium_AnchorDetectionDecoder, ASlotGivesItsBoxUnderEachClassAboveTheFloor)
    {
        SA_ASSERT_OK_AND_ASSIGN(const Config::ModelSpec spec,
                                SushiAI::Test::detector_spec(Shape{16, 16, 3}, K_TASK));
        SushiAI::Test::PortModel model({{"head.0", 2, 2, 14}});
        std::vector<double> values(2 * 2 * 14, -20.0);
        const std::vector<double> slot = {0.0, 0.0, 0.0, 0.0, 0.0, std::log(3.0), 0.0};
        std::copy(slot.begin(), slot.end(), values.begin() + 14 + 7);
        AnchorDetectionDecoder decoder;
        DetectOptions options;
        options.score_threshold = 0.2f;
        std::vector<std::vector<float>> rows;

        SA_EXPECT_OK(SushiAI::Test::decode_ports(backend(), decoder, spec, model, values, options,
                                                 rows));

        ASSERT_EQ(rows.size(), 1u);
        SushiAI::Test::expect_rows(rows[0], {8.0, 0.0, 16.0, 8.0, 3.0 / 8.0, 0.0,
                                             8.0, 0.0, 16.0, 8.0, 1.0 / 4.0, 1.0});
    }

    /** @brief Tests that an output of other channels than the slots need is refused. */
    TEST_F(Medium_AnchorDetectionDecoder, AHeadOfOtherChannelsIsRefused)
    {
        SA_ASSERT_OK_AND_ASSIGN(const Config::ModelSpec spec,
                                SushiAI::Test::detector_spec(Shape{16, 16, 3}, K_TASK));
        SushiAI::Test::PortModel model({{"head.0", 2, 2, 12}});
        AnchorDetectionDecoder decoder;
        std::vector<std::vector<float>> rows;

        SA_EXPECT_FAILURE(SushiAI::Test::decode_ports(backend(), decoder, spec, model,
                                                      std::vector<double>(2 * 2 * 12, 0.0),
                                                      DetectOptions{}, rows),
                          StatusCode::InvalidDescription, "[B, H, W, 14]");
    }
} // namespace SushiAI::Vision::Inference
