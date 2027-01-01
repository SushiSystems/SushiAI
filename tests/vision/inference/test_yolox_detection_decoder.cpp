/**************************************************************************/
/* test_yolox_detection_decoder.cpp                                       */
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
 * @file test_yolox_detection_decoder.cpp
 * @brief Unit tests for YoloxDetectionDecoder identity and type guarantees.
 * @author Mustafa Garip
 */

#include <algorithm>
#include <cmath>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/vision/inference/yolox_detection_decoder.hpp>

#include "decoded_ports.hpp"

namespace SushiAI::Vision::Inference
{
    namespace
    {
        static_assert(std::is_final_v<YoloxDetectionDecoder>,
                      "YoloxDetectionDecoder must be final");

        /** @brief Holds the task section of every case. */
        constexpr const char* K_TASK = R"({"type": "yolox_detection", "score_threshold": 0.5,
            "suppression": {"criterion": "iou", "threshold": 0.5}})";

        /** @brief Gives each case an engine on the shared test runtime. */
        class Medium_YoloxDetectionDecoder : public SushiAI::Test::EngineTest
        {

        };
    } // namespace

    /** @brief Tests that the unbound decoder states thresholds in range. */
    TEST(Small_YoloxDetectionDecoder, ReportsExpectedDefaults)
    {
        YoloxDetectionDecoder decoder;
        EXPECT_GE(decoder.default_score_threshold(), 0.0f);
        EXPECT_GE(decoder.default_suppression_threshold(), 0.0f);
    }

    /** @brief Tests that a cell scores its best class by the objectness, at its own box. */
    TEST_F(Medium_YoloxDetectionDecoder, ACellGivesItsBestClassTimesTheObjectness)
    {
        // Cell (1, 0) of 8 pixels, offset by half a cell: centre (4, 12), 8 by 8, 3/4 of 3/4.
        SA_ASSERT_OK_AND_ASSIGN(const Config::ModelSpec spec,
                                SushiAI::Test::detector_spec(Shape{16, 16, 3}, K_TASK));
        SushiAI::Test::PortModel model({{"level0.classes", 2, 2, 2},
                                        {"level0.boxes", 2, 2, 4},
                                        {"level0.objectness", 2, 2, 1}});
        std::vector<double> values(8 + 16 + 4, -20.0);
        values[2 * 2] = 0.0;
        values[2 * 2 + 1] = std::log(3.0);
        const std::vector<double> sides = {0.5, 0.5, 0.0, 0.0};
        std::copy(sides.begin(), sides.end(), values.begin() + 8 + 2 * 4);
        values[8 + 16 + 2] = std::log(3.0);
        YoloxDetectionDecoder decoder;
        std::vector<std::vector<float>> rows;

        SA_EXPECT_OK(SushiAI::Test::decode_ports(backend(), decoder, spec, model, values,
                                                 DetectOptions{}, rows));

        ASSERT_EQ(rows.size(), 1u);
        SushiAI::Test::expect_rows(rows[0], {0.0, 8.0, 8.0, 16.0, 9.0 / 16.0, 1.0});
    }
} // namespace SushiAI::Vision::Inference
