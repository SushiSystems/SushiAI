/**************************************************************************/
/* test_free_detection_decoder.cpp                                        */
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
 * @file test_free_detection_decoder.cpp
 * @brief Unit tests for FreeDetectionDecoder identity and type guarantees.
 * @author Mustafa Garip
 */

#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/vision/inference/free_detection_decoder.hpp>

#include "decoded_ports.hpp"

namespace SushiAI::Vision::Inference
{
    namespace
    {
        static_assert(std::is_final_v<FreeDetectionDecoder>,
                      "FreeDetectionDecoder must be final");

        /** @brief Holds the task section of every case. */
        constexpr const char* K_TASK = R"({"type": "anchor_free_detection",
            "score_threshold": 0.25, "suppression": {"criterion": "iou", "threshold": 0.7}})";

        /** @brief Holds a logit whose probability lies under every floor of this file. */
        constexpr double K_LOW = -20.0;

        /** @brief Gives each case an engine on the shared test runtime. */
        class Medium_FreeDetectionDecoder : public SushiAI::Test::EngineTest
        {

        };

        /** @brief Returns a one-to-many head of one 1 by 2 level, one bin a side, two classes. */
        SushiAI::Test::PortModel one_level_head()
        {
            return SushiAI::Test::PortModel({{"one2many.level0.boxes", 1, 2, 4},
                                             {"one2many.level0.scores", 1, 2, 2}});
        }

        /** @brief Returns the ports of one_level_head(): sides of half a cell, then @p scores. */
        std::vector<double> one_level_values(const std::vector<double>& scores)
        {
            std::vector<double> values(8, 0.5);
            values.insert(values.end(), scores.begin(), scores.end());
            return values;
        }
    } // namespace

    /** @brief Tests that the unbound decoder states thresholds in range. */
    TEST(Small_FreeDetectionDecoder, ReportsExpectedDefaults)
    {
        FreeDetectionDecoder decoder;
        EXPECT_GE(decoder.default_score_threshold(), 0.0f);
        EXPECT_GE(decoder.default_suppression_threshold(), 0.0f);
    }

    /** @brief Tests that an input that is not rows, columns and channels gives no stage. */
    TEST(Small_FreeDetectionDecoder, TheStageOfAFlatInputIsRefused)
    {
        SA_ASSERT_OK_AND_ASSIGN(const Config::ModelSpec spec,
                                SushiAI::Test::detector_spec(Shape{32}, K_TASK));

        SA_EXPECT_FAILURE(FreeDetectionDecoder().make_output_stage(spec),
                          StatusCode::InvalidDescription, "rank-3");
    }

    /** @brief Tests that each anchor above the threshold becomes a box of its best class. */
    TEST_F(Medium_FreeDetectionDecoder, AOneToManyHeadGivesTheBestClassOfEachAnchor)
    {
        // Cells of 8 pixels centred at (4, 4) and (12, 4); the scores are 3/4 and 2/3.
        SA_ASSERT_OK_AND_ASSIGN(const Config::ModelSpec spec,
                                SushiAI::Test::detector_spec(Shape{8, 16, 3}, K_TASK));
        SushiAI::Test::PortModel model = one_level_head();
        FreeDetectionDecoder decoder;
        DetectOptions options;
        options.score_threshold = 0.5f;
        std::vector<std::vector<float>> rows;

        SA_EXPECT_OK(SushiAI::Test::decode_ports(
            backend(), decoder, spec, model,
            one_level_values({0.0, std::log(3.0), std::log(2.0), 0.0}), options, rows));

        ASSERT_EQ(rows.size(), 1u);
        SushiAI::Test::expect_rows(rows[0], {0.0, 0.0, 8.0, 8.0, 3.0 / 4.0, 1.0,
                                             8.0, 0.0, 16.0, 8.0, 2.0 / 3.0, 0.0});
    }

    /** @brief Tests that a NaN beside a larger finite logit still refuses the batch. */
    TEST_F(Medium_FreeDetectionDecoder, ANaNOfAnyClassIsRefused)
    {
        SA_ASSERT_OK_AND_ASSIGN(const Config::ModelSpec spec,
                                SushiAI::Test::detector_spec(Shape{8, 16, 3}, K_TASK));
        SushiAI::Test::PortModel model = one_level_head();
        FreeDetectionDecoder decoder;
        std::vector<std::vector<float>> rows;

        SA_EXPECT_FAILURE(
            SushiAI::Test::decode_ports(
                backend(), decoder, spec, model,
                one_level_values({1.0, std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0}),
                DetectOptions{}, rows),
            StatusCode::InvalidDescription, "finite");
    }

    /** @brief Tests that a one-to-one head gives every class of its best anchors, per image. */
    TEST_F(Medium_FreeDetectionDecoder, AOneToOneHeadGivesEachClassOfItsBestAnchors)
    {
        // A 2 by 4 level at stride 8 and a 1 by 2 level at stride 16; image 0 holds no object.
        SA_ASSERT_OK_AND_ASSIGN(const Config::ModelSpec spec,
                                SushiAI::Test::detector_spec(Shape{16, 32, 3}, K_TASK));
        SushiAI::Test::PortModel model({{"one2one.level0.boxes", 2, 4, 4},
                                        {"one2one.level0.scores", 2, 4, 2},
                                        {"one2one.level1.boxes", 1, 2, 4},
                                        {"one2one.level1.scores", 1, 2, 2}});
        std::vector<double> image(60, 0.5);
        std::fill(image.begin() + 32, image.begin() + 48, K_LOW);
        std::fill(image.begin() + 56, image.end(), K_LOW);
        std::vector<double> values = image;
        image[32 + 5 * 2 + 1] = std::log(2.0); // Level 0, cell (1, 1), class 1.
        image[56 + 2] = std::log(3.0);         // Level 1, cell (0, 1), class 0.
        image[56 + 3] = 0.0;                   // The same cell, class 1.
        values.insert(values.end(), image.begin(), image.end());
        FreeDetectionDecoder decoder;
        DetectOptions options;
        options.score_threshold = 0.4f;
        std::vector<std::vector<float>> rows;

        SA_EXPECT_OK(SushiAI::Test::decode_ports(backend(), decoder, spec, model, values, options,
                                                 rows));

        ASSERT_EQ(rows.size(), 2u);
        EXPECT_TRUE(rows[0].empty());
        SushiAI::Test::expect_rows(rows[1], {16.0, 0.0, 32.0, 16.0, 3.0 / 4.0, 0.0,
                                             8.0, 8.0, 16.0, 16.0, 2.0 / 3.0, 1.0,
                                             16.0, 0.0, 32.0, 16.0, 1.0 / 2.0, 1.0});
    }

    /** @brief Tests that more detections than the stage chooses rows are refused. */
    TEST_F(Medium_FreeDetectionDecoder, AOneToOneHeadRefusesMoreDetectionsThanItKeepsRows)
    {
        SA_ASSERT_OK_AND_ASSIGN(const Config::ModelSpec spec,
                                SushiAI::Test::detector_spec(Shape{8, 2408, 3}, K_TASK));
        SushiAI::Test::PortModel model({{"one2one.level0.boxes", 1, 301, 4},
                                        {"one2one.level0.scores", 1, 301, 1}});
        FreeDetectionDecoder decoder;
        DetectOptions options;
        options.max_detections = 301;
        std::vector<std::vector<float>> rows;

        SA_EXPECT_FAILURE(SushiAI::Test::decode_ports(backend(), decoder, spec, model,
                                                      std::vector<double>(301 * 5, 0.5), options,
                                                      rows),
                          StatusCode::InvalidDescription, "best 300 rows");
    }
} // namespace SushiAI::Vision::Inference
