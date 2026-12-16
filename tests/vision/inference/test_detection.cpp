/**************************************************************************/
/* test_detection.cpp                                                     */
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
 * @file test_detection.cpp
 * @brief Unit tests for map_and_filter_detections clipping and filtering rules.
 * @author Mustafa Garip
 */

#include <limits>
#include <vector>

#include <gtest/gtest.h>

#include <SushiAI/vision/inference/detection.hpp>

namespace SushiAI::Vision::Inference
{
    namespace
    {
        TEST(Small_Detection, ClipsBoxesToSourceAndDropsInvalidRows)
        {
            Imaging::FitTransform transform;
            transform.source = Imaging::ImageSize{100, 200};
            transform.scale_x = 0.5f;
            transform.scale_y = 0.5f;
            transform.offset_x = 10.0f;
            transform.offset_y = 5.0f;

            const float nan = std::numeric_limits<float>::quiet_NaN();
            const std::vector<float> rows = {
                0.0f, 0.0f, 150.0f, 80.0f, 0.9f, 2.0f,
                20.0f, 10.0f, 40.0f, 30.0f, 0.2f, 0.0f,
                nan, 10.0f, 40.0f, 30.0f, 0.8f, 0.0f,
                30.0f, 10.0f, 30.0f, 30.0f, 0.7f, 1.0f,
            };

            std::vector<Detection> out;
            map_and_filter_detections(SushiRuntime::span<const float>(rows.data(), rows.size()),
                                      transform, 0.25f, 10, out);

            ASSERT_EQ(out.size(), 1u);
            EXPECT_FLOAT_EQ(out[0].x1, 0.0f);
            EXPECT_FLOAT_EQ(out[0].y1, 0.0f);
            EXPECT_FLOAT_EQ(out[0].x2, 200.0f);
            EXPECT_FLOAT_EQ(out[0].y2, 100.0f);
            EXPECT_FLOAT_EQ(out[0].score, 0.9f);
            EXPECT_EQ(out[0].class_id, 2);
        }

    } // namespace
} // namespace SushiAI::Vision::Inference
