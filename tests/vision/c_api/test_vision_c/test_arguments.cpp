/**************************************************************************/
/* test_arguments.cpp                                                     */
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
 * @file test_arguments.cpp
 * @brief Unit tests for the SushiAI::vision_c C ABI handshake and argument checks.
 * @author Mustafa Garip
 */

#include <cstring>

#include <gtest/gtest.h>

#include <SushiAI/c_api/vision_c.h>

TEST(Small_VisionC, ReportsMatchingAbiVersionAndDefaults)
{
    EXPECT_EQ(sushiai_abi_version(), SUSHIAI_VISION_ABI_VERSION);

    const sushiai_detector_options_t options = sushiai_detector_options_default();
    EXPECT_LT(options.score_threshold, 0.0f);
    EXPECT_LT(options.suppression_threshold, 0.0f);
    EXPECT_EQ(options.class_agnostic_nms, -1);
    EXPECT_EQ(options.max_detections, 0);
    EXPECT_EQ(options.precision, SUSHIAI_PRECISION_FP32);
}

TEST(Small_VisionC, RejectsNullArgumentsWithDiagnostics)
{
    EXPECT_EQ(sushiai_runtime_create(SUSHIAI_DEVICE_AUTO, nullptr),
              SUSHIAI_VISION_INVALID_ARGUMENT);
    EXPECT_GT(std::strlen(sushiai_vision_last_error()), 0u);

    sushiai_detector_t detector = nullptr;
    EXPECT_EQ(sushiai_detector_create(nullptr, "model.json", "weights.sushi", nullptr, &detector),
              SUSHIAI_VISION_INVALID_ARGUMENT);
    EXPECT_EQ(detector, nullptr);

    size_t count = 7;
    EXPECT_EQ(sushiai_detector_detect(nullptr, nullptr, nullptr, 0, &count),
              SUSHIAI_VISION_INVALID_ARGUMENT);
    EXPECT_EQ(count, 0u);

    sushiai_detector_destroy(nullptr);
    sushiai_runtime_destroy(nullptr);
}

int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
