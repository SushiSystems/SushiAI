/**************************************************************************/
/* test_detect.cpp                                                        */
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
 * @file test_detect.cpp
 * @brief Detects on a frame through the C interface, over files the C++ library writes.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>
#include <gtest/gtest.h>

#include <SushiAI/c_api/vision_c.h>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/scratch_files/scratch_directory.hpp>
#include "detector_files.hpp"

namespace
{
    /** @brief Gives each case an engine on the shared test runtime. */
    class Medium_VisionCDetect : public SushiAI::Test::EngineTest
    {

    };
} // namespace

/** @brief Tests that a detector created from files detects a frame twice. */
TEST_F(Medium_VisionCDetect, AFrameIsDetectedThroughTheCInterface)
{
    const SushiAI::Test::ScratchDirectory scratch("sushiai_vision_c_detect");
    const std::filesystem::path model = scratch.path() / "model.json";
    const std::filesystem::path weights = scratch.path() / "weights.sushi";
    SA_EXPECT_OK(SushiAI::Test::write_detector(backend(), model, weights));

    sushiai_runtime_t runtime = nullptr;
    ASSERT_EQ(sushiai_runtime_create(SUSHIAI_DEVICE_AUTO, &runtime), SUSHIAI_VISION_OK)
        << sushiai_vision_last_error();
    sushiai_detector_t detector = nullptr;
    ASSERT_EQ(sushiai_detector_create(runtime, model.string().c_str(), weights.string().c_str(),
                                      nullptr, &detector),
              SUSHIAI_VISION_OK)
        << sushiai_vision_last_error();
    const std::vector<std::uint8_t> pixels(32 * 24 * 3, 128);
    const sushiai_frame_view_t frame{pixels.data(), 32, 24, 3, 0, SUSHIAI_PIXEL_RGB8};
    std::vector<sushiai_detection_t> found(300);
    std::size_t count = 0;

    for (int run = 0; run < 2; ++run)
    {
        EXPECT_EQ(sushiai_detector_detect(detector, &frame, found.data(), found.size(), &count),
                  SUSHIAI_VISION_OK)
            << sushiai_vision_last_error();
    }

    EXPECT_LE(count, found.size());
    sushiai_detector_destroy(detector);
    sushiai_runtime_destroy(runtime);
}
