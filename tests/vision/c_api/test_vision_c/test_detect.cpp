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

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <numeric>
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
    /// @brief The edges of the frame every case detects on, which is no size of the model.
    constexpr int K_FRAME_WIDTH = 32;
    constexpr int K_FRAME_HEIGHT = 24;

    /// @brief More rows than the detector of detector_files.hpp can give.
    constexpr std::size_t K_CAPACITY = 300;

    /** @brief Gives each case the files of a small detector and a runtime of the C interface. */
    class Medium_VisionCDetect : public SushiAI::Test::EngineTest
    {
        protected:
            void SetUp() override
            {
                SushiAI::Test::EngineTest::SetUp();
                if (IsSkipped() || HasFatalFailure())
                    return;
                SA_EXPECT_OK(SushiAI::Test::write_detector(backend(), model(), weights()));
                ASSERT_EQ(sushiai_runtime_create(SUSHIAI_DEVICE_AUTO, &runtime_), SUSHIAI_VISION_OK)
                    << sushiai_vision_last_error();
            }

            void TearDown() override
            {
                sushiai_detector_destroy(detector_);
                sushiai_runtime_destroy(runtime_);
                SushiAI::Test::EngineTest::TearDown();
            }

            /** @brief Creates the detector under test in @p precision, in place of the last one. */
            [[nodiscard]] sushiai_vision_status_t create(std::int32_t precision)
            {
                sushiai_detector_destroy(detector_);
                detector_ = nullptr;
                sushiai_detector_options_t options = sushiai_detector_options_default();
                options.score_threshold = 0.0f;
                options.precision = precision;
                return sushiai_detector_create(runtime_, model().string().c_str(),
                                               weights().string().c_str(), &options, &detector_);
            }

            /** @brief Returns the scores the detector gives a frame of a brightness ramp. */
            [[nodiscard]] std::vector<float> scores()
            {
                std::vector<std::uint8_t> pixels(K_FRAME_WIDTH * K_FRAME_HEIGHT * 3);
                std::iota(pixels.begin(), pixels.end(), std::uint8_t{0});
                const sushiai_frame_view_t frame{pixels.data(), K_FRAME_WIDTH, K_FRAME_HEIGHT, 3, 0,
                                                 SUSHIAI_PIXEL_RGB8};
                std::vector<sushiai_detection_t> found(K_CAPACITY);
                std::size_t count = 0;
                EXPECT_EQ(sushiai_detector_detect(detector_, &frame, found.data(), found.size(),
                                                  &count),
                          SUSHIAI_VISION_OK)
                    << sushiai_vision_last_error();

                std::vector<float> values(std::min(count, found.size()));
                std::transform(found.begin(), found.begin() + values.size(), values.begin(),
                               [](const sushiai_detection_t& row) { return row.score; });
                return values;
            }

            /// @brief The detector under test; null until create() succeeds.
            sushiai_detector_t detector_ = nullptr;

        private:
            /** @brief Returns the path of the model file. */
            [[nodiscard]] std::filesystem::path model() const
            {
                return scratch_.path() / "model.json";
            }

            /** @brief Returns the path of the weight file. */
            [[nodiscard]] std::filesystem::path weights() const
            {
                return scratch_.path() / "weights.sushi";
            }

            /// @brief The folder of the two files.
            SushiAI::Test::ScratchDirectory scratch_{"sushiai_vision_c_detect"};

            /// @brief The runtime every detector of the case runs on.
            sushiai_runtime_t runtime_ = nullptr;
    };
} // namespace

/** @brief Tests that a detector created from files gives one frame the same rows twice. */
TEST_F(Medium_VisionCDetect, AFrameIsDetectedThroughTheCInterface)
{
    ASSERT_EQ(create(SUSHIAI_PRECISION_FP32), SUSHIAI_VISION_OK) << sushiai_vision_last_error();

    const std::vector<float> first = scores();

    EXPECT_FALSE(first.empty());
    EXPECT_EQ(scores(), first);
}

/** @brief Tests that fp16 reaches the forward pass: its rounding shows in the scores. */
TEST_F(Medium_VisionCDetect, HalfPrecisionComputesOtherDigits)
{
    ASSERT_EQ(create(SUSHIAI_PRECISION_FP32), SUSHIAI_VISION_OK) << sushiai_vision_last_error();
    const std::vector<float> full = scores();

    ASSERT_EQ(create(SUSHIAI_PRECISION_FP16), SUSHIAI_VISION_OK) << sushiai_vision_last_error();
    const std::vector<float> half = scores();

    EXPECT_FALSE(half.empty());
    EXPECT_NE(half, full);
}

/** @brief Tests that a precision the interface does not name creates no detector. */
TEST_F(Medium_VisionCDetect, AnUnknownPrecisionIsRefused)
{
    EXPECT_EQ(create(SUSHIAI_PRECISION_FP16 + 1), SUSHIAI_VISION_INVALID_ARGUMENT);

    EXPECT_EQ(detector_, nullptr);
    EXPECT_GT(std::strlen(sushiai_vision_last_error()), std::size_t{0});
}
