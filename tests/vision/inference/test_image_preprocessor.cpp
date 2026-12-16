/**************************************************************************/
/* test_image_preprocessor.cpp                                            */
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
 * @file test_image_preprocessor.cpp
 * @brief Unit tests for ImagePreprocessor strided BGR8/RGB8 handling and normalisation.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include <SushiAI/vision/inference/image_preprocessor.hpp>

namespace SushiAI::Vision::Inference
{
    namespace
    {
        TEST(Small_ImagePreprocessor, SwapsBgrToRgbAndHonoursRowStride)
        {
            Config::InputNormalise norm;
            norm.channels = Config::ChannelOrder::Rgb;
            norm.scale = 1.0;

            auto made = ImagePreprocessor::make(Imaging::ImageSize{2, 2}, 3, FitMode::Resize, norm);
            ASSERT_TRUE(made.has_value()) << made.status().message();
            ImagePreprocessor prep = std::move(made.value());

            // 2x2 BGR8 image with 2 extra padding bytes per row (stride = 8).
            const std::vector<std::uint8_t> strided = {
                10, 20, 30, 40, 50, 60, 255, 255,
                70, 80, 90, 100, 110, 120, 255, 255,
            };

            FrameView frame;
            frame.data = strided.data();
            frame.width = 2;
            frame.height = 2;
            frame.channels = 3;
            frame.row_stride_bytes = 8;
            frame.format = PixelFormat::Bgr8;

            std::vector<float> out(prep.output_elements(), 0.0f);
            auto fit = prep.preprocess(frame, SushiRuntime::span<float>(out.data(), out.size()));
            ASSERT_TRUE(fit.has_value()) << fit.status().message();

            // Pixel (0,0) BGR (10,20,30) -> RGB (30,20,10).
            EXPECT_FLOAT_EQ(out[0], 30.0f);
            EXPECT_FLOAT_EQ(out[1], 20.0f);
            EXPECT_FLOAT_EQ(out[2], 10.0f);
            // Pixel (1,1) BGR (100,110,120) -> RGB (120,110,100).
            EXPECT_FLOAT_EQ(out[9], 120.0f);
            EXPECT_FLOAT_EQ(out[10], 110.0f);
            EXPECT_FLOAT_EQ(out[11], 100.0f);
        }

        TEST(Small_ImagePreprocessor, RejectsStrideSmallerThanPackedRow)
        {
            auto made = ImagePreprocessor::make(Imaging::ImageSize{2, 2}, 3, FitMode::Letterbox);
            ASSERT_TRUE(made.has_value());
            ImagePreprocessor prep = std::move(made.value());

            std::vector<std::uint8_t> bytes(12, 0);
            FrameView frame{bytes.data(), 2, 2, 3, 4, PixelFormat::Rgb8};
            std::vector<float> out(prep.output_elements(), 0.0f);

            auto fit = prep.preprocess(frame, SushiRuntime::span<float>(out.data(), out.size()));
            EXPECT_FALSE(fit.has_value());
        }

    } // namespace
} // namespace SushiAI::Vision::Inference
