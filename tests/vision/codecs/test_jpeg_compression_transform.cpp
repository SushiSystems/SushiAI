/**************************************************************************/
/* test_jpeg_compression_transform.cpp                                    */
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
 * @file test_jpeg_compression_transform.cpp
 * @brief Tests the in-memory JPEG round trip of the codec stage.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <gtest/gtest.h>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/vision/codecs/jpeg_compression_transform.hpp>
#include <SushiAI/vision/imaging/image.hpp>
#include <SushiAI/vision/imaging/random.hpp>

using namespace SushiAI;
using namespace SushiAI::Vision::Codecs;
using SushiAI::Vision::Imaging::Image;
using SushiAI::Vision::Imaging::Random;
using SushiAI::Test::require_value;

/** @brief Tests that a flat image survives the round trip within the codec's rounding. */
TEST(Small_JpegCompressionTransform, AFlatImageStaysNearlyFlat)
{
    auto transform = require_value(JpegCompressionTransform::make(JpegCompressionSettings{}));
    Image image({16, 16}, 3);
    image.fill(128);
    Random random(7);

    SA_EXPECT_OK(transform->apply(image, random));

    for (std::size_t i = 0; i < image.byte_count(); ++i)
        ASSERT_NEAR(image.data()[i], 128, 2) << "byte " << i;
}

/** @brief Tests that a quality range that is empty is refused. */
TEST(Small_JpegCompressionTransform, AnEmptyQualityRangeIsRefused)
{
    JpegCompressionSettings settings;
    settings.quality_min = 90;
    settings.quality_max = 50;

    SA_EXPECT_FAILURE(JpegCompressionTransform::make(settings).status(),
                      StatusCode::InvalidDescription);
}
