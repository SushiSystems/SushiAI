/**************************************************************************/
/* test_random_erasing_transform.cpp                                      */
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
 * @file test_random_erasing_transform.cpp
 * @brief Tests the boxes random erasing sets to zero and what it keeps.
 * @author Mustafa Garip
 */

#include <algorithm>
#include <cstdint>
#include <memory>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/execution/host_execution_backend.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/data/random_erasing_transform.hpp>

#include "image_batch.hpp"

using namespace SushiAI;
using SushiAI::Test::require_value;

namespace
{
    /** @brief Returns settings that erase a quarter square of every image. */
    Data::RandomErasingSettings quarter_square()
    {
        Data::RandomErasingSettings settings;
        settings.min_area = 0.25;
        settings.max_area = 0.25;
        settings.min_aspect = 1.0;
        return settings;
    }

    /** @brief Applies @p settings to a batch of ones and returns the result. */
    Data::Batch erased(ExecutionBackend& backend, const Data::RandomErasingSettings& settings)
    {
        auto transform = require_value(Data::RandomErasingTransform::make(settings));
        const Data::Batch source = DataTest::ones_batch(backend.engine());
        const std::vector<Data::TargetDescription> targets = require_value(
            transform->describe(DataTest::small_images(), DataTest::image_labels()));
        Data::Batch out = require_value(Data::allocate_batch(
            backend.engine(), DataTest::K_IMAGE_ROWS, DataTest::small_images(), targets));
        Data::BatchDraw draw;
        draw.seed = 11;
        SA_EXPECT_OK(transform->apply(source, draw, out));
        return out;
    }
} // namespace

/** @brief Tests that each image loses one square of the stated area and keeps its label. */
TEST(Small_RandomErasingTransform, EveryImageLosesOneBoxOfTheStatedArea)
{
    HostExecutionBackend backend;

    const Data::Batch out = erased(backend, quarter_square());

    const float* const pixels = out.inputs.data_as<float>();
    const std::int32_t* const labels = out.targets[0].values.data_as<std::int32_t>();
    for (std::int64_t row = 0; row < DataTest::K_IMAGE_ROWS; ++row)
    {
        const float* const image = pixels + row * DataTest::K_PIXELS;
        EXPECT_EQ(std::count(image, image + DataTest::K_PIXELS, 0.0f), 4);
        EXPECT_EQ(std::count(image, image + DataTest::K_PIXELS, 1.0f), 12);
        EXPECT_EQ(labels[row], row % 2);
    }
}

/** @brief Tests that a probability of zero keeps every image. */
TEST(Small_RandomErasingTransform, AProbabilityOfZeroKeepsEveryImage)
{
    HostExecutionBackend backend;
    Data::RandomErasingSettings settings = quarter_square();
    settings.gate.probability = 0.0f;

    const Data::Batch out = erased(backend, settings);

    const float* const pixels = out.inputs.data_as<float>();
    EXPECT_EQ(std::count(pixels, pixels + DataTest::K_IMAGE_ROWS * DataTest::K_PIXELS, 1.0f),
              DataTest::K_IMAGE_ROWS * DataTest::K_PIXELS);
}

/** @brief Tests that areas and aspects no box can have are refused. */
TEST(Small_RandomErasingTransform, RefusesAreasAndAspectsNoBoxCanHave)
{
    Data::RandomErasingSettings reversed = quarter_square();
    reversed.min_area = 0.5;
    Data::RandomErasingSettings wide = quarter_square();
    wide.min_aspect = 2.0;

    SA_EXPECT_FAILURE(Data::RandomErasingTransform::make(reversed).status(),
                      StatusCode::InvalidDescription, "areas");
    SA_EXPECT_FAILURE(Data::RandomErasingTransform::make(wide).status(),
                      StatusCode::InvalidDescription, "min_aspect");
}
