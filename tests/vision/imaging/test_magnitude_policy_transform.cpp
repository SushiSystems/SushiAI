/**************************************************************************/
/* test_magnitude_policy_transform.cpp                                    */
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
 * @file test_magnitude_policy_transform.cpp
 * @brief Tests the policy's bounds and its determinism.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/vision/imaging/magnitude_policy_transform.hpp>
#include <support/imaging_images.hpp>
#include "transform_fixtures.hpp"

using namespace SushiAI;
using namespace SushiAI::Vision::Imaging;
using SushiAI::Test::boxed_canvas;
using SushiAI::Test::copy_of;
using SushiAI::Test::count_bytes;
using SushiAI::Test::counted_image;
using SushiAI::Test::expect_same_image;
using SushiAI::Test::make_flat_image;
using SushiAI::Test::require_value;

/** @brief Tests that a bin above 30 is refused. */
TEST(Small_MagnitudePolicyTransform, ABinAboveThirtyIsRefused)
{
    MagnitudePolicySettings settings;
    settings.magnitude = 31;

    SA_EXPECT_FAILURE(MagnitudePolicyTransform::make(settings).status(),
                      StatusCode::InvalidDescription, "31");
}

/** @brief Tests that one seed gives the same pixels and boxes twice, and boxes stay inside. */
TEST(Small_MagnitudePolicyTransform, OneSeedGivesOneSample)
{
    MagnitudePolicySettings settings;
    settings.operations = 4;
    auto transform = require_value(MagnitudePolicyTransform::make(settings));
    for (std::uint64_t seed = 0; seed < 16; ++seed)
    {
        SampleCanvas first = boxed_canvas({16, 16});
        SampleCanvas second = boxed_canvas({16, 16});
        Random a(seed);
        Random b(seed);

        SA_EXPECT_OK(transform->apply(first, a));
        SA_EXPECT_OK(transform->apply(second, b));

        expect_same_image(first.image, second.image);
        EXPECT_EQ(first.labels.size(), second.labels.size());
        EXPECT_TRUE(SushiAI::Test::boxes_inside(first));
    }
}
