/**************************************************************************/
/* test_global_response_norm.cpp                                          */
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
 * @file test_global_response_norm.cpp
 * @brief Tests GlobalResponseNorm against the host formula over two channels.
 * @author Mustafa Garip
 */

#include <cmath>
#include <cstddef>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/vision/blocks/global_response_norm.hpp>
#include "host_state_support.hpp"

using namespace SushiAI;
using Vision::Blocks::GlobalResponseNorm;
using Vision::Blocks::K_RESPONSE_NORM_EPSILON;
namespace SaTest = SushiAI::Test;

/** @brief Tests that each channel is scaled by its norm over the mean norm of the channels. */
TEST(Small_BlockGlobalResponseNorm, EachChannelIsScaledByItsShareOfTheNorm)
{
    GlobalResponseNorm layer;
    layer.channels = 2;
    // Channel 0 holds 3 and 4, channel 1 holds 0 and 1.
    const std::vector<double> x = {3.0, 0.0, 4.0, 1.0};
    const std::vector<double> gain = {2.0, 4.0};
    const std::vector<double> shift = {1.0, -1.0};

    const std::vector<double> y = SaTest::evaluate_module(
        layer, Shape{1, 1, 2, 2}, x, [&](const std::string& name, const Shape&) {
            return SaTest::ends_with(name, "weight") ? gain : shift;
        });

    const double norm_0 = std::sqrt(25.0 + K_RESPONSE_NORM_EPSILON);
    const double norm_1 = std::sqrt(1.0 + K_RESPONSE_NORM_EPSILON);
    const double mean = (norm_0 + norm_1) / 2.0 + K_RESPONSE_NORM_EPSILON;
    const std::vector<double> ratio = {norm_0 / mean, norm_1 / mean};
    ASSERT_EQ(y.size(), x.size());
    for (std::size_t at = 0; at < x.size(); ++at)
    {
        const std::size_t c = at % 2;
        EXPECT_NEAR(y[at], gain[c] * x[at] * ratio[c] + shift[c] + x[at], 1e-12);
    }
}
