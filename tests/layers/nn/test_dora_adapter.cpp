/**************************************************************************/
/* test_dora_adapter.cpp                                                  */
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
 * @file test_dora_adapter.cpp
 * @brief Tests the magnitude DoRA holds over a LoRA pair.
 * @author Mustafa Garip
 */

#include <cmath>
#include <cstddef>
#include <memory>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/nn/conv2d.hpp>
#include <SushiAI/nn/dora_adapter.hpp>
#include <SushiAI/nn/layers.hpp>
#include <tolerance.hpp>

#include "layer_run.hpp"

using namespace SushiAI;
namespace SaTest = SushiAI::Test;
using SaTest::ramp;

namespace
{
    /** @brief The rounded operations behind one output element of the linear case. */
    constexpr std::size_t K_OPERATIONS = 64;

    /** @brief Returns the adapter of rank 2 and alpha 4, so its scale is 2. */
    std::unique_ptr<NN::DoraAdapter> make_adapter()
    {
        NN::AdapterOptions options{};
        options.rank = 2;
        options.alpha = 4.0;
        return std::make_unique<NN::DoraAdapter>(options);
    }

    class Medium_DoraAdapter : public SaTest::EngineTest {};
} // namespace

/** @brief Tests that a zero up matrix and offset leave a convolution's output bit for bit. */
TEST_F(Medium_DoraAdapter, AtItsStartTheOutputIsTheBaseOutputBitForBit)
{
    NN::Conv2d base = NN::Conv2d::same_padded(2, 3, 3, 1);
    base.use_bias = true;
    NN::Conv2d adapted = base;
    adapted.adapter.attach(make_adapter());
    const Shape shape{1, 4, 4, 2};
    const std::vector<double> input = ramp(1 * 4 * 4 * 2, 0.13);
    SaTest::NamedValues values{{"weight", ramp(3 * 3 * 3 * 2, 0.03)},
                               {"bias", {0.5, -0.25, 1.0}}};

    const std::vector<double> plain =
        SaTest::run_module(backend(), base, shape, input, values);
    values["lora_a"] = ramp(2 * 3 * 3 * 2, 0.11);
    values["lora_b"] = std::vector<double>(3 * 2, 0.0);
    values["dora_magnitude"] = std::vector<double>(3, 0.0);

    EXPECT_EQ(SaTest::run_module(backend(), adapted, shape, input, values), plain);
}

/** @brief Tests y = (||W|| + d) / ||V|| V x + b with V = W + s B A, row by row. */
TEST_F(Medium_DoraAdapter, EachOutputTakesTheMagnitudeOfItsBaseRowPlusTheOffset)
{
    NN::Linear layer{3, 2};
    layer.adapter.attach(make_adapter());
    const std::vector<double> input = ramp(2 * 3, 0.4);
    const std::vector<double> weight = ramp(2 * 3, 0.2);
    const std::vector<double> bias{0.1, -0.3};
    const std::vector<double> down = ramp(2 * 3, 0.3);
    const std::vector<double> up = ramp(2 * 2, 0.5);
    const std::vector<double> offset{0.25, -0.1};

    const std::vector<double> out = SaTest::run_module(
        backend(), layer, Shape{2, 3}, input,
        {{"weight", weight}, {"bias", bias}, {"lora_a", down}, {"lora_b", up},
         {"dora_magnitude", offset}});

    ASSERT_EQ(out.size(), 4u);
    for (std::size_t o = 0; o < 2; ++o)
    {
        double base_squares = 0.0;
        double changed_squares = 0.0;
        std::vector<double> changed(3);
        for (std::size_t k = 0; k < 3; ++k)
        {
            const double w = weight[o * 3 + k];
            changed[k] = w + 2.0 * (up[o * 2] * down[k] + up[o * 2 + 1] * down[3 + k]);
            base_squares += w * w;
            changed_squares += changed[k] * changed[k];
        }

        const double gain =
            (std::sqrt(base_squares) + offset[o]) / std::sqrt(changed_squares);
        for (std::size_t row = 0; row < 2; ++row)
        {
            double expected = bias[o];
            for (std::size_t k = 0; k < 3; ++k)
                expected += gain * changed[k] * input[row * 3 + k];

            EXPECT_TRUE(TestSupport::is_within(TestSupport::measure_relative_error<double>(
                out[row * 2 + o], expected, K_OPERATIONS)));
        }
    }
}

/** @brief Tests that an output whose base row is zero stays finite. */
TEST_F(Medium_DoraAdapter, AZeroBaseRowStaysFinite)
{
    NN::Linear layer{3, 2};
    layer.adapter.attach(make_adapter());

    const std::vector<double> out = SaTest::run_module(
        backend(), layer, Shape{1, 3}, ramp(3, 0.4),
        {{"weight", std::vector<double>(6, 0.0)}, {"bias", {0.5, -0.5}},
         {"lora_a", ramp(6, 0.3)}, {"lora_b", std::vector<double>(4, 0.0)},
         {"dora_magnitude", std::vector<double>(2, 0.0)}});

    EXPECT_EQ(out, (std::vector<double>{0.5, -0.5}));
}
