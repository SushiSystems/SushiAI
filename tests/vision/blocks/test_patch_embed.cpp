/**************************************************************************/
/* test_patch_embed.cpp                                                   */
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
 * @file test_patch_embed.cpp
 * @brief Tests the token order of PatchEmbed, its shape rule and its gradient.
 * @author Mustafa Garip
 */

#include <string>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/nn/trace.hpp>
#include <SushiAI/vision/blocks/patch_embed.hpp>
#include <support/gradient_probe.hpp>
#include "host_state_support.hpp"

using namespace SushiAI;
using Vision::Blocks::PatchEmbed;
using Vision::Blocks::PatchEmbedOptions;
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief Describes a patch side of 2 over one channel into two-wide tokens. */
    PatchEmbedOptions two_by_two(std::int64_t registers)
    {
        PatchEmbedOptions options;
        options.channels = 1;
        options.dim = 2;
        options.patch = 2;
        options.registers = registers;

        return options;
    }

    /** @brief Keeps the top-left and the bottom-right pixel of each patch. */
    std::vector<double> corner_state(const std::string& name, const Shape& shape)
    {
        if (SaTest::ends_with(name, "bias"))
            return SaTest::filled(shape, 0.0);
        if (SaTest::ends_with(name, "register_tokens"))
            return {7.0, 8.0};

        return {1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0};
    }

    class Medium_BlockPatchEmbed : public SaTest::EngineTest {};
} // namespace

/** @brief Tests that the register token comes first and the patches follow row by row. */
TEST(Small_BlockPatchEmbed, RegisterTokensComeBeforeThePatches)
{
    PatchEmbed embed(two_by_two(1));

    const std::vector<double> tokens = SaTest::evaluate_module(
        embed, Shape{1, 4, 4, 1}, SaTest::ramp(16), corner_state);

    EXPECT_EQ(tokens, (std::vector<double>{7, 8, 1, 6, 3, 8, 9, 14, 11, 16}));
}

/** @brief Tests that the shape counts the registers and the patches. */
TEST(Small_BlockPatchEmbed, TheShapeCountsRegistersAndPatches)
{
    const PatchEmbed embed(two_by_two(3));

    EXPECT_EQ(embed.output_shape(Shape{8, 6, 1}).value(), (Shape{15, 2}));
    SA_EXPECT_FAILURE(embed.output_shape(Shape{7, 6, 1}).status(),
                      StatusCode::InvalidDescription, "multiples of 2");
}

/** @brief Tests the gradient of the image through the patches and the registers. */
TEST_F(Medium_BlockPatchEmbed, TheInputGradientMatchesCentralDifferences)
{
    PatchEmbed embed(two_by_two(1));
    SaTest::GradientProbe probe(
        backend(), Shape{1, 16},
        [&embed](const Graph::GraphBuilder& builder, Graph::ValueID x) {
            const Graph::ValueID image = builder.reshape(x, Shape{1, 4, 4, 1}).value();
            const Graph::ValueID tokens = embed.forward(NN::Trace::evaluation(builder), image);
            return builder.log_softmax(builder.reshape(tokens, Shape{1, 10}).value());
        },
        SaTest::GradientProbeOptions::noise_filled(11));
    std::vector<double> point = SaTest::ramp(16);
    for (double& value : point)
        value *= 0.1;

    SaTest::expect_gradient_matches(probe, point);
}
