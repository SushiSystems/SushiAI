/**************************************************************************/
/* test_contrastive_logits.cpp                                            */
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
 * @file test_contrastive_logits.cpp
 * @brief Tests the pairing, the refusals and the similarity matrices of contrastive logits.
 * @author Mustafa Garip
 */

#include <cmath>
#include <cstddef>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/nn/model_outputs.hpp>
#include <SushiAI/train/contrastive_logits.hpp>

#include "graph_evaluation.hpp"

using namespace SushiAI;
namespace SaTest = SushiAI::Test;
using SaTest::require_value;

namespace
{
    /** @brief Returns the sources of two outputs "a" and "b" at temperature 0.5. */
    Train::ContrastiveSources diagonal_sources()
    {
        Train::ContrastiveSources sources;
        sources.anchor = require_value(Train::ObjectiveOutput::named("a"));
        sources.partner = require_value(Train::ObjectiveOutput::named("b"));
        sources.temperature = 0.5;
        return sources;
    }

    class Medium_ContrastiveLogits : public SaTest::EngineTest {};
} // namespace

/** @brief Tests which column is positive and which pairs are left out. */
TEST(Small_ContrastiveLogits, PairingNamesThePartnerAndLeavesOutARowsOwnView)
{
    Train::ContrastiveSources views;
    views.pairing = Train::ContrastivePairing::Adjacent;
    const Train::ContrastiveLogits adjacent(4, views);
    const Train::ContrastiveLogits diagonal(4, diagonal_sources());

    EXPECT_EQ(adjacent.partner_of(0), 1);
    EXPECT_EQ(adjacent.partner_of(3), 2);
    EXPECT_TRUE(adjacent.is_excluded(1, 1));
    EXPECT_FALSE(adjacent.is_excluded(1, 0));
    EXPECT_EQ(diagonal.partner_of(2), 2);
    EXPECT_FALSE(diagonal.is_excluded(2, 2));
}

/** @brief Tests that sources no step can use are refused. */
TEST(Small_ContrastiveLogits, RefusesSourcesNoStepCanUse)
{
    Train::ContrastiveSources views;
    views.pairing = Train::ContrastivePairing::Adjacent;
    Train::ContrastiveSources partnered = diagonal_sources();
    partnered.pairing = Train::ContrastivePairing::Adjacent;
    Train::ContrastiveSources cold = diagonal_sources();
    cold.temperature = 0.0;

    SA_EXPECT_OK(Train::ContrastiveLogits::check(4, views));
    SA_EXPECT_FAILURE(Train::ContrastiveLogits::check(5, views),
                      StatusCode::InvalidDescription, "even");
    SA_EXPECT_FAILURE(Train::ContrastiveLogits::check(4, partnered),
                      StatusCode::InvalidDescription, "partner");
    SA_EXPECT_FAILURE(Train::ContrastiveLogits::check(4, Train::ContrastiveSources{}),
                      StatusCode::InvalidDescription, "partner_output");
    SA_EXPECT_FAILURE(Train::ContrastiveLogits::check(4, cold),
                      StatusCode::InvalidDescription, "temperature");
}

/** @brief Tests both directions against the cosines computed on the host. */
TEST_F(Medium_ContrastiveLogits, BothDirectionsHoldTheScaledCosines)
{
    const std::vector<double> a{1.0, 2.0, -1.0, 0.5};
    const std::vector<double> b{0.5, 0.5, 3.0, -4.0};
    Graph::Graph graph;
    const Graph::GraphBuilder builder(graph);
    const Graph::ValueID left = builder.input(Shape{2, 2}, "a", DType::Float64);
    const Graph::ValueID right = builder.input(Shape{2, 2}, "b", DType::Float64);
    NN::ModelOutputs outputs;
    SA_EXPECT_OK(outputs.add("a", left));
    SA_EXPECT_OK(outputs.add("b", right));

    SA_ASSERT_OK_AND_ASSIGN(
        const Train::ContrastiveMatrices matrices,
        Train::ContrastiveLogits(2, diagonal_sources()).emit(builder, outputs));
    const std::vector<std::vector<double>> read = SaTest::evaluate_graph(
        backend(), graph, {{left, a}, {right, b}}, {matrices.forward, matrices.backward});

    for (std::size_t i = 0; i < 2; ++i)
    {
        for (std::size_t j = 0; j < 2; ++j)
        {
            const double dot = a[i * 2] * b[j * 2] + a[i * 2 + 1] * b[j * 2 + 1];
            const double cosine = dot / std::hypot(a[i * 2], a[i * 2 + 1]) /
                                  std::hypot(b[j * 2], b[j * 2 + 1]);

            EXPECT_NEAR(read[0][i * 2 + j], 2.0 * cosine, 1e-12);
            EXPECT_NEAR(read[1][j * 2 + i], 2.0 * cosine, 1e-12);
        }
    }
}
