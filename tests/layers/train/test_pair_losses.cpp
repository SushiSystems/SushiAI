/**************************************************************************/
/* test_pair_losses.cpp                                                   */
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
 * @file test_pair_losses.cpp
 * @brief Tests InfoNCE and the SigLIP loss against the sums computed on the host.
 * @author Mustafa Garip
 */

#include <cmath>
#include <cstddef>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/train/pair_losses.hpp>

#include "graph_evaluation.hpp"

using namespace SushiAI;
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief The logits of three pairs; row i pairs column i. */
    const std::vector<double> K_LOGITS{2.0, -1.0, 0.5, 0.0, 1.5, -0.5, 1.0, 0.25, 3.0};

    class Medium_PairLosses : public SaTest::EngineTest
    {
        protected:
            /** @brief Returns @p loss over K_LOGITS, its transpose and identity positives. */
            double value_of(Train::PairLoss loss)
            {
                Graph::Graph graph;
                const Graph::GraphBuilder builder(graph);
                const Shape square{3, 3};
                const Graph::ValueID forward = builder.input(square, "f", DType::Float64);
                const Graph::ValueID backward = builder.input(square, "b", DType::Float64);
                const Graph::ValueID positives = builder.input(square, "p", DType::Float64);
                const Graph::ValueID excluded = builder.input(square, "e", DType::Float64);
                const Result<Graph::ValueID> emitted = loss(
                    builder, Train::ContrastiveMatrices{forward, backward}, positives, excluded);
                SA_EXPECT_OK(emitted.status());
                if (!emitted.has_value())
                    return 0.0;

                std::vector<double> transposed(9);
                for (std::size_t i = 0; i < 9; ++i)
                    transposed[i] = K_LOGITS[(i % 3) * 3 + i / 3];

                return SaTest::evaluate_graph(
                    backend(), graph,
                    {{forward, K_LOGITS},
                     {backward, transposed},
                     {positives, {1, 0, 0, 0, 1, 0, 0, 0, 1}},
                     {excluded, std::vector<double>(9, 0.0)}},
                    {emitted.value()})[0][0];
            }
    };
} // namespace

/** @brief Tests the mean of the row and the column cross entropy of the diagonal. */
TEST_F(Medium_PairLosses, InfoNceIsTheSymmetricCrossEntropy)
{
    double expected = 0.0;
    for (std::size_t i = 0; i < 3; ++i)
    {
        double row = 0.0;
        double column = 0.0;
        for (std::size_t j = 0; j < 3; ++j)
        {
            row += std::exp(K_LOGITS[i * 3 + j]);
            column += std::exp(K_LOGITS[j * 3 + i]);
        }
        expected += std::log(row) + std::log(column) - 2.0 * K_LOGITS[i * 4];
    }

    EXPECT_NEAR(value_of(&Train::emit_info_nce), expected / 6.0, 1e-12);
}

/** @brief Tests the sigmoid loss of every pair, positive or not, over the rows. */
TEST_F(Medium_PairLosses, SigLipSumsTheSigmoidLossOfEveryPair)
{
    double expected = 0.0;
    for (std::size_t i = 0; i < 9; ++i)
    {
        const double sign = i % 4 == 0 ? 1.0 : -1.0;
        expected += std::log1p(std::exp(-sign * K_LOGITS[i]));
    }

    EXPECT_NEAR(value_of(&Train::emit_sig_lip), expected / 3.0, 1e-12);
}
