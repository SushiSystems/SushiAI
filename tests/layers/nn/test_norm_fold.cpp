/**************************************************************************/
/* test_norm_fold.cpp                                                     */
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
 * @file test_norm_fold.cpp
 * @brief Tests the folding of a batch normalisation into its convolution.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <memory>
#include <vector>
#include <gtest/gtest.h>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiAI/allocation/host_copy.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/execution/host_execution_backend.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/nn/batch_norm2d.hpp>
#include <SushiAI/nn/conv2d.hpp>
#include <SushiAI/nn/lora_adapter.hpp>
#include <SushiAI/nn/model_state.hpp>
#include <SushiAI/nn/norm_fold.hpp>
#include <SushiAI/nn/trace.hpp>

using namespace SushiAI;

namespace
{
    /** @brief Provides a 1x1 convolution of two channels and the normalisation behind it. */
    class Small_NormFold : public ::testing::Test
    {
        protected:
            /** @brief Builds the two layers; neither is traced yet. */
            Small_NormFold()
                : convolution(NN::Conv2d::same_padded(2, 2, 1, 1)),
                  norm(2, NN::NormOptions{1.0, 0.1})
            {

            }

            /** @brief Holds the graph the cases trace into. */
            Graph::Graph graph;

            /** @brief Holds the convolution under test. */
            NN::Conv2d convolution;

            /** @brief Holds the normalisation under test, of epsilon 1. */
            NN::BatchNorm2d norm;
    };
} // namespace

/** @brief Tests that a trace no list was given to folds nothing. */
TEST_F(Small_NormFold, ATraceWithoutAListDoesNotFold)
{
    const Graph::GraphBuilder builder(graph);
    const NN::Trace trace = NN::Trace::evaluation(builder);

    EXPECT_FALSE(NN::folds_into(convolution, trace));
}

/** @brief Tests that a convolution with a bias of its own is left unfolded. */
TEST_F(Small_NormFold, AConvolutionWithItsOwnBiasDoesNotFold)
{
    const Graph::GraphBuilder builder(graph);
    NN::Trace trace = NN::Trace::evaluation(builder);
    NN::NormFoldList folds;
    trace.collect(folds);
    convolution.use_bias = true;

    EXPECT_FALSE(NN::folds_into(convolution, trace));
}

/** @brief Tests that a standardised weight is left unfolded: scaling it would be undone. */
TEST_F(Small_NormFold, AStandardisedConvolutionDoesNotFold)
{
    const Graph::GraphBuilder builder(graph);
    NN::Trace trace = NN::Trace::evaluation(builder);
    NN::NormFoldList folds;
    trace.collect(folds);
    convolution.weight_standardization = true;

    EXPECT_FALSE(NN::folds_into(convolution, trace));
}

/** @brief Tests that an adapted convolution is left unfolded: a fold scales the base alone. */
TEST_F(Small_NormFold, AnAdaptedConvolutionDoesNotFold)
{
    const Graph::GraphBuilder builder(graph);
    NN::Trace trace = NN::Trace::evaluation(builder);
    NN::NormFoldList folds;
    trace.collect(folds);
    convolution.adapter.attach(std::make_unique<NN::LoraAdapter>(NN::AdapterOptions{}));

    EXPECT_FALSE(NN::folds_into(convolution, trace));
}

/** @brief Tests that applying a traced fold gives W * s and beta - mean * s per channel. */
TEST_F(Small_NormFold, ApplyingAFoldScalesTheFiltersAndShiftsTheBias)
{
    const Graph::GraphBuilder builder(graph);
    const Graph::ValueID x = builder.input(Shape{1, 3, 3, 2}, "x");
    NN::Trace trace = NN::Trace::evaluation(builder);
    NN::NormFoldList folds;
    trace.collect(folds);
    static_cast<void>(NN::trace_folded(convolution, norm, trace, x));
    SA_EXPECT_OK(trace.status());
    ASSERT_EQ(folds.folds().size(), 1u);

    SA_ASSERT_OK_AND_ASSIGN(std::vector<NN::StateEntry> entries,
                            NN::list_state_entries(convolution, "conv"));
    SA_ASSERT_OK_AND_ASSIGN(const std::vector<NN::StateEntry> normalisation,
                            NN::list_state_entries(norm, "bn"));
    entries.insert(entries.end(), normalisation.begin(), normalisation.end());

    HostExecutionBackend backend;
    SA_ASSERT_OK_AND_ASSIGN(NN::ModelState state,
                            NN::ModelState::from_entries(backend.engine(), entries));
    const auto set = [&state](const char* name, const std::vector<double>& values)
    {
        SA_EXPECT_OK(write_reals(*state.tensor(name).value(), values));
    };
    set("conv.weight", {1.0, 2.0, 3.0, 4.0});
    set("bn.weight", {4.0, 3.0});
    set("bn.bias", {1.0, -1.0});
    set("bn.running_mean", {0.5, 2.0});
    set("bn.running_var", {3.0, 8.0});

    SA_EXPECT_OK(NN::apply_norm_folds(state, folds.folds()));

    // With epsilon 1 the variances give standard deviations 2 and 3, so s is {2, 1}.
    SA_ASSERT_OK_AND_ASSIGN(const std::vector<double> weight,
                            read_reals(*state.tensor("conv.weight").value()));
    SA_ASSERT_OK_AND_ASSIGN(const std::vector<double> bias,
                            read_reals(*state.tensor("bn.bias").value()));
    ASSERT_EQ(weight.size(), 4u);
    ASSERT_EQ(bias.size(), 2u);
    EXPECT_NEAR(weight[0], 2.0, 1e-6);
    EXPECT_NEAR(weight[1], 4.0, 1e-6);
    EXPECT_NEAR(weight[2], 3.0, 1e-6);
    EXPECT_NEAR(weight[3], 4.0, 1e-6);
    EXPECT_NEAR(bias[0], 0.0, 1e-6);
    EXPECT_NEAR(bias[1], -3.0, 1e-6);
}
