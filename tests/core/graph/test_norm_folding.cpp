/**************************************************************************/
/* test_norm_folding.cpp                                                  */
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
 * @file test_norm_folding.cpp
 * @brief Tests the pass that folds a batch normalisation into the convolution before it.
 * @author Mustafa Garip
 */

#include <SushiAI/graph/norm_folding.hpp>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/host_evaluator.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/graph/state_id.hpp>
#include <SushiAI/ops/ops.hpp>
#include <SushiAI/shape/shape.hpp>

using namespace SushiAI;
using Graph::GraphBuilder;
using Graph::NormFold;
using Graph::StateID;
using Graph::ValueID;

namespace
{
    /** @brief The constant the normalisation adds to its variance. */
    constexpr double K_EPSILON = 1.0;

    /** @brief The state identity of the first leaf; the others follow in declaration order. */
    constexpr std::uint64_t K_FIRST_STATE = 1;

    /** @brief Holds the graph of a convolution of one tap and the normalisation behind it. */
    struct Pair
    {
        Graph::Graph graph;                     /**< The traced nodes. */
        ValueID x = Graph::K_NO_VALUE;          /**< The [1, 1, 1, 1] image. */
        ValueID weight = Graph::K_NO_VALUE;     /**< The [1, 1, 1, 1] filter. */
        ValueID scale = Graph::K_NO_VALUE;      /**< Gamma. */
        ValueID shift = Graph::K_NO_VALUE;      /**< Beta. */
        ValueID mean = Graph::K_NO_VALUE;       /**< The running mean. */
        ValueID variance = Graph::K_NO_VALUE;   /**< The running variance. */
        ValueID image = Graph::K_NO_VALUE;      /**< The result of the convolution. */
        ValueID normalised = Graph::K_NO_VALUE; /**< The result of the normalisation. */
    };

    /**
     * @brief Builds the pair and binds its five state leaves to consecutive identities.
     *
     * The normalisation declares its leaves after the convolution, as two layers of a model do.
     */
    void build_pair(Pair& pair)
    {
        const GraphBuilder builder(pair.graph);
        pair.x = builder.input(Shape{1, 1, 1, 1}, "x");
        pair.weight = builder.parameter(Shape{1, 1, 1, 1}, "weight");
        SA_ASSERT_OK_AND_ASSIGN(pair.image, builder.conv2d(pair.x, pair.weight,
                                                           Graph::K_NO_VALUE,
                                                           Graph::ConvGeometry{}));
        pair.scale = builder.parameter(Shape{1}, "gamma");
        pair.shift = builder.parameter(Shape{1}, "beta");
        pair.mean = builder.parameter(Shape{1}, "mean");
        pair.variance = builder.parameter(Shape{1}, "variance");

        std::uint64_t identity = K_FIRST_STATE;
        for (const ValueID leaf : {pair.weight, pair.scale, pair.shift, pair.mean, pair.variance})
            pair.graph.bind_state_leaf(StateID{identity++}, leaf);

        SA_ASSERT_OK_AND_ASSIGN(const Graph::BatchNormFold fold,
                                builder.batchnorm_fold(pair.scale, pair.shift, pair.mean,
                                                       pair.variance, K_EPSILON));
        SA_ASSERT_OK_AND_ASSIGN(pair.normalised,
                                builder.channel_affine(pair.image, fold.scale, fold.shift));
    }

    /** @brief Runs the pass on @p pair with its normalised image observed. */
    std::vector<NormFold> fold(Pair& pair)
    {
        const std::vector<ValueID> observed{pair.normalised};
        return Graph::fold_batch_norms(
            pair.graph,
            SushiRuntime::span<const ValueID>(observed.data(), observed.size()));
    }

    /** @brief Returns how many nodes of @p graph are the operation @p op. */
    std::size_t count(const Graph::Graph& graph, OpID op)
    {
        std::size_t found = 0;
        for (const Graph::Node& node : graph.nodes())
            found += node.op == op ? 1u : 0u;
        return found;
    }

    /** @brief Returns how many reads of @p graph come before the node that writes the value. */
    std::size_t early_reads(const Graph::Graph& graph)
    {
        std::size_t early = 0;
        for (Graph::NodeID id = 0; id < static_cast<Graph::NodeID>(graph.node_count()); ++id)
        {
            for (const ValueID in : graph.node(id).inputs)
            {
                const Graph::NodeID producer = graph.value(in).producer;
                early += producer != Graph::K_NO_NODE && producer >= id ? 1u : 0u;
            }
        }
        return early;
    }

    /** @brief One reader that keeps a pair from being folded. */
    struct KeptRow
    {
        const char* name;               /**< The suffix of the test. */
        void (*add_reader)(Pair& pair); /**< Adds the reader to a built pair. */
    };

    /** @brief Names a row by its suffix. */
    std::string kept_row_name(const ::testing::TestParamInfo<KeptRow>& info)
    {
        return info.param.name;
    }

    /** @brief Reads the unnormalised image a second time. */
    void read_image(Pair& pair)
    {
        const GraphBuilder builder(pair.graph);
        SA_ASSERT_OK_AND_ASSIGN(const ValueID read, builder.exp(pair.image));
        static_cast<void>(read);
    }

    /** @brief Reads the filter in a second convolution. */
    void read_filter(Pair& pair)
    {
        const GraphBuilder builder(pair.graph);
        SA_ASSERT_OK_AND_ASSIGN(const ValueID read,
                                builder.conv2d(pair.normalised, pair.weight, Graph::K_NO_VALUE,
                                               Graph::ConvGeometry{}));
        static_cast<void>(read);
    }

    /** @brief Reads beta a second time. */
    void read_shift(Pair& pair)
    {
        const GraphBuilder builder(pair.graph);
        SA_ASSERT_OK_AND_ASSIGN(const ValueID read, builder.exp(pair.shift));
        static_cast<void>(read);
    }

    /** @brief Runs one case for each reader that keeps a pair. */
    class Small_NormFoldingKept : public ::testing::TestWithParam<KeptRow> {};
} // namespace

/** @brief Tests that a pair becomes a convolution whose bias is the shift of the norm. */
TEST(Small_NormFolding, APairBecomesAConvolutionWithTheShiftAsItsBias)
{
    Pair pair;
    ASSERT_NO_FATAL_FAILURE(build_pair(pair));

    static_cast<void>(fold(pair));

    EXPECT_EQ(count(pair.graph, Ops::K_CHANNEL_AFFINE.id), 0u);
    EXPECT_EQ(count(pair.graph, Ops::K_BATCHNORM_FOLD.id), 0u);
    ASSERT_EQ(count(pair.graph, Ops::K_BIAS_ADD.id), 1u);
    const Graph::NodeID image = pair.graph.value(pair.normalised).producer;
    ASSERT_NE(image, Graph::K_NO_NODE);
    const Graph::NodeID sum = pair.graph.value(pair.graph.node(image).inputs[0]).producer;
    ASSERT_NE(sum, Graph::K_NO_NODE);
    EXPECT_EQ(pair.graph.node(sum).op, Ops::K_BIAS_ADD.id);
    EXPECT_EQ(pair.graph.node(sum).inputs[1], pair.shift);
}

/** @brief Tests that the bias is added after the leaf the normalisation declares for it. */
TEST(Small_NormFolding, EveryRewrittenNodeStandsAfterTheValuesItReads)
{
    Pair pair;
    ASSERT_NO_FATAL_FAILURE(build_pair(pair));

    static_cast<void>(fold(pair));

    EXPECT_EQ(early_reads(pair.graph), 0u);
}

/** @brief Tests that the returned fold names the five tensors of the pair by their state. */
TEST(Small_NormFolding, AFoldNamesTheStateOfItsPair)
{
    Pair pair;
    ASSERT_NO_FATAL_FAILURE(build_pair(pair));

    const std::vector<NormFold> folds = fold(pair);

    ASSERT_EQ(folds.size(), 1u);
    EXPECT_EQ(folds[0].weight, StateID{K_FIRST_STATE});
    EXPECT_EQ(folds[0].scale, StateID{K_FIRST_STATE + 1});
    EXPECT_EQ(folds[0].shift, StateID{K_FIRST_STATE + 2});
    EXPECT_EQ(folds[0].mean, StateID{K_FIRST_STATE + 3});
    EXPECT_EQ(folds[0].variance, StateID{K_FIRST_STATE + 4});
    EXPECT_EQ(folds[0].epsilon, K_EPSILON);
}

/**
 * @brief Tests that the rewritten graph gives the normalised value over the folded state.
 *
 * With the filter 2, gamma 4, beta 1, mean 0.5 and variance 3 the image 3 normalises to
 * (6 - 0.5) * 4 / 2 + 1 = 12. The folded filter is 2 * 2 = 4 and the bias 1 - 0.5 * 2 = 0.
 */
TEST(Small_NormFolding, TheRewrittenGraphGivesTheNormalisedValue)
{
    Pair pair;
    ASSERT_NO_FATAL_FAILURE(build_pair(pair));
    static_cast<void>(fold(pair));
    Graph::HostEvaluator evaluator(pair.graph);
    SA_EXPECT_OK(evaluator.write(pair.x, {3}));
    SA_EXPECT_OK(evaluator.write(pair.weight, {4}));
    SA_EXPECT_OK(evaluator.write(pair.scale, {4}));
    SA_EXPECT_OK(evaluator.write(pair.shift, {0}));
    SA_EXPECT_OK(evaluator.write(pair.mean, {0.5}));
    SA_EXPECT_OK(evaluator.write(pair.variance, {3}));

    SA_EXPECT_OK(evaluator.run());

    SA_ASSERT_OK_AND_ASSIGN(const std::vector<double> result, evaluator.read(pair.normalised));
    ASSERT_EQ(result.size(), 1u);
    EXPECT_EQ(result[0], 12.0);
}

/** @brief Tests that a pair one of whose values another node reads stays as it was traced. */
TEST_P(Small_NormFoldingKept, APairWithAnotherReaderStays)
{
    Pair pair;
    ASSERT_NO_FATAL_FAILURE(build_pair(pair));
    ASSERT_NO_FATAL_FAILURE(GetParam().add_reader(pair));

    const std::vector<NormFold> folds = fold(pair);

    EXPECT_TRUE(folds.empty());
    EXPECT_EQ(count(pair.graph, Ops::K_CHANNEL_AFFINE.id), 1u);
}

INSTANTIATE_TEST_SUITE_P(Rows, Small_NormFoldingKept,
                         ::testing::Values(KeptRow{"Image", &read_image},
                                           KeptRow{"Filter", &read_filter},
                                           KeptRow{"Shift", &read_shift}),
                         kept_row_name);

/** @brief Tests that a convolution whose own result is observed keeps that result. */
TEST(Small_NormFolding, AnObservedConvolutionStays)
{
    Pair pair;
    ASSERT_NO_FATAL_FAILURE(build_pair(pair));
    const std::vector<ValueID> observed{pair.image, pair.normalised};

    const std::vector<NormFold> folds = Graph::fold_batch_norms(
        pair.graph, SushiRuntime::span<const ValueID>(observed.data(), observed.size()));

    EXPECT_TRUE(folds.empty());
    EXPECT_NE(pair.graph.value(pair.image).producer, Graph::K_NO_NODE);
}
