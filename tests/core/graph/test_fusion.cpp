/**************************************************************************/
/* test_fusion.cpp                                                        */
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
 * @file test_fusion.cpp
 * @brief Tests the matches and the refusals of the static fusion pass on synthetic graphs.
 * @author Mustafa Garip
 */

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/ops/ops.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/fusion.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/shape/shape.hpp>

using namespace SushiAI;
using Graph::DeclinedFusion;
using Graph::FusedForm;
using Graph::FusionDecline;
using Graph::FusionOptions;
using Graph::FusionReport;
using Graph::GraphBuilder;
using Graph::K_NO_NODE;
using Graph::NodeID;
using Graph::ValueID;

namespace
{
    constexpr int64_t K_ROWS = 4;
    constexpr int64_t K_IN_FEATURES = 3;
    constexpr int64_t K_OUT_FEATURES = 5;

    /**
     * @struct LinearTrace
     * @brief One traced affine layer, with the ids a test wants to name.
     */
    struct LinearTrace
    {
        ValueID x = Graph::K_NO_VALUE;
        ValueID weight = Graph::K_NO_VALUE;
        ValueID bias = Graph::K_NO_VALUE;
        ValueID product = Graph::K_NO_VALUE;   /**< The MATMUL's result. */
        ValueID biased = Graph::K_NO_VALUE;    /**< The BIAS_ADD's result. */
    };

    /** @brief Emits x -> matmul -> bias_add, the shape every case below builds on. */
    LinearTrace trace_linear(const GraphBuilder& builder)
    {
        LinearTrace layer;
        layer.x = builder.input(Shape{K_ROWS, K_IN_FEATURES}, "x");
        layer.weight = builder.parameter(Shape{K_OUT_FEATURES, K_IN_FEATURES}, "w");
        layer.bias = builder.parameter(Shape{K_OUT_FEATURES}, "b");
        // The extents above fit, so a refusal is a defect of the builder: value() stops the test.
        layer.product = builder.matmul(layer.x, layer.weight, false, true).value();
        layer.biased = builder.bias_add(layer.product, layer.bias).value();
        return layer;
    }

    /** @brief How many nodes of @p op the graph holds. */
    std::size_t count_op(const Graph::Graph& graph, OpID op)
    {
        std::size_t total = 0;
        for (const Graph::Node& node : graph.nodes())
            if (node.op == op) ++total;
        return total;
    }

    /** @brief Whether the report holds a decline with @p reason. */
    bool declined_for(const FusionReport& report, FusionDecline reason)
    {
        const auto declines = report.declined();
        return std::any_of(declines.begin(), declines.end(),
                           [reason](const DeclinedFusion& d) { return d.reason == reason; });
    }

    class Small_Fusion : public ::testing::Test {};

    /** @brief Expects every input of every node of @p graph to be written by an earlier node. */
    void expect_topological_order(const Graph::Graph& graph)
    {
        for (NodeID id = 0; id < static_cast<NodeID>(graph.node_count()); ++id)
            for (ValueID in : graph.node(id).inputs)
            {
                const NodeID producer = graph.value(in).producer;
                if (producer == K_NO_NODE) continue;
                EXPECT_LT(producer, id) << "node " << id << " reads value " << in
                                        << ", which node " << producer << " writes later";
            }
    }

    /**
     * @brief Traces a linear layer and a ReLU over it into @p graph, names the layer's output as
     * read by the caller after every replay, and fuses.
     */
    FusionReport fuse_with_the_linear_output_observed(Graph::Graph& graph)
    {
        const GraphBuilder builder(graph);
        const LinearTrace layer = trace_linear(builder);
        const ValueID activated = builder.relu(layer.biased).value();

        const std::vector<ValueID> observed{layer.biased, activated};
        FusionOptions options;
        options.observed = SushiRuntime::span<const ValueID>(observed.data(), observed.size());
        return Graph::fuse(graph, options);
    }

    /** @brief Runs each case once for every form that is given. */
    class Small_FusionFormIdentity : public ::testing::TestWithParam<FusedForm> {};

    /** @brief Runs each case once for every form that adds no second output. */
    class Small_FusionFormWithoutSpill : public ::testing::TestWithParam<FusedForm> {};
}

/** @brief Tests that a form maps to a declared operation identity and back to itself. */
TEST_P(Small_FusionFormIdentity, RoundTripsThroughItsOperationIdentity)
{
    // Every form round-trips through its operation identity; see tests/core/graph/README.md.
    const FusedForm form = GetParam();
    const OpID op = Graph::fused_form_op(form);

    EXPECT_NE(Ops::name_of(op), "sushiai.unknown")
        << Graph::fused_form_name(form) << " has no declared identity";
    EXPECT_EQ(Graph::fused_form_of(op), form)
        << Graph::fused_form_name(form) << " does not round-trip";
}

INSTANTIATE_TEST_SUITE_P(Forms, Small_FusionFormIdentity,
                         ::testing::Values(FusedForm::GEMMBias, FusedForm::GEMMBiasReLU,
                                           FusedForm::GEMMBiasSigmoid, FusedForm::GEMMBiasTanh,
                                           FusedForm::GEMMBiasGELU, FusedForm::ExpSubScale));

/** @brief Tests that an operation no form stands for maps to no form. */
TEST_F(Small_Fusion, AnOperationOfNoFormMapsToNoForm)
{
    EXPECT_EQ(Graph::fused_form_of(Ops::K_MATMUL.id), FusedForm::None);
    EXPECT_EQ(Graph::fused_form_of(Ops::K_RELU.id), FusedForm::None);
}

/** @brief Tests that an activation survives fusion exactly when its gradient reads its output. */
TEST_F(Small_Fusion, AnActivationSurvivesFusionWhenItsGradientReadsItsOutput)
{
    // RELU's gradient reads its output, so it survives fusion; see tests/core/graph/README.md.
    EXPECT_TRUE(Ops::activation_survives_fusion(Ops::K_RELU.id));
    EXPECT_TRUE(Ops::activation_survives_fusion(Ops::K_SIGMOID.id));
    EXPECT_TRUE(Ops::activation_survives_fusion(Ops::K_TANH.id));

    // GELU's gradient reads the pre-activation; see tests/core/graph/README.md.
    EXPECT_FALSE(Ops::activation_survives_fusion(Ops::K_GELU.id));
}

/** @brief Tests that only the catalog entry that spills folds GELU. */
TEST_F(Small_Fusion, OnlyTheEntryThatSpillsFoldsGELU)
{
    // Only the entry that spills folds GELU; see tests/core/graph/README.md.
    EXPECT_TRUE(Graph::catalog_folds_activation(Ops::K_GELU.id));
    EXPECT_TRUE(Graph::fused_form_spills(FusedForm::GEMMBiasGELU));

    // Not an activation at all, so the question does not apply to it.
    EXPECT_FALSE(Graph::catalog_folds_activation(Ops::K_MATMUL.id));
    EXPECT_FALSE(Graph::catalog_folds_activation(Ops::K_EXP.id));
}

/** @brief Tests that a form other than the GELU one grows no second output. */
TEST_P(Small_FusionFormWithoutSpill, GrowsNoSecondOutput)
{
    EXPECT_FALSE(Graph::fused_form_spills(GetParam()))
        << Graph::fused_form_name(GetParam()) << " grew a second output without a reason";
}

INSTANTIATE_TEST_SUITE_P(Forms, Small_FusionFormWithoutSpill,
                         ::testing::Values(FusedForm::GEMMBias, FusedForm::GEMMBiasReLU,
                                           FusedForm::GEMMBiasSigmoid, FusedForm::GEMMBiasTanh,
                                           FusedForm::ExpSubScale));

/** @brief Tests that a form names the activation it folds, or the leaf when it folds none. */
TEST_F(Small_Fusion, AFormNamesTheActivationItFolds)
{
    EXPECT_EQ(Graph::fused_form_activation(FusedForm::GEMMBias), Ops::K_LEAF.id);
    EXPECT_EQ(Graph::fused_form_activation(FusedForm::GEMMBiasReLU), Ops::K_RELU.id);
    EXPECT_EQ(Graph::fused_form_activation(FusedForm::GEMMBiasGELU), Ops::K_GELU.id);
}

/** @brief Tests that a matmul and a bias add become one node. */
TEST_F(Small_Fusion, AMatmulAndABiasAddBecomeOneNode)
{
    Graph::Graph graph;
    const GraphBuilder builder(graph);
    const LinearTrace layer = trace_linear(builder);

    const std::vector<ValueID> observed{layer.biased};
    FusionOptions options;
    options.observed = SushiRuntime::span<const ValueID>(observed.data(), observed.size());

    const FusionReport report = Graph::fuse(graph, options);

    ASSERT_EQ(report.count(FusedForm::GEMMBias), 1u);
    EXPECT_EQ(count_op(graph, Ops::K_MATMUL.id), 0u);
    EXPECT_EQ(count_op(graph, Ops::K_BIAS_ADD.id), 0u);
    EXPECT_EQ(count_op(graph, Ops::K_GEMM_BIAS.id), 1u);

    // The fused node writes the value the caller named; see tests/core/graph/README.md.
    ASSERT_EQ(report.fused().size(), 1u);
    EXPECT_EQ(report.fused()[0].result, layer.biased);
    ASSERT_NE(graph.value(layer.biased).producer, K_NO_NODE);

    const Graph::Node& fused = graph.node(graph.value(layer.biased).producer);
    ASSERT_EQ(fused.inputs.size(), 3u);
    EXPECT_EQ(fused.inputs[0], layer.x);
    EXPECT_EQ(fused.inputs[1], layer.weight);
    EXPECT_EQ(fused.inputs[2], layer.bias);

    // The transposition flags survive the fusion; see tests/core/graph/README.md.
    EXPECT_FALSE(fused.attributes.flag(0));
    EXPECT_TRUE(fused.attributes.flag(1));

    // The intermediate is nobody's output now.
    EXPECT_EQ(graph.value(layer.product).producer, K_NO_NODE);
}

/** @brief Tests that the longest match wins over the shorter one inside it. */
TEST_F(Small_Fusion, TheLongestMatchWinsOverTheShorterOneInsideIt)
{
    // The matcher walks roots in reverse; see tests/core/graph/README.md.
    Graph::Graph graph;
    const GraphBuilder builder(graph);
    const LinearTrace layer = trace_linear(builder);
    SA_ASSERT_OK_AND_ASSIGN(const ValueID activated, builder.relu(layer.biased));

    const std::vector<ValueID> observed{activated};
    FusionOptions options;
    options.observed = SushiRuntime::span<const ValueID>(observed.data(), observed.size());

    const FusionReport report = Graph::fuse(graph, options);

    EXPECT_EQ(report.count(FusedForm::GEMMBiasReLU), 1u);
    EXPECT_EQ(report.count(FusedForm::GEMMBias), 0u);
    EXPECT_EQ(graph.node_count(), report.nodes_before() - 2u);
}

/** @brief Tests that the elementwise tail of the cross entropy gradient becomes one pass. */
TEST_F(Small_Fusion, TheCrossEntropyGradientsElementwiseTailBecomesOnePass)
{
    Graph::Graph graph;
    const GraphBuilder builder(graph);

    const ValueID log_probs = builder.input(Shape{K_ROWS, K_OUT_FEATURES}, "log_probs");
    const ValueID targets = builder.input(Shape{K_ROWS, K_OUT_FEATURES}, "targets");
    SA_ASSERT_OK_AND_ASSIGN(const ValueID probabilities, builder.exp(log_probs));
    SA_ASSERT_OK_AND_ASSIGN(const ValueID difference, builder.sub(probabilities, targets));
    SA_ASSERT_OK_AND_ASSIGN(const ValueID scaled, builder.scale(difference, 0.25));

    const std::vector<ValueID> observed{scaled};
    FusionOptions options;
    options.observed = SushiRuntime::span<const ValueID>(observed.data(), observed.size());

    const FusionReport report = Graph::fuse(graph, options);

    ASSERT_EQ(report.count(FusedForm::ExpSubScale), 1u);

    const Graph::Node& fused = graph.node(graph.value(scaled).producer);
    ASSERT_EQ(fused.inputs.size(), 2u);
    EXPECT_EQ(fused.inputs[0], log_probs);
    EXPECT_EQ(fused.inputs[1], targets);
    EXPECT_DOUBLE_EQ(fused.attributes.get(0), 0.25);
    EXPECT_EQ(graph.value(probabilities).producer, K_NO_NODE);
    EXPECT_EQ(graph.value(difference).producer, K_NO_NODE);
}

/** @brief Tests that a subtraction with its operands the other way round does not match. */
TEST_F(Small_Fusion, ASubtractionWithItsOperandsTheOtherWayRoundDoesNotMatch)
{
    // The entry's link position refuses swapped operands; see tests/core/graph/README.md.
    Graph::Graph graph;
    const GraphBuilder builder(graph);

    const ValueID a = builder.input(Shape{K_ROWS, K_OUT_FEATURES}, "a");
    const ValueID b = builder.input(Shape{K_ROWS, K_OUT_FEATURES}, "b");
    SA_ASSERT_OK_AND_ASSIGN(const ValueID exponent, builder.exp(a));
    SA_ASSERT_OK_AND_ASSIGN(const ValueID difference, builder.sub(b, exponent));
    SA_ASSERT_OK_AND_ASSIGN(const ValueID scaled, builder.scale(difference, 0.5));

    const std::vector<ValueID> observed{scaled};
    FusionOptions options;
    options.observed = SushiRuntime::span<const ValueID>(observed.data(), observed.size());

    const FusionReport report = Graph::fuse(graph, options);

    EXPECT_EQ(report.count(FusedForm::ExpSubScale), 0u);
    EXPECT_EQ(report.nodes_after(), report.nodes_before());
}

/** @brief Tests that an intermediate with a second consumer is not fused away. */
TEST_F(Small_Fusion, AnIntermediateWithASecondConsumerIsNotFusedAway)
{
    Graph::Graph graph;
    const GraphBuilder builder(graph);
    const LinearTrace layer = trace_linear(builder);

    // The MATMUL result has a second reader; see tests/core/graph/README.md.
    SA_ASSERT_OK_AND_ASSIGN(const ValueID also, builder.scale(layer.product, 2.0));

    const std::vector<ValueID> observed{layer.biased, also};
    FusionOptions options;
    options.observed = SushiRuntime::span<const ValueID>(observed.data(), observed.size());

    const FusionReport report = Graph::fuse(graph, options);

    EXPECT_TRUE(report.fused().empty());
    EXPECT_TRUE(declined_for(report, FusionDecline::ValueHasOtherConsumers));
    EXPECT_EQ(count_op(graph, Ops::K_MATMUL.id), 1u);
    EXPECT_EQ(count_op(graph, Ops::K_BIAS_ADD.id), 1u);
}

/** @brief Tests that an intermediate the caller reads by id is declined as observed. */
TEST_F(Small_Fusion, AnIntermediateTheCallerReadsByIDIsNotFusedAway)
{
    Graph::Graph graph;

    // The training loop reads `biased` after every replay; see tests/core/graph/README.md.
    const FusionReport report = fuse_with_the_linear_output_observed(graph);

    EXPECT_EQ(report.count(FusedForm::GEMMBiasReLU), 0u);
    EXPECT_TRUE(declined_for(report, FusionDecline::ValueIsObserved));
}

/** @brief Tests that the shorter form still fuses around an observed value. */
TEST_F(Small_Fusion, TheShorterFormStillFusesAroundAnObservedIntermediate)
{
    Graph::Graph graph;

    const FusionReport report = fuse_with_the_linear_output_observed(graph);

    EXPECT_EQ(report.count(FusedForm::GEMMBias), 1u);
}

/** @brief Tests that a parameter is protected without being listed. */
TEST_F(Small_Fusion, AParameterIsProtectedWithoutBeingListed)
{
    // A persistent value is protected without being listed; see tests/core/graph/README.md.
    Graph::Graph graph;
    const GraphBuilder builder(graph);

    const ValueID a = builder.input(Shape{K_ROWS, K_OUT_FEATURES}, "a");
    const ValueID b = builder.input(Shape{K_ROWS, K_OUT_FEATURES}, "b");
    SA_ASSERT_OK_AND_ASSIGN(const ValueID exponent, builder.exp(a));

    // The exp's result is forced into a persistent class; see tests/core/graph/README.md.
    graph.value(exponent).lifetime = Graph::Lifetime::OptimizerState;

    SA_ASSERT_OK_AND_ASSIGN(const ValueID difference, builder.sub(exponent, b));
    SA_EXPECT_OK(builder.scale(difference, 0.5));

    const FusionReport report = Graph::fuse(graph, FusionOptions{});

    EXPECT_EQ(report.count(FusedForm::ExpSubScale), 0u);
    EXPECT_TRUE(declined_for(report, FusionDecline::ValueIsObserved));
}

/** @brief Tests that an activation differentiated at its input folds because the entry spills. */
TEST_F(Small_Fusion, AnActivationDifferentiatedAtItsInputFoldsOnlyBecauseTheEntrySpills)
{
    // The fused node keeps writing the pre-activation; see tests/core/graph/README.md.
    Graph::Graph graph;
    const GraphBuilder builder(graph);
    const LinearTrace layer = trace_linear(builder);

    SA_ASSERT_OK_AND_ASSIGN(const ValueID activated, builder.gelu(layer.biased));
    const ValueID upstream = builder.input(Shape{K_ROWS, K_OUT_FEATURES}, "dy");
    SA_ASSERT_OK_AND_ASSIGN(const ValueID gradient,
                            builder.activation_backward(Ops::K_GELU_BACKWARD.id, upstream,
                                                        layer.biased));

    const std::vector<ValueID> observed{activated, gradient};
    FusionOptions options;
    options.observed = SushiRuntime::span<const ValueID>(observed.data(), observed.size());

    const FusionReport report = Graph::fuse(graph, options);

    ASSERT_EQ(report.count(FusedForm::GEMMBiasGELU), 1u) << report.to_string();
    EXPECT_EQ(count_op(graph, Ops::K_GELU.id), 0u);
    EXPECT_EQ(count_op(graph, Ops::K_MATMUL.id), 0u);
    EXPECT_EQ(count_op(graph, Ops::K_BIAS_ADD.id), 0u);

    // The pre-activation is the fused node's second output; see tests/core/graph/README.md.
    ASSERT_EQ(report.fused().size(), 1u);
    EXPECT_EQ(report.fused()[0].result, activated);
    EXPECT_EQ(report.fused()[0].spilled, layer.biased);

    const NodeID producer = graph.value(layer.biased).producer;
    ASSERT_NE(producer, K_NO_NODE) << "the pre-activation has no producer - the spill was lost";
    EXPECT_EQ(producer, graph.value(activated).producer)
        << "the spill and the result must come from the same node";

    const Graph::Node& fused = graph.node(producer);
    ASSERT_EQ(fused.outputs.size(), 2u);
    EXPECT_EQ(fused.outputs[0], activated);
    EXPECT_EQ(fused.outputs[1], layer.biased);

    // Only the MATMUL's result is reported as eliminated; see tests/core/graph/README.md.
    EXPECT_EQ(report.fused()[0].eliminated, std::vector<ValueID>{layer.product});
    EXPECT_EQ(graph.value(layer.product).producer, K_NO_NODE);

    // And gelu_backward still reads the pre-activation, not the result.
    const Graph::Node& backward = graph.node(graph.value(gradient).producer);
    ASSERT_EQ(backward.inputs.size(), 2u);
    EXPECT_EQ(backward.inputs[1], layer.biased);
}

/** @brief Tests that a spilled pre activation read before the fused node is refused. */
TEST_F(Small_Fusion, ASpilledPreActivationReadBeforeTheFusedNodeIsRefused)
{
    // A reader before the fused node would break the order; see tests/core/graph/README.md.
    Graph::Graph graph;
    const GraphBuilder builder(graph);
    const LinearTrace layer = trace_linear(builder);

    // Emitted *before* the GELU, unlike the backward node in the case above.
    SA_ASSERT_OK_AND_ASSIGN(const ValueID early, builder.scale(layer.biased, 2.0));
    SA_ASSERT_OK_AND_ASSIGN(const ValueID activated, builder.gelu(layer.biased));

    const std::vector<ValueID> observed{early, activated};
    FusionOptions options;
    options.observed = SushiRuntime::span<const ValueID>(observed.data(), observed.size());

    const FusionReport report = Graph::fuse(graph, options);

    EXPECT_EQ(report.count(FusedForm::GEMMBiasGELU), 0u) << report.to_string();
    EXPECT_TRUE(declined_for(report, FusionDecline::SpillReadTooEarly));

    // The shorter form still fuses after the refusal; see tests/core/graph/README.md.
    EXPECT_EQ(report.count(FusedForm::GEMMBias), 1u);
    EXPECT_EQ(count_op(graph, Ops::K_GELU.id), 1u);
}

/** @brief Tests that a spilled pre activation may be read from outside the graph. */
TEST_F(Small_Fusion, ASpilledPreActivationMayBeReadFromOutsideTheGraph)
{
    // A spilled pre-activation may be named as observed; see tests/core/graph/README.md.
    Graph::Graph graph;
    const GraphBuilder builder(graph);
    const LinearTrace layer = trace_linear(builder);
    SA_ASSERT_OK_AND_ASSIGN(const ValueID activated, builder.gelu(layer.biased));

    const std::vector<ValueID> observed{layer.biased, activated};
    FusionOptions options;
    options.observed = SushiRuntime::span<const ValueID>(observed.data(), observed.size());

    const FusionReport report = Graph::fuse(graph, options);

    EXPECT_EQ(report.count(FusedForm::GEMMBiasGELU), 1u) << report.to_string();
    EXPECT_FALSE(declined_for(report, FusionDecline::ValueIsObserved));
    EXPECT_NE(graph.value(layer.biased).producer, K_NO_NODE);
}

/** @brief Tests that the GELU fold still obeys every other refusal. */
TEST_F(Small_Fusion, TheGELUFoldStillObeysEveryOtherRefusal)
{
    // A spill licenses one interior value and no other; see tests/core/graph/README.md.
    Graph::Graph graph;
    const GraphBuilder builder(graph);
    const LinearTrace layer = trace_linear(builder);

    SA_ASSERT_OK_AND_ASSIGN(const ValueID also, builder.scale(layer.product, 2.0));
    SA_ASSERT_OK_AND_ASSIGN(const ValueID activated, builder.gelu(layer.biased));

    const std::vector<ValueID> observed{also, activated};
    FusionOptions options;
    options.observed = SushiRuntime::span<const ValueID>(observed.data(), observed.size());

    const FusionReport report = Graph::fuse(graph, options);

    EXPECT_TRUE(report.fused().empty()) << report.to_string();
    EXPECT_TRUE(declined_for(report, FusionDecline::ValueHasOtherConsumers));
    EXPECT_EQ(count_op(graph, Ops::K_MATMUL.id), 1u);
}

/** @brief Tests that disabling the GELU form falls back to the shorter one. */
TEST_F(Small_Fusion, DisablingTheGELUFormFallsBackToTheShorterOne)
{
    Graph::Graph graph;
    const GraphBuilder builder(graph);
    const LinearTrace layer = trace_linear(builder);
    SA_ASSERT_OK_AND_ASSIGN(const ValueID activated, builder.gelu(layer.biased));

    const std::vector<ValueID> observed{activated};
    const std::vector<FusedForm> off{FusedForm::GEMMBiasGELU};

    FusionOptions options;
    options.observed = SushiRuntime::span<const ValueID>(observed.data(), observed.size());
    options.disabled = SushiRuntime::span<const FusedForm>(off.data(), off.size());

    const FusionReport report = Graph::fuse(graph, options);

    EXPECT_EQ(report.count(FusedForm::GEMMBiasGELU), 0u);
    EXPECT_EQ(report.count(FusedForm::GEMMBias), 1u);
    EXPECT_TRUE(declined_for(report, FusionDecline::Disabled));

    // The GELU left outside is not reported as unfoldable; see tests/core/graph/README.md.
    EXPECT_FALSE(declined_for(report, FusionDecline::GradientNeedsPreActivation));
    EXPECT_FALSE(declined_for(report, FusionDecline::NoCatalogEntry));
}

/** @brief Tests that a recoverable activation next to a fused GEMM is folded and not reported. */
TEST_F(Small_Fusion, ARecoverableActivationNextToAFusedGEMMIsFoldedNotReported)
{
    // ReLU's gradient reads its own result, so it folds; see tests/core/graph/README.md.
    Graph::Graph graph;
    const GraphBuilder builder(graph);
    const LinearTrace layer = trace_linear(builder);

    SA_ASSERT_OK_AND_ASSIGN(const ValueID activated, builder.relu(layer.biased));
    const ValueID upstream = builder.input(Shape{K_ROWS, K_OUT_FEATURES}, "dy");
    SA_ASSERT_OK_AND_ASSIGN(const ValueID gradient,
                            builder.activation_backward(Ops::K_RELU_BACKWARD.id, upstream,
                                                        activated));

    const std::vector<ValueID> observed{gradient};
    FusionOptions options;
    options.observed = SushiRuntime::span<const ValueID>(observed.data(), observed.size());

    const FusionReport report = Graph::fuse(graph, options);

    EXPECT_EQ(report.count(FusedForm::GEMMBiasReLU), 1u);
    EXPECT_FALSE(declined_for(report, FusionDecline::GradientNeedsPreActivation));
}

/** @brief Tests that disabling the pass leaves the graph exactly as it was. */
TEST_F(Small_Fusion, DisablingThePassLeavesTheGraphExactlyAsItWas)
{
    Graph::Graph graph;
    const GraphBuilder builder(graph);
    const LinearTrace layer = trace_linear(builder);
    SA_EXPECT_OK(builder.relu(layer.biased));

    const std::size_t nodes = graph.node_count();
    const std::size_t values = graph.value_count();

    FusionOptions options;
    options.enabled = false;

    const FusionReport report = Graph::fuse(graph, options);

    EXPECT_FALSE(report.enabled());
    EXPECT_TRUE(report.fused().empty());
    EXPECT_EQ(graph.node_count(), nodes);
    EXPECT_EQ(graph.value_count(), values);
    EXPECT_EQ(count_op(graph, Ops::K_MATMUL.id), 1u);
}

/** @brief Tests that disabling one form falls back to the shorter one. */
TEST_F(Small_Fusion, DisablingOneFormFallsBackToTheShorterOne)
{
    Graph::Graph graph;
    const GraphBuilder builder(graph);
    const LinearTrace layer = trace_linear(builder);
    SA_ASSERT_OK_AND_ASSIGN(const ValueID activated, builder.relu(layer.biased));

    const std::vector<ValueID> observed{activated};
    const std::vector<FusedForm> off{FusedForm::GEMMBiasReLU};

    FusionOptions options;
    options.observed = SushiRuntime::span<const ValueID>(observed.data(), observed.size());
    options.disabled = SushiRuntime::span<const FusedForm>(off.data(), off.size());

    const FusionReport report = Graph::fuse(graph, options);

    EXPECT_EQ(report.count(FusedForm::GEMMBiasReLU), 0u);
    EXPECT_EQ(report.count(FusedForm::GEMMBias), 1u);
    EXPECT_TRUE(declined_for(report, FusionDecline::Disabled));
}

/** @brief Tests that value ids and their descriptions survive the rewrite. */
TEST_F(Small_Fusion, ValueIDsAndTheirDescriptionsSurviveTheRewrite)
{
    // Value ids and descriptions survive the rewrite; see tests/core/graph/README.md.
    Graph::Graph graph;
    const GraphBuilder builder(graph);
    const LinearTrace layer = trace_linear(builder);
    SA_EXPECT_OK(builder.relu(layer.biased));

    std::vector<Shape> shapes;
    std::vector<Graph::Lifetime> lifetimes;
    std::vector<bool> needs_grad;
    for (const Graph::Value& value : graph.values())
    {
        shapes.push_back(value.shape);
        lifetimes.push_back(value.lifetime);
        needs_grad.push_back(value.requires_grad);
    }

    (void)Graph::fuse(graph, FusionOptions{});

    ASSERT_EQ(graph.value_count(), shapes.size());
    for (ValueID id = 0; id < static_cast<ValueID>(graph.value_count()); ++id)
    {
        EXPECT_EQ(graph.value(id).shape, shapes[id]) << "value " << id;
        EXPECT_EQ(graph.value(id).lifetime, lifetimes[id]) << "value " << id;
        EXPECT_EQ(graph.value(id).requires_grad, needs_grad[id]) << "value " << id;
    }
}

/** @brief Tests that the rewritten graph is still in topological order. */
TEST_F(Small_Fusion, TheRewrittenGraphIsStillInTopologicalOrder)
{
    // The fused node sits at the root's position; see tests/core/graph/README.md.
    Graph::Graph graph;
    const GraphBuilder builder(graph);

    const LinearTrace first = trace_linear(builder);
    SA_ASSERT_OK_AND_ASSIGN(const ValueID hidden, builder.relu(first.biased));
    const ValueID weight = builder.parameter(Shape{K_OUT_FEATURES, K_OUT_FEATURES}, "w2");
    const ValueID bias = builder.parameter(Shape{K_OUT_FEATURES}, "b2");
    SA_ASSERT_OK_AND_ASSIGN(const ValueID product, builder.matmul(hidden, weight, false, true));
    SA_EXPECT_OK(builder.bias_add(product, bias));

    (void)Graph::fuse(graph, FusionOptions{});

    expect_topological_order(graph);
}

/** @brief Tests that the report names every subtree it collapsed. */
TEST_F(Small_Fusion, TheReportNamesEverySubtreeItCollapsed)
{
    Graph::Graph graph;
    const GraphBuilder builder(graph);
    const LinearTrace layer = trace_linear(builder);
    SA_EXPECT_OK(builder.relu(layer.biased));

    const FusionReport report = Graph::fuse(graph, FusionOptions{});
    const std::string text = report.to_string();

    EXPECT_NE(text.find("gemm+bias+relu"), std::string::npos) << text;
    EXPECT_NE(text.find("dropping value"), std::string::npos) << text;
    EXPECT_EQ(report.nodes_after(), graph.node_count());
}

/** @brief Tests that fuse keeps each state's leaf, a buffer's lifetime and a refusal mark. */
TEST_F(Small_Fusion, StateLeavesAndTheRefusalMarkSurviveTheRewrite)
{
    Graph::Graph graph;
    const GraphBuilder builder(graph);
    const ValueID x = builder.input(Shape{K_ROWS, K_IN_FEATURES}, "x");
    const ValueID weight = builder.parameter(Shape{K_OUT_FEATURES, K_IN_FEATURES}, "w");
    const ValueID shift = builder.buffer(Shape{K_OUT_FEATURES}, "running_shift");
    SA_EXPECT_OK(builder.relu(builder.bias_add(builder.matmul(x, weight, false, true), shift)));

    graph.bind_state_leaf(Graph::StateID{21}, weight);
    graph.bind_state_leaf(Graph::StateID{22}, shift);
    graph.mark_refused();
    const auto bound_before = graph.state_leaves();

    const FusionReport report = Graph::fuse(graph, FusionOptions{});

    // The pass must have rebuilt the graph, or the lookups below prove nothing.
    ASSERT_EQ(report.fused().size(), 1u);
    ASSERT_EQ(count_op(graph, Ops::K_GEMM_BIAS_RELU.id), 1u);

    EXPECT_EQ(graph.state_leaf(Graph::StateID{21}), weight);
    EXPECT_EQ(graph.state_leaf(Graph::StateID{22}), shift);
    EXPECT_EQ(graph.state_leaves(), bound_before);
    EXPECT_EQ(graph.value(shift).lifetime, Graph::Lifetime::Buffer);
    EXPECT_FALSE(graph.value(shift).requires_grad);
    EXPECT_TRUE(graph.value(weight).requires_grad);
    EXPECT_TRUE(graph.has_refusal());
}

/** @brief Tests that an observed value the graph does not have stops the process. */
TEST(Medium_FusionFatal, ObservingAValueThatDoesNotExistIsFatal)
{
    Graph::Graph graph;
    const GraphBuilder builder(graph);
    const ValueID x = builder.input(Shape{K_ROWS, K_IN_FEATURES}, "x");
    SA_EXPECT_OK(builder.relu(x));

    const ValueID missing[] = {static_cast<ValueID>(graph.value_count() + 5)};
    FusionOptions options;
    options.observed = SushiRuntime::span<const ValueID>(missing, 1);

    SA_EXPECT_FATAL((void)Graph::fuse(graph, options), "FusionOptions::observed",
                    "which this graph does not have");
}

/** @brief Tests that a graph out of topological order stops the process. */
TEST(Medium_FusionFatal, AGraphThatIsNotInTopologicalOrderIsFatal)
{
    Graph::Graph graph;
    const ValueID a = graph.add_value(Shape{K_ROWS}, DType::Float32, Graph::Lifetime::Activation,
                                      "a");
    const ValueID b = graph.add_value(Shape{K_ROWS}, DType::Float32, Graph::Lifetime::Activation,
                                      "b");
    graph.add_node(Ops::K_RELU.id, {b}, {a});
    graph.add_node(Ops::K_RELU.id, {a}, {b});

    SA_EXPECT_FATAL((void)Graph::fuse(graph, FusionOptions{}), "Node 0 reads value 1",
                    "which node 1 writes later");
}

namespace
{
    /** @brief Holds the channels of every sum. */
    constexpr std::int64_t K_CHANNELS = 6;

    /** @brief Returns the shape of an image of @p channels channels. */
    Shape image(std::int64_t channels)
    {
        return Shape({2, 3, 5, channels});
    }

    /** @brief Holds a slice and the value that pads it with zeros. */
    struct Padded
    {
        ValueID slice = Graph::K_NO_VALUE; /**< The slice, an input of the graph. */
        ValueID value = Graph::K_NO_VALUE; /**< The slice between its zeros. */
    };

    /** @brief Emits an input of @p taken channels between zeros that start it at @p first. */
    void pad(Graph::Graph& graph, std::int64_t first, std::int64_t taken, Padded& padded)
    {
        const GraphBuilder builder(graph);
        padded.slice = builder.input(image(taken), "slice");
        std::vector<ValueID> parts;
        if (first > 0)
            parts.push_back(builder.zeros(image(first), DType::Float32));
        parts.push_back(padded.slice);
        if (first + taken < K_CHANNELS)
            parts.push_back(builder.zeros(image(K_CHANNELS - first - taken), DType::Float32));

        SA_ASSERT_OK_AND_ASSIGN(padded.value,
                                builder.concat_channels(SushiRuntime::span<const ValueID>(
                                    parts.data(), parts.size())));
    }

    /** @brief Runs the fusion on @p graph with @p observed read from outside. */
    void run_fuse(Graph::Graph& graph, const std::vector<ValueID>& observed)
    {
        SA_EXPECT_OK(graph.finalise());
        Graph::FusionOptions options;
        options.observed = SushiRuntime::span<const ValueID>(observed.data(), observed.size());
        static_cast<void>(Graph::fuse(graph, options));
    }

    /** @brief Returns the operations of @p graph in the order of its nodes, leaves apart. */
    std::vector<OpID> operations(const Graph::Graph& graph)
    {
        std::vector<OpID> found;
        for (const Graph::Node& node : graph.nodes())
        {
            if (node.op != Ops::K_LEAF.id)
                found.push_back(node.op);
        }
        return found;
    }
} // namespace

/** @brief Tests that two slices that fill the channels are concatenated in channel order. */
TEST(Small_SliceSumJoining, TwoSlicesThatFillTheChannelsBecomeOneConcatenation)
{
    Graph::Graph graph;
    Padded high;
    Padded low;
    ASSERT_NO_FATAL_FAILURE(pad(graph, 2, 4, high));
    ASSERT_NO_FATAL_FAILURE(pad(graph, 0, 2, low));
    SA_ASSERT_OK_AND_ASSIGN(const ValueID sum, GraphBuilder(graph).add(high.value, low.value));

    ASSERT_NO_FATAL_FAILURE(run_fuse(graph, {sum}));

    ASSERT_EQ(operations(graph), std::vector<OpID>{Ops::K_CONCAT_CHANNELS.id});
    const Graph::Node& joined = graph.node(static_cast<Graph::NodeID>(graph.node_count() - 1));
    EXPECT_EQ(joined.inputs, (decltype(joined.inputs){low.slice, high.slice}));
    EXPECT_EQ(joined.outputs, decltype(joined.outputs){sum});
}

/** @brief Tests that a sum accumulated over three slices becomes one concatenation. */
TEST(Small_SliceSumJoining, AnAccumulatedSumOfThreeSlicesBecomesOneConcatenation)
{
    Graph::Graph graph;
    Padded first;
    Padded second;
    Padded third;
    ASSERT_NO_FATAL_FAILURE(pad(graph, 0, 1, first));
    ASSERT_NO_FATAL_FAILURE(pad(graph, 1, 2, second));
    ASSERT_NO_FATAL_FAILURE(pad(graph, 3, 3, third));
    const GraphBuilder builder(graph);
    SA_ASSERT_OK_AND_ASSIGN(const ValueID sum,
                            builder.accumulate(builder.accumulate(third.value, second.value),
                                               first.value));

    ASSERT_NO_FATAL_FAILURE(run_fuse(graph, {sum}));

    ASSERT_EQ(operations(graph), std::vector<OpID>{Ops::K_CONCAT_CHANNELS.id});
    const Graph::Node& joined = graph.node(static_cast<Graph::NodeID>(graph.node_count() - 1));
    EXPECT_EQ(joined.inputs, (decltype(joined.inputs){first.slice, second.slice, third.slice}));
}

/** @brief Tests that slices that share a channel are still added. */
TEST(Small_SliceSumJoining, SlicesThatShareAChannelAreAdded)
{
    Graph::Graph graph;
    Padded low;
    Padded high;
    ASSERT_NO_FATAL_FAILURE(pad(graph, 0, 3, low));
    ASSERT_NO_FATAL_FAILURE(pad(graph, 2, 4, high));
    SA_ASSERT_OK_AND_ASSIGN(const ValueID sum, GraphBuilder(graph).add(low.value, high.value));
    const std::vector<OpID> before = operations(graph);

    ASSERT_NO_FATAL_FAILURE(run_fuse(graph, {sum}));

    EXPECT_EQ(operations(graph), before);
}

/** @brief Tests that slices that leave a channel to the zeros of both keep their zeros. */
TEST(Small_SliceSumJoining, SlicesThatLeaveAChannelEmptyAreAdded)
{
    Graph::Graph graph;
    Padded low;
    Padded high;
    ASSERT_NO_FATAL_FAILURE(pad(graph, 0, 2, low));
    ASSERT_NO_FATAL_FAILURE(pad(graph, 3, 3, high));
    SA_ASSERT_OK_AND_ASSIGN(const ValueID sum, GraphBuilder(graph).add(low.value, high.value));
    const std::vector<OpID> before = operations(graph);

    ASSERT_NO_FATAL_FAILURE(run_fuse(graph, {sum}));

    EXPECT_EQ(operations(graph), before);
}

/** @brief Tests that a sum with a term that is no padded slice is left as it is. */
TEST(Small_SliceSumJoining, ASumWithAWholeImageStays)
{
    Graph::Graph graph;
    Padded low;
    Padded high;
    ASSERT_NO_FATAL_FAILURE(pad(graph, 0, 2, low));
    ASSERT_NO_FATAL_FAILURE(pad(graph, 2, 4, high));
    const GraphBuilder builder(graph);
    const ValueID whole = builder.input(image(K_CHANNELS), "whole");
    SA_ASSERT_OK_AND_ASSIGN(const ValueID sum,
                            builder.accumulate(builder.add(low.value, high.value), whole));
    const std::vector<OpID> before = operations(graph);

    ASSERT_NO_FATAL_FAILURE(run_fuse(graph, {sum}));

    EXPECT_EQ(operations(graph), before);
}

/** @brief Tests that a padded slice read from outside the graph is still written. */
TEST(Small_SliceSumJoining, AnObservedPaddedSliceStays)
{
    Graph::Graph graph;
    Padded low;
    Padded high;
    ASSERT_NO_FATAL_FAILURE(pad(graph, 0, 2, low));
    ASSERT_NO_FATAL_FAILURE(pad(graph, 2, 4, high));
    SA_ASSERT_OK_AND_ASSIGN(const ValueID sum, GraphBuilder(graph).add(low.value, high.value));
    const std::vector<OpID> before = operations(graph);

    ASSERT_NO_FATAL_FAILURE(run_fuse(graph, {sum, low.value}));

    EXPECT_EQ(operations(graph), before);
}
