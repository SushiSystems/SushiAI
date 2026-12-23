/**************************************************************************/
/* test_init.cpp                                                          */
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
 * @file test_init.cpp
 * @brief Tests the initial fill that NN::initialize() records over a ModelState.
 * @author Mustafa Garip
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <numeric>
#include <string_view>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiAI/allocation/allocation.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/nn/batch_norm2d.hpp>
#include <SushiAI/nn/conv2d.hpp>
#include <SushiAI/nn/embedding.hpp>
#include <SushiAI/nn/init.hpp>
#include <SushiAI/nn/layers.hpp>
#include <SushiAI/nn/model_graph.hpp>
#include <SushiAI/nn/model_state.hpp>
#include <SushiAI/nn/module.hpp>
#include <SushiAI/nn/trace.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>

using namespace SushiAI;
namespace SaTest = SushiAI::Test;

namespace
{
    class Medium_InitState : public SaTest::EngineTest {};

    /** @brief The architecture every case that needs a parameter model traces. */
    using MLP = NN::Sequential<NN::Linear, NN::GELU, NN::Linear>;

    MLP make_mlp()
    {
        return MLP(NN::Linear{6, 8}, NN::GELU{}, NN::Linear{8, 4});
    }

    /** @brief Traces @p model into @p graph from a [4, 6] input. */
    void trace_mlp(MLP& model, Graph::Graph& graph)
    {
        const Graph::GraphBuilder builder(graph);
        const Graph::ValueID x = builder.input(Shape{4, 6}, "inputs");
        static_cast<void>(model.forward(builder, x));
    }

    /** @brief Adds a BatchNorm2d named "bn" over @p channels and marks it as the output. */
    void build_batch_norm(NN::ModelGraph& model, int64_t channels)
    {
        SA_ASSERT_OK_AND_ASSIGN(const auto norm,
                                model.add("bn", NN::BatchNorm2d(channels, NN::NormOptions{}),
                                          model.input()));
        SA_EXPECT_OK(model.output("normalised", norm));
    }

    /** @brief Adds a 3-to-4 channel convolution named "conv" followed by a BatchNorm2d "bn". */
    void build_conv_norm(NN::ModelGraph& model)
    {
        SA_ASSERT_OK_AND_ASSIGN(const auto conv,
                                model.add("conv", NN::Conv2d::same_padded(3, 4, 3, 1),
                                          model.input()));
        SA_ASSERT_OK_AND_ASSIGN(const auto norm,
                                model.add("bn", NN::BatchNorm2d(4, NN::NormOptions{}), conv));
        SA_EXPECT_OK(model.output("normalised", norm));
    }

    /** @brief Traces @p model in training mode from a batch of @p input_shape. */
    void trace_training(NN::ModelGraph& model, const Shape& input_shape)
    {
        Graph::Graph graph;
        const Graph::GraphBuilder builder(graph);
        const Graph::ValueID x = builder.input(input_shape, "x");
        NN::BufferUpdateList list;
        SA_EXPECT_OK(model.trace(NN::Trace::training(builder, list), x));
    }

    /** @brief Expects every element of the tensor named @p name to equal @p expected. */
    void expect_every_element_equal(NN::ModelState& state, std::string_view name, double expected)
    {
        SA_ASSERT_OK_AND_ASSIGN(SushiBLAS::Tensor* tensor, state.tensor(name));
        const std::vector<double> values = SaTest::read_tensor(*tensor);
        EXPECT_TRUE(std::all_of(values.begin(), values.end(),
                                [expected](double value) { return value == expected; }))
            << "tensor " << name;
    }

    /** @brief Returns the mean of @p values. */
    double sample_mean(const std::vector<double>& values)
    {
        return std::accumulate(values.begin(), values.end(), 0.0) /
               static_cast<double>(values.size());
    }

    /** @brief Returns the deviation of @p values around @p mean, over all of them. */
    double sample_deviation(const std::vector<double>& values, double mean)
    {
        const double squares = std::accumulate(values.begin(), values.end(), 0.0,
                                               [mean](double sum, double value)
                                               {
                                                   return sum + (value - mean) * (value - mean);
                                               });

        return std::sqrt(squares / static_cast<double>(values.size()));
    }

    /**
     * @brief Holds the number of standard errors a statistic may stray: the two-sided normal tail
     * beyond 6.1 is 1.0e-9, so a correct fill of a fixed seed fails a check with that chance.
     */
    constexpr double K_STANDARD_ERRORS = 6.1;

    /**
     * @brief Bounds the distance of the mean of @p count normal draws of deviation @p sigma from
     * zero: the mean has the standard error sigma / sqrt(count).
     */
    double mean_bound(std::size_t count, double sigma)
    {
        return K_STANDARD_ERRORS * sigma / std::sqrt(static_cast<double>(count));
    }

    /**
     * @brief Bounds the distance of the deviation of @p count normal draws from @p sigma: the
     * sample deviation has the standard error sigma / sqrt(2 * count) for a large count.
     */
    double deviation_bound(std::size_t count, double sigma)
    {
        return K_STANDARD_ERRORS * sigma / std::sqrt(2.0 * static_cast<double>(count));
    }

    /** @brief Builds a three-channel BatchNorm2d model and traces it, ready for a state. */
    void prepare_batch_norm(NN::ModelGraph& model)
    {
        build_batch_norm(model, 3);
        trace_training(model, Shape{2, 4, 4, 3});
    }
} // namespace

/** @brief Tests that a scale starts at one. */
TEST_F(Medium_InitState, AScaleStartsAtOne)
{
    NN::ModelGraph model(Shape{4, 4, 3});
    prepare_batch_norm(model);
    SA_ASSERT_OK_AND_ASSIGN(NN::ModelState state, NN::ModelState::create(*engine, model));

    SA_EXPECT_OK(NN::initialize(backend(), state));

    expect_every_element_equal(state, "bn.weight", 1.0);
}

/** @brief Tests that a shift starts at zero. */
TEST_F(Medium_InitState, AShiftStartsAtZero)
{
    NN::ModelGraph model(Shape{4, 4, 3});
    prepare_batch_norm(model);
    SA_ASSERT_OK_AND_ASSIGN(NN::ModelState state, NN::ModelState::create(*engine, model));

    SA_EXPECT_OK(NN::initialize(backend(), state));

    expect_every_element_equal(state, "bn.bias", 0.0);
}

/** @brief Tests that a buffer holds its initial value: the running mean zero, the variance one. */
TEST_F(Medium_InitState, ABufferHoldsItsInitialValue)
{
    NN::ModelGraph model(Shape{4, 4, 3});
    prepare_batch_norm(model);
    SA_ASSERT_OK_AND_ASSIGN(NN::ModelState state, NN::ModelState::create(*engine, model));

    SA_EXPECT_OK(NN::initialize(backend(), state));

    expect_every_element_equal(state, "bn.running_mean", 0.0);
    expect_every_element_equal(state, "bn.running_var", 1.0);
}

/**
 * @brief Tests that zeroing the final layer zeroes every element of the convolution weight and
 *        leaves the normalisation scale at one.
 */
TEST_F(Medium_InitState, ZeroFinalLayerZeroesTheConvWeightAndKeepsTheNormScaleAtOne)
{
    NN::ModelGraph model(Shape{4, 4, 3});
    build_conv_norm(model);
    trace_training(model, Shape{2, 4, 4, 3});
    SA_ASSERT_OK_AND_ASSIGN(NN::ModelState state, NN::ModelState::create(*engine, model));

    SA_EXPECT_OK(NN::initialize(backend(), state));

    expect_every_element_equal(state, "conv.weight", 0.0);
    expect_every_element_equal(state, "bn.weight", 1.0);
}

/**
 * @brief Tests that without the zeroed final layer, the last weight holds a nonzero element.
 */
TEST_F(Medium_InitState, WithoutZeroFinalLayerTheLastWeightIsNotZero)
{
    MLP model = make_mlp();
    Graph::Graph graph;
    trace_mlp(model, graph);
    SA_ASSERT_OK_AND_ASSIGN(NN::ModelState state, NN::ModelState::create(*engine, model));
    NN::InitPolicy policy;
    policy.zero_final_layer = false;

    SA_EXPECT_OK(NN::initialize(backend(), state, policy));

    SA_ASSERT_OK_AND_ASSIGN(SushiBLAS::Tensor* last, state.tensor("2.weight"));
    const std::vector<double> values = SaTest::read_tensor(*last);
    EXPECT_TRUE(std::any_of(values.begin(), values.end(),
                            [](double value) { return value != 0.0; }));
}

namespace
{
/** @brief Holds the name of one state entry of the two-layer model. */
struct EntryRow
{
    std::string name;  /**< The row's name. */
    std::string entry; /**< The state entry compared. */
};
} // namespace

/** @brief Provides the Engine and the entry rows of the seed case. */
class Medium_InitStateSeed : public SaTest::EngineTest,
                             public ::testing::WithParamInterface<EntryRow>
{
};

/**
 * @brief Tests that two states of equal models, filled with one seed, hold equal bits in an entry.
 */
TEST_P(Medium_InitStateSeed, TheSameSeedGivesTheSameBits)
{
    MLP first_model = make_mlp();
    Graph::Graph first_graph;
    trace_mlp(first_model, first_graph);
    SA_ASSERT_OK_AND_ASSIGN(NN::ModelState first, NN::ModelState::create(*engine, first_model));
    MLP second_model = make_mlp();
    Graph::Graph second_graph;
    trace_mlp(second_model, second_graph);
    SA_ASSERT_OK_AND_ASSIGN(NN::ModelState second,
                            NN::ModelState::create(*engine, second_model));
    SA_EXPECT_OK(NN::initialize(backend(), first));
    SA_EXPECT_OK(NN::initialize(backend(), second));

    SA_ASSERT_OK_AND_ASSIGN(SushiBLAS::Tensor* a, first.tensor(GetParam().entry));
    SA_ASSERT_OK_AND_ASSIGN(SushiBLAS::Tensor* b, second.tensor(GetParam().entry));

    EXPECT_EQ(SaTest::read_tensor_bytes(*a), SaTest::read_tensor_bytes(*b));
}

INSTANTIATE_TEST_SUITE_P(
    Rows, Medium_InitStateSeed,
    ::testing::Values(EntryRow{"TheFirstWeight", "0.weight"}, EntryRow{"TheFirstBias", "0.bias"},
                      EntryRow{"TheLastWeight", "2.weight"}, EntryRow{"TheLastBias", "2.bias"}),
    [](const ::testing::TestParamInfo<EntryRow>& info) { return info.param.name; });

/**
 * @brief Tests that a normal fill of deviation 0.02 gives a table of that spread, zeroing or not.
 */
TEST_F(Medium_InitState, ANormalFillHasTheDeviationItStates)
{
    constexpr int64_t K_ROWS = 64;
    constexpr int64_t K_WIDTH = 32;
    NN::Embedding model{};
    model.num_embeddings = K_ROWS;
    model.embedding_dim = K_WIDTH;
    Graph::Graph graph;
    const Graph::GraphBuilder builder(graph);
    const Graph::ValueID ids = builder.input(Shape{2, 4}, "ids", DType::Int32);
    static_cast<void>(model.forward(NN::Trace::evaluation(builder), ids));
    SA_ASSERT_OK_AND_ASSIGN(NN::ModelState state, NN::ModelState::create(*engine, model));

    // The seed is the fixed default of InitPolicy, so the draw is the same on every run.
    SA_EXPECT_OK(NN::initialize(backend(), state));

    SA_ASSERT_OK_AND_ASSIGN(SushiBLAS::Tensor* table, state.tensor("weight"));
    const std::vector<double> values = SaTest::read_tensor(*table);
    ASSERT_EQ(values.size(), static_cast<std::size_t>(K_ROWS * K_WIDTH));
    const double mean = sample_mean(values);
    EXPECT_NEAR(mean, 0.0, mean_bound(values.size(), NN::K_EMBEDDING_DEVIATION));
    EXPECT_NEAR(sample_deviation(values, mean), NN::K_EMBEDDING_DEVIATION,
                deviation_bound(values.size(), NN::K_EMBEDDING_DEVIATION));
}

/** @brief Tests that a normal fill of a deviation that is not positive is refused. */
TEST_F(Medium_InitState, ANormalFillOfNoDeviationIsRefused)
{
    NN::Embedding model{};
    model.num_embeddings = 4;
    model.embedding_dim = 2;
    model.weight_init = NN::ParameterInit::normal(0.0);

    Graph::Graph graph;
    const Graph::GraphBuilder builder(graph);
    const Graph::ValueID ids = builder.input(Shape{2}, "ids", DType::Int32);
    static_cast<void>(model.forward(NN::Trace::evaluation(builder), ids));

    SA_ASSERT_OK_AND_ASSIGN(NN::ModelState state, NN::ModelState::create(*engine, model));
    SA_EXPECT_FAILURE(NN::initialize(backend(), state), StatusCode::InvalidDescription,
                      "positive, finite deviation");
}

namespace
{
    constexpr int64_t K_SIDE = 64;

    constexpr int64_t K_NARROW = 16;

    constexpr double K_STATED_DEVIATION = 0.02;

    /** @brief The deviation of N(0, 1) cut at two: sqrt(1 - 4 phi(2) / (Phi(2) - Phi(-2))). */
    constexpr double K_CUT_DEVIATION = 0.879625661;

    /** @brief The residual blocks of the depth case, so sqrt(2 L) is 4. */
    constexpr std::int64_t K_DEPTH = 8;

    constexpr double K_PRIOR = 0.01;

    /** @brief -log((1 - 0.01) / 0.01), which is -log(99). */
    constexpr double K_PRIOR_BIAS = -4.59511985013459;

    constexpr double K_SINGLE_TOLERANCE = 1e-5;

    /** @brief Adds a bias-free Linear named "linear" from @p in to @p out features. */
    void build_linear(NN::ModelGraph& model, int64_t in, int64_t out)
    {
        NN::Linear layer{in, out};
        layer.use_bias = false;
        SA_ASSERT_OK_AND_ASSIGN(const auto value,
                                model.add("linear", std::move(layer), model.input()));
        SA_EXPECT_OK(model.output("mapped", value));
    }

    /** @brief Adds a BatchNorm2d "bn" whose scale ends a residual branch. */
    void build_branch_end_norm(NN::ModelGraph& model)
    {
        NN::BatchNorm2d norm(3, NN::NormOptions{});
        norm.weight_init = NN::ParameterInit::residual_branch_scale();
        SA_ASSERT_OK_AND_ASSIGN(const auto value,
                                model.add("bn", std::move(norm), model.input()));
        SA_EXPECT_OK(model.output("normalised", value));
    }

    /** @brief Returns the largest magnitude among @p values. */
    double largest_magnitude(const std::vector<double>& values)
    {
        double largest = 0.0;
        for (const double value : values)
            largest = std::max(largest, std::abs(value));

        return largest;
    }

    /**
     * @brief Returns how far the rows of the @p rows by @p width matrix @p values stray from
     *        being orthogonal to each other with the squared length @p square.
     */
    double row_orthogonality_error(const std::vector<double>& values, int64_t rows,
                                   int64_t width, double square)
    {
        double error = 0.0;
        for (int64_t i = 0; i < rows; ++i)
            for (int64_t j = 0; j < rows; ++j)
            {
                const double dot = std::inner_product(values.begin() + i * width,
                                                      values.begin() + (i + 1) * width,
                                                      values.begin() + j * width, 0.0);
                error = std::max(error, std::abs(dot - (i == j ? square : 0.0)));
            }

        return error;
    }
} // namespace

/** @brief Tests that a truncated normal fill stays within two deviations and has their spread. */
TEST_F(Medium_InitState, ATruncatedNormalFillStaysWithinTwoDeviations)
{
    NN::ModelGraph model(Shape{K_SIDE});
    build_linear(model, K_SIDE, K_SIDE);
    trace_training(model, Shape{2, K_SIDE});
    SA_ASSERT_OK_AND_ASSIGN(NN::ModelState state, NN::ModelState::create(*engine, model));
    NN::InitPolicy policy;
    policy.family = NN::InitFamily::TruncatedNormal;
    policy.deviation = K_STATED_DEVIATION;
    policy.zero_final_layer = false;

    SA_EXPECT_OK(NN::initialize(backend(), state, policy));

    SA_ASSERT_OK_AND_ASSIGN(SushiBLAS::Tensor* weight, state.tensor("linear.weight"));
    const std::vector<double> values = SaTest::read_tensor(*weight);
    const double cut = K_CUT_DEVIATION * K_STATED_DEVIATION;
    EXPECT_LE(largest_magnitude(values), 2.0 * K_STATED_DEVIATION + K_SINGLE_TOLERANCE);
    EXPECT_NEAR(sample_deviation(values, sample_mean(values)), cut,
                deviation_bound(values.size(), cut));
}

/** @brief Tests that an orthogonal fill of a wide weight gives orthonormal rows. */
TEST_F(Medium_InitState, AnOrthogonalFillOfAWideWeightHasOrthonormalRows)
{
    NN::ModelGraph model(Shape{K_SIDE});
    build_linear(model, K_SIDE, K_NARROW);
    trace_training(model, Shape{2, K_SIDE});
    SA_ASSERT_OK_AND_ASSIGN(NN::ModelState state, NN::ModelState::create(*engine, model));
    NN::InitPolicy policy;
    policy.family = NN::InitFamily::Orthogonal;
    policy.nonlinearity = NN::Nonlinearity::Linear;
    policy.zero_final_layer = false;

    SA_EXPECT_OK(NN::initialize(backend(), state, policy));

    SA_ASSERT_OK_AND_ASSIGN(SushiBLAS::Tensor* weight, state.tensor("linear.weight"));
    const std::vector<double> values = SaTest::read_tensor(*weight);
    ASSERT_EQ(values.size(), static_cast<std::size_t>(K_NARROW * K_SIDE));
    EXPECT_LE(row_orthogonality_error(values, K_NARROW, K_SIDE, 1.0), K_SINGLE_TOLERANCE);
}

/** @brief Tests that a residual projection starts at its spread over sqrt(2 L). */
TEST_F(Medium_InitState, AResidualProjectionShrinksByTheRootOfTwiceTheDepth)
{
    NN::ModelGraph model(Shape{4, 4, 16});
    NN::Conv2d layer = NN::Conv2d::same_padded(16, 16, 3, 1);
    layer.weight_init = NN::ParameterInit::residual_projection();
    SA_ASSERT_OK_AND_ASSIGN(const auto value,
                            model.add("conv", std::move(layer), model.input()));
    SA_EXPECT_OK(model.output("mapped", value));
    trace_training(model, Shape{2, 4, 4, 16});
    SA_ASSERT_OK_AND_ASSIGN(NN::ModelState state, NN::ModelState::create(*engine, model));
    NN::InitPolicy policy;
    policy.residual_depth = K_DEPTH;
    policy.zero_final_layer = false;

    SA_EXPECT_OK(NN::initialize(backend(), state, policy));

    SA_ASSERT_OK_AND_ASSIGN(SushiBLAS::Tensor* weight, state.tensor("conv.weight"));
    const std::vector<double> values = SaTest::read_tensor(*weight);
    // Kaiming over a 3x3 window of 16 channels, sqrt(2 / 144), then over sqrt(2 * 8) = 4.
    const double deviation = std::sqrt(2.0 / 144.0) / 4.0;
    EXPECT_NEAR(sample_deviation(values, sample_mean(values)), deviation,
                deviation_bound(values.size(), deviation));
}

/** @brief Tests that a scale that ends a residual branch starts at zero when the policy asks. */
TEST_F(Medium_InitState, ZeroResidualNormZeroesTheScaleThatEndsABranch)
{
    NN::ModelGraph model(Shape{4, 4, 3});
    build_branch_end_norm(model);
    trace_training(model, Shape{2, 4, 4, 3});
    SA_ASSERT_OK_AND_ASSIGN(NN::ModelState state, NN::ModelState::create(*engine, model));
    NN::InitPolicy policy;
    policy.zero_residual_norm = true;

    SA_EXPECT_OK(NN::initialize(backend(), state, policy));

    expect_every_element_equal(state, "bn.weight", 0.0);
}

/** @brief Tests that a scale that ends a residual branch starts at one by default. */
TEST_F(Medium_InitState, AScaleThatEndsABranchStartsAtOneByDefault)
{
    NN::ModelGraph model(Shape{4, 4, 3});
    build_branch_end_norm(model);
    trace_training(model, Shape{2, 4, 4, 3});
    SA_ASSERT_OK_AND_ASSIGN(NN::ModelState state, NN::ModelState::create(*engine, model));

    SA_EXPECT_OK(NN::initialize(backend(), state));

    expect_every_element_equal(state, "bn.weight", 1.0);
}

/** @brief Tests that a residual key over a model with no marked branch is refused. */
TEST_F(Medium_InitState, AResidualKeyOverAModelWithoutAMarkIsRefused)
{
    MLP model = make_mlp();
    Graph::Graph graph;
    trace_mlp(model, graph);
    SA_ASSERT_OK_AND_ASSIGN(NN::ModelState state, NN::ModelState::create(*engine, model));
    NN::InitPolicy depth;
    depth.residual_depth = K_DEPTH;
    NN::InitPolicy zeroed;
    zeroed.zero_residual_norm = true;

    SA_EXPECT_FAILURE(NN::initialize(backend(), state, depth), StatusCode::InvalidDescription,
                      "residual_depth");
    SA_EXPECT_FAILURE(NN::initialize(backend(), state, zeroed), StatusCode::InvalidDescription,
                      "zero_residual_norm");
}

/** @brief Tests that a head prior starts the last bias at the logit of that probability. */
TEST_F(Medium_InitState, AHeadPriorStartsTheLastBiasAtItsLogit)
{
    MLP model = make_mlp();
    Graph::Graph graph;
    trace_mlp(model, graph);
    SA_ASSERT_OK_AND_ASSIGN(NN::ModelState state, NN::ModelState::create(*engine, model));
    NN::InitPolicy policy;
    policy.head_prior_probability = K_PRIOR;

    SA_EXPECT_OK(NN::initialize(backend(), state, policy));

    SA_ASSERT_OK_AND_ASSIGN(SushiBLAS::Tensor* bias, state.tensor("2.bias"));
    const std::vector<double> values = SaTest::read_tensor(*bias);
    EXPECT_NEAR(*std::min_element(values.begin(), values.end()), K_PRIOR_BIAS,
                K_SINGLE_TOLERANCE);
    EXPECT_NEAR(*std::max_element(values.begin(), values.end()), K_PRIOR_BIAS,
                K_SINGLE_TOLERANCE);
}

/** @brief Tests that a head prior over a last weight with no bias beside it is refused. */
TEST_F(Medium_InitState, AHeadPriorWithoutABiasIsRefused)
{
    NN::ModelGraph model(Shape{K_NARROW});
    build_linear(model, K_NARROW, K_NARROW);
    trace_training(model, Shape{2, K_NARROW});
    SA_ASSERT_OK_AND_ASSIGN(NN::ModelState state, NN::ModelState::create(*engine, model));
    NN::InitPolicy policy;
    policy.head_prior_probability = K_PRIOR;

    SA_EXPECT_FAILURE(NN::initialize(backend(), state, policy), StatusCode::InvalidDescription,
                      "no bias beside it");
}
