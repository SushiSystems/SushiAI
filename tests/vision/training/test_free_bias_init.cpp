/**************************************************************************/
/* test_free_bias_init.cpp                                                */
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
 * @file test_free_bias_init.cpp
 * @brief Tests the stride-derived start of a traced detect head's last biases.
 * @author Mustafa Garip
 */

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiAI/allocation/host_copy.hpp>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/execution/host_execution_backend.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/nn/init.hpp>
#include <SushiAI/nn/model_state.hpp>
#include <SushiAI/nn/node.hpp>
#include <SushiAI/nn/trace.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>
#include <SushiAI/train/objective_context.hpp>
#include <SushiAI/vision/blocks/detect_head.hpp>
#include <SushiAI/vision/training/free_bias_init.hpp>
#include <SushiAI/vision/training/free_model_facts.hpp>
#include <tolerance.hpp>
#include <support/test_names.hpp>

using namespace SushiAI;
using Vision::Blocks::DetectHead;
using Vision::Training::derive_free_model_facts;
using Vision::Training::free_class_bias;
using Vision::Training::FreeModelFacts;
using Vision::Training::initialize_free_biases;

namespace
{
    /**
     * @brief Holds the absolute tolerance of the closed-form class bias: 16384 times the double
     *        unit roundoff, the smallest power of two not tighter than the earlier 1e-12.
     */
    constexpr double K_CLOSED_FORM_TOLERANCE = 16384.0 * TestSupport::unit_roundoff<double>();

    /** @brief Runs each test on a fresh engine. */
    class Medium_TrainingFreeBiasInit : public SushiAI::Test::EngineTest
    {

    };

    /** @brief Provides the host engine the hand-made states of the refusal cases live on. */
    class Small_TrainingFreeBiasInit : public ::testing::Test
    {
        protected:
            /** @brief The backend whose engine holds the host storage of every state. */
            SushiAI::HostExecutionBackend backend;
    };

    /** @brief Holds the class count of the fixture. */
    constexpr std::int64_t K_CLASSES = 3;

    /** @brief Holds the batch extent of the trace. */
    constexpr std::int64_t K_BATCH = 2;

    /** @brief Holds the number of levels. */
    constexpr std::size_t K_LEVELS = 3;

    /** @brief Holds the H and the W of each level over a 64 by 64 input. */
    constexpr std::array<std::int64_t, K_LEVELS> K_SIDES = {8, 4, 2};

    /** @brief Holds the channels of each level's feature map. */
    constexpr std::array<std::int64_t, K_LEVELS> K_WIDTHS = {16, 32, 64};

    /** @brief Names the row the head's state hangs under. */
    constexpr std::string_view K_PREFIX = "23";

    /**
     * @brief Holds the absolute the tolerance of a float32 bias against its double closed form: 32
     *        times the float unit roundoff, the smallest power of two not tighter than the earlier
     *        1e-6.
     */
    constexpr double K_TOLERANCE = 32.0 * TestSupport::unit_roundoff<float>();

    /** @brief Holds a traced head, its state and its facts. */
    struct TracedHead
    {
        std::unique_ptr<DetectHead> head;           /**< The head of both copies. */
        std::unique_ptr<NN::ModelState> state;      /**< Its state under K_PREFIX. */
        FreeModelFacts facts;                       /**< Facts of its ports. */
    };

    /** @brief Builds, traces and initialises a head over a 64 by 64 input. */
    Status trace_head(SushiAI::ExecutionBackend& backend, TracedHead& traced)
    {
        std::vector<Shape> levels;
        for (std::size_t level = 0; level < K_LEVELS; ++level)
            levels.push_back(Shape{K_SIDES[level], K_SIDES[level], K_WIDTHS[level]});
        SA_TRY_ASSIGN(traced.head, DetectHead::create(NN::ShapeSpan(levels.data(), levels.size()),
                                                      K_CLASSES, NN::NormOptions{}));

        Graph::Graph graph;
        Graph::GraphBuilder builder(graph);
        std::vector<Graph::ValueID> features;
        for (std::size_t level = 0; level < K_LEVELS; ++level)
        {
            features.push_back(builder.input(
                Shape{K_BATCH, K_SIDES[level], K_SIDES[level], K_WIDTHS[level]}, "feature"));
        }
        std::vector<Graph::ValueID> outputs;
        SA_TRY(traced.head->forward(NN::Trace::evaluation(builder),
                                    NN::ValueSpan(features.data(), features.size()), outputs));

        SA_TRY_ASSIGN(NN::ModelState state, NN::ModelState::create(backend.engine(), *traced.head,
                                                                   K_PREFIX));
        traced.state = std::make_unique<NN::ModelState>(std::move(state));
        SA_TRY(NN::initialize(backend, *traced.state));

        std::vector<Train::OutputShape> published;
        for (const NN::Port& port : traced.head->ports())
        {
            published.push_back(Train::OutputShape{
                port.name, Shape{K_BATCH, port.shape.dim(0), port.shape.dim(1),
                                 port.shape.dim(2)}});
        }
        SA_TRY_ASSIGN(traced.facts, derive_free_model_facts(Shape{64, 64, 3}, published));
        return Status();
    }

    /** @brief Expects every element of entry @p name to be @p value. */
    void expect_bias(NN::ModelState& state, const std::string& name, double value)
    {
        SA_ASSERT_OK_AND_ASSIGN(SushiBLAS::Tensor* const tensor, state.tensor(name));
        SA_ASSERT_OK_AND_ASSIGN(const std::vector<float> data, ::SushiAI::read_elements<float>(*tensor));
        for (const float element : data)
            EXPECT_NEAR(static_cast<double>(element), value, K_TOLERANCE) << name;
    }

    /** @brief Names a level and whether the one-to-one copy's branch is the one read. */
    struct CopyRow
    {
        std::size_t level;      /**< The level whose last box bias is read. */
        const char* copy;       /**< The prefix of the copy's branches: "" or "one2one_". */
        const char* name;       /**< Names the row in the test name. */
    };

    /** @brief Provides the level and the copy of each last box bias. */
    class Medium_TrainingFreeBiasInitCopies : public Medium_TrainingFreeBiasInit,
                                              public ::testing::WithParamInterface<CopyRow>
    {

    };

    /** @brief Returns the facts of one level at stride 8, three classes and one box bin. */
    FreeModelFacts single_level_facts()
    {
        FreeModelFacts facts;
        facts.reg_max = 1;
        facts.classes = K_CLASSES;
        facts.has_one_to_one = false;
        facts.levels.resize(1);
        facts.levels[0].stride = 8;
        return facts;
    }

    /** @brief Describes the entry @p name of @p shape and @p dtype for from_entries. */
    NN::StateEntry bias_entry(const std::string& name, std::uint64_t state, Shape shape,
                              DType dtype)
    {
        NN::StateEntry entry;
        entry.name = name;
        entry.state = Graph::StateID{state};
        entry.shape = shape;
        entry.dtype = dtype;
        return entry;
    }
} // namespace

/** @brief Tests that the class bias of stride 8 over 80 classes is log(5 / 80 / 6400). */
TEST(Small_TrainingFreeClassBias, MatchesTheClosedForm)
{
    EXPECT_NEAR(free_class_bias(80, 8), std::log(5.0 / 80.0 / 6400.0), K_CLOSED_FORM_TOLERANCE);
}

/** @brief Tests that the last box bias of a level of a copy is 1. */
TEST_P(Medium_TrainingFreeBiasInitCopies, TheLastBoxBiasIsOne)
{
    TracedHead traced;
    ASSERT_TRUE(SushiAI::Test::status_is_ok(trace_head(backend(), traced)));
    flush();
    SA_EXPECT_OK(initialize_free_biases(traced.facts, K_PREFIX, *traced.state));

    const CopyRow& row = GetParam();
    expect_bias(*traced.state, "23." + std::string(row.copy) + "cv2." +
                                   std::to_string(row.level) + ".2.bias", 1.0);
}

INSTANTIATE_TEST_SUITE_P(
    Rows, Medium_TrainingFreeBiasInitCopies,
    ::testing::Values(CopyRow{0, "", "Level0"}, CopyRow{1, "", "Level1"}, CopyRow{2, "", "Level2"},
                      CopyRow{0, "one2one_", "Level0OneToOne"},
                      CopyRow{1, "one2one_", "Level1OneToOne"},
                      CopyRow{2, "one2one_", "Level2OneToOne"}),
    [](const ::testing::TestParamInfo<CopyRow>& info) { return ::SushiAI::Test::parameter_name(info.param.name); });

/** @brief Tests that a pattern narrows the write to the class biases of both copies. */
TEST_F(Medium_TrainingFreeBiasInit, APatternNarrowsTheWriteToTheBiasesItMatches)
{
    TracedHead traced;
    ASSERT_TRUE(SushiAI::Test::status_is_ok(trace_head(backend(), traced)));
    flush();
    const std::vector<std::string> only = {"*cv3.*"};

    SA_EXPECT_OK(initialize_free_biases(traced.facts, K_PREFIX, *traced.state, only));

    expect_bias(*traced.state, "23.cv2.0.2.bias", 0.0);
    expect_bias(*traced.state, "23.cv3.0.2.bias", free_class_bias(K_CLASSES, 8));
    expect_bias(*traced.state, "23.one2one_cv3.0.2.bias", free_class_bias(K_CLASSES, 8));
}

/** @brief Tests that a prefix the state lacks is refused by entry and changes nothing. */
TEST_F(Small_TrainingFreeBiasInit, RefusesAPrefixTheStateLacks)
{
    SA_ASSERT_OK_AND_ASSIGN(
        NN::ModelState state,
        NN::ModelState::from_entries(
            backend.engine(), {bias_entry("23.cv2.0.2.bias", 1, Shape{4}, DType::Float32),
                               bias_entry("23.cv3.0.2.bias", 2, Shape{3}, DType::Float32)}));
    SushiAI::Test::write_tensor(*state.tensor("23.cv2.0.2.bias").value(),
                                std::vector<double>(4, 5.0));

    SA_EXPECT_FAILURE(initialize_free_biases(single_level_facts(), "22", state),
                      StatusCode::InvalidDescription, "'22.cv2.0.2.bias'");

    expect_bias(state, "23.cv2.0.2.bias", 5.0);
}

/** @brief Tests that an entry of another extent is refused, named, and no bias changes. */
TEST_F(Small_TrainingFreeBiasInit, AnEntryOfAnotherExtentIsRefusedAndNoBiasChanges)
{
    SA_ASSERT_OK_AND_ASSIGN(
        NN::ModelState state,
        NN::ModelState::from_entries(
            backend.engine(), {bias_entry("p.cv2.0.2.bias", 1, Shape{4}, DType::Float32),
                      bias_entry("p.cv3.0.2.bias", 2, Shape{4}, DType::Float32)}));
    SushiAI::Test::write_tensor(*state.tensor("p.cv2.0.2.bias").value(),
                                std::vector<double>(4, 5.0));

    SA_EXPECT_FAILURE(initialize_free_biases(single_level_facts(), "p", state),
                      StatusCode::InvalidDescription, "'p.cv3.0.2.bias'", "[4]", "give [3]");

    expect_bias(state, "p.cv2.0.2.bias", 5.0);
}

/** @brief Tests that an entry of another element type is refused, named, and no bias changes. */
TEST_F(Small_TrainingFreeBiasInit, AnEntryOfAnotherElementTypeIsRefusedAndNoBiasChanges)
{
    SA_ASSERT_OK_AND_ASSIGN(
        NN::ModelState state,
        NN::ModelState::from_entries(
            backend.engine(), {bias_entry("p.cv2.0.2.bias", 1, Shape{4}, DType::Float32),
                      bias_entry("p.cv3.0.2.bias", 2, Shape{3}, DType::Float64)}));
    SushiAI::Test::write_tensor(*state.tensor("p.cv2.0.2.bias").value(),
                                std::vector<double>(4, 5.0));

    SA_EXPECT_FAILURE(initialize_free_biases(single_level_facts(), "p", state),
                      StatusCode::InvalidDescription, "'p.cv3.0.2.bias'", "is not float32");

    expect_bias(state, "p.cv2.0.2.bias", 5.0);
}
