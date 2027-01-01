/**************************************************************************/
/* test_model_state.cpp                                                   */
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
 * @file test_model_state.cpp
 * @brief Tests ModelState's listing, lookup, refusals and attachment to pools.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <string>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiAI/allocation/host_copy.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/execution/host_execution_backend.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/graph/state_id.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/nn/batch_norm2d.hpp>
#include <SushiAI/nn/buffer.hpp>
#include <SushiAI/nn/conv2d.hpp>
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
    class Medium_ModelState : public SaTest::EngineTest {};

    /** @brief Provides the host backend whose engine the small cases create their state on. */
    class Small_ModelState : public ::testing::Test
    {
        protected:
            /** @brief The backend whose tasks run on the host. */
            SushiAI::HostExecutionBackend backend;
    };

    using Medium_ModelStateDeathTest = Medium_ModelState;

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

    /** @brief Builds an entry of a given name and identity, for the from_entries cases. */
    NN::StateEntry make_entry(std::string name, std::uint64_t state)
    {
        NN::StateEntry entry;
        entry.name = std::move(name);
        entry.state = Graph::StateID{state};
        entry.shape = Shape{2};
        return entry;
    }
} // namespace

/** @brief Tests that a traced Sequential lists its parameters in walk order with their shapes. */
TEST_F(Small_ModelState, CreateListsParametersInWalkOrder)
{
    MLP model = make_mlp();
    Graph::Graph graph;
    trace_mlp(model, graph);

    SA_ASSERT_OK_AND_ASSIGN(NN::ModelState state, NN::ModelState::create(backend.engine(), model));
    const auto entries = state.entries();
    ASSERT_EQ(entries.size(), 4u);
    EXPECT_EQ(entries[0].name, "0.weight");
    EXPECT_EQ(entries[0].shape, (Shape{8, 6}));
    EXPECT_EQ(entries[1].name, "0.bias");
    EXPECT_EQ(entries[1].shape, (Shape{8}));
    EXPECT_EQ(entries[2].name, "2.weight");
    EXPECT_EQ(entries[2].shape, (Shape{4, 8}));
    EXPECT_EQ(entries[3].name, "2.bias");
    EXPECT_EQ(entries[3].shape, (Shape{4}));
    for (const NN::StateEntry& entry : entries)
        EXPECT_EQ(entry.kind, NN::StateKind::Parameter);
}

/**
 * @brief Tests that a training trace of a BatchNorm2d lists its two parameters and its two
 *        buffers under the row's name, with the buffers' constant starting values.
 */
TEST_F(Small_ModelState, CreateListsBuffersAfterATrainingTrace)
{
    NN::ModelGraph model(Shape{4, 4, 3});
    SA_ASSERT_OK_AND_ASSIGN(const auto norm,
                            model.add("bn", NN::BatchNorm2d(3, NN::NormOptions{}), model.input()));
    SA_EXPECT_OK(model.output("normalised", norm));

    Graph::Graph graph;
    const Graph::GraphBuilder builder(graph);
    const Graph::ValueID x = builder.input(Shape{2, 4, 4, 3}, "x");
    NN::BufferUpdateList list;
    SA_EXPECT_OK(model.trace(NN::Trace::training(builder, list), x));

    SA_ASSERT_OK_AND_ASSIGN(NN::ModelState state, NN::ModelState::create(backend.engine(), model));
    const auto entries = state.entries();
    ASSERT_EQ(entries.size(), 4u);
    EXPECT_EQ(entries[0].name, "bn.weight");
    EXPECT_EQ(entries[0].kind, NN::StateKind::Parameter);
    EXPECT_EQ(entries[1].name, "bn.bias");
    EXPECT_EQ(entries[1].kind, NN::StateKind::Parameter);
    EXPECT_EQ(entries[2].name, "bn.running_mean");
    EXPECT_EQ(entries[2].kind, NN::StateKind::Buffer);
    EXPECT_EQ(entries[2].init.kind, NN::ParameterInit::Kind::Constant);
    EXPECT_EQ(entries[2].init.constant, 0.0);
    EXPECT_EQ(entries[3].name, "bn.running_var");
    EXPECT_EQ(entries[3].kind, NN::StateKind::Buffer);
    EXPECT_EQ(entries[3].init.kind, NN::ParameterInit::Kind::Constant);
    EXPECT_EQ(entries[3].init.constant, 1.0);
}

/**
 * @brief Tests that listing a traced model gives the names, shapes, element types and kinds that
 *        create() gives, parameters and buffers alike, with no engine involved.
 */
TEST_F(Small_ModelState, ListStateEntriesEqualsTheEntriesCreateProduces)
{
    NN::ModelGraph model(Shape{4, 4, 3});
    SA_ASSERT_OK_AND_ASSIGN(const auto norm,
                            model.add("bn", NN::BatchNorm2d(3, NN::NormOptions{}), model.input()));
    SA_EXPECT_OK(model.output("normalised", norm));

    Graph::Graph graph;
    const Graph::GraphBuilder builder(graph);
    const Graph::ValueID x = builder.input(Shape{2, 4, 4, 3}, "x");
    NN::BufferUpdateList list;
    SA_EXPECT_OK(model.trace(NN::Trace::training(builder, list), x));

    SA_ASSERT_OK_AND_ASSIGN(const std::vector<NN::StateEntry> listed,
                            NN::list_state_entries(model, "net"));
    SA_ASSERT_OK_AND_ASSIGN(NN::ModelState state,
                            NN::ModelState::create(backend.engine(), model, "net"));
    const auto created = state.entries();
    ASSERT_EQ(listed.size(), 4u);
    ASSERT_EQ(listed.size(), created.size());
    for (std::size_t i = 0; i < listed.size(); ++i)
    {
        EXPECT_EQ(listed[i].name, created[i].name);
        EXPECT_EQ(listed[i].shape, created[i].shape);
        EXPECT_EQ(listed[i].dtype, created[i].dtype);
        EXPECT_EQ(listed[i].kind, created[i].kind);
        EXPECT_EQ(listed[i].state, created[i].state);
    }
    EXPECT_EQ(listed[0].name, "net.bn.weight");
    EXPECT_EQ(listed[0].shape, (Shape{3}));
    EXPECT_EQ(listed[2].name, "net.bn.running_mean");
    EXPECT_EQ(listed[2].kind, NN::StateKind::Buffer);
}

/**
 * @brief Tests that a convolution weight lists as KernelLast, a depthwise one as
 *        DepthwiseKernelLast, and a linear weight and every bias as Plain.
 */
TEST_F(Small_ModelState, ListStateEntriesStatesTheLayoutOfEachKernel)
{
    Graph::Graph graph;
    const Graph::GraphBuilder builder(graph);
    const Graph::ValueID image = builder.input(Shape{1, 6, 6, 3}, "image");
    const Graph::ValueID vector = builder.input(Shape{1, 6}, "vector");

    NN::Conv2d dense;
    dense.in_channels = 3;
    dense.out_channels = 4;
    dense.geometry.kernel_h = 3;
    dense.geometry.kernel_w = 3;
    NN::Conv2d depthwise = dense;
    depthwise.out_channels = 3;
    depthwise.groups = 3;
    NN::Linear linear{6, 2};
    SA_EXPECT_OK(dense.forward(builder, image));
    SA_EXPECT_OK(depthwise.forward(builder, image));
    SA_EXPECT_OK(linear.forward(builder, vector));

    SA_ASSERT_OK_AND_ASSIGN(const std::vector<NN::StateEntry> conv,
                            NN::list_state_entries(dense));
    SA_ASSERT_OK_AND_ASSIGN(const std::vector<NN::StateEntry> channel,
                            NN::list_state_entries(depthwise));
    SA_ASSERT_OK_AND_ASSIGN(const std::vector<NN::StateEntry> dense_rows,
                            NN::list_state_entries(linear));
    ASSERT_EQ(conv.size(), 2u);
    EXPECT_EQ(conv[0].layout, NN::StateLayout::KernelLast);
    EXPECT_EQ(conv[1].layout, NN::StateLayout::Plain);
    ASSERT_FALSE(channel.empty());
    EXPECT_EQ(channel[0].layout, NN::StateLayout::DepthwiseKernelLast);
    ASSERT_FALSE(dense_rows.empty());
    EXPECT_EQ(dense_rows[0].layout, NN::StateLayout::Plain);
}

/** @brief Tests that a model never traced gives a valid state with no entries. */
TEST_F(Small_ModelState, AnUntracedModelGivesAnEmptyState)
{
    MLP model = make_mlp();

    SA_ASSERT_OK_AND_ASSIGN(NN::ModelState state, NN::ModelState::create(backend.engine(), model));
    EXPECT_TRUE(state.entries().empty());
}

/** @brief Tests that a prefix given to create() is joined to every entry name. */
TEST_F(Small_ModelState, APrefixIsJoinedToEveryName)
{
    MLP model = make_mlp();
    Graph::Graph graph;
    trace_mlp(model, graph);

    SA_ASSERT_OK_AND_ASSIGN(NN::ModelState state,
                            NN::ModelState::create(backend.engine(), model, "model"));
    const auto entries = state.entries();
    ASSERT_FALSE(entries.empty());
    EXPECT_EQ(entries[0].name, "model.0.weight");
}

/** @brief Tests that two entries sharing a name are refused and the name is reported. */
TEST_F(Small_ModelState, TwoEntriesWithOneNameAreRefused)
{
    std::vector<NN::StateEntry> entries{make_entry("shared", 1), make_entry("shared", 2)};

    const auto result = NN::ModelState::from_entries(backend.engine(), std::move(entries));
    SA_EXPECT_FAILURE(result, StatusCode::InvalidDescription, "shared");
}

/** @brief Tests that an entry with no identity stops the process and the report names it. */
TEST_F(Medium_ModelStateDeathTest, AnEntryWithNoIdentityIsFatal)
{
    std::vector<NN::StateEntry> entries{make_entry("orphan", 0)};

    SA_EXPECT_FATAL((void)NN::ModelState::from_entries(*engine, std::move(entries)), "'orphan'",
                    "no identity");
}

/** @brief Tests that the name form and the identity form return the same tensor. */
TEST_F(Small_ModelState, TensorByNameAndByStateAreTheSameStorage)
{
    MLP model = make_mlp();
    Graph::Graph graph;
    trace_mlp(model, graph);
    SA_ASSERT_OK_AND_ASSIGN(NN::ModelState state, NN::ModelState::create(backend.engine(), model));

    const Graph::StateID id = state.entries()[0].state;
    SA_ASSERT_OK_AND_ASSIGN(SushiBLAS::Tensor* by_name, state.tensor("0.weight"));
    SA_ASSERT_OK_AND_ASSIGN(SushiBLAS::Tensor* by_state, state.tensor(id));
    EXPECT_EQ(by_name, by_state);
}

/** @brief Tests that an unknown name is refused, and the refusal names it and the entry count. */
TEST_F(Small_ModelState, AnUnknownNameIsRefusedAndNamed)
{
    MLP model = make_mlp();
    Graph::Graph graph;
    trace_mlp(model, graph);
    SA_ASSERT_OK_AND_ASSIGN(NN::ModelState state, NN::ModelState::create(backend.engine(), model));

    SA_EXPECT_FAILURE(state.tensor("missing.weight"), StatusCode::InvalidDescription,
                      "missing.weight", "4 entries");
}

/** @brief Tests that attach() binds each state leaf of the graph to the state's own storage. */
TEST_F(Medium_ModelState, AttachBindsEveryStateLeafToTheStatesStorage)
{
    MLP model = make_mlp();
    Graph::Graph graph;
    trace_mlp(model, graph);
    SA_ASSERT_OK_AND_ASSIGN(NN::ModelState state, NN::ModelState::create(*engine, model));

    Graph::TensorPool pool(*engine);
    SA_EXPECT_OK(state.attach(graph, pool));
    ASSERT_EQ(graph.state_leaves().size(), 4u);
    for (const std::pair<Graph::StateID, Graph::ValueID>& leaf : graph.state_leaves())
    {
        SA_ASSERT_OK_AND_ASSIGN(SushiBLAS::Tensor* held, state.tensor(leaf.first));
        EXPECT_EQ(pool.tensor(leaf.second).data(), held->data());
    }
}

/** @brief Tests that attach() refuses a graph traced from a different model. */
TEST_F(Small_ModelState, AttachRefusesAGraphOfAnotherModel)
{
    MLP model = make_mlp();
    Graph::Graph graph;
    trace_mlp(model, graph);
    SA_ASSERT_OK_AND_ASSIGN(NN::ModelState state, NN::ModelState::create(backend.engine(), model));

    MLP other = make_mlp();
    Graph::Graph other_graph;
    trace_mlp(other, other_graph);

    Graph::TensorPool pool(backend.engine());
    SA_EXPECT_FAILURE(state.attach(other_graph, pool), StatusCode::Incompatible);
}

/** @brief Tests that a converted state holds the values of the first in the types of the graph. */
TEST_F(Medium_ModelState, AConvertedStateHoldsTheValuesInTheGraphsTypes)
{
    MLP model = make_mlp();
    Graph::Graph graph;
    trace_mlp(model, graph);
    SA_ASSERT_OK_AND_ASSIGN(NN::ModelState state, NN::ModelState::create(*engine, model));
    const std::pair<Graph::StateID, Graph::ValueID> leaf = graph.state_leaves().front();
    SA_ASSERT_OK_AND_ASSIGN(SushiBLAS::Tensor* held, state.tensor(leaf.first));
    std::vector<double> written(static_cast<std::size_t>(held->num_elements));
    for (std::size_t i = 0; i < written.size(); ++i)
        written[i] = 0.25 * static_cast<double>(i) - 3.0;
    SaTest::write_tensor(*held, written);
    graph.value(leaf.second).dtype = DType::Half;

    SA_ASSERT_OK_AND_ASSIGN(NN::ModelState converted, state.converted_for(backend(), graph));

    SA_ASSERT_OK_AND_ASSIGN(const SushiBLAS::Tensor* const half, converted.tensor(leaf.first));
    EXPECT_EQ(half->dtype, DType::Half);
    EXPECT_EQ(SaTest::read_tensor(*half), written);
    EXPECT_EQ(held->dtype, DType::Float32);
}

/** @brief Tests that two pools attached to one state read and write the same numbers. */
TEST_F(Medium_ModelState, TwoPoolsAttachedToOneStateShareStorage)
{
    MLP model = make_mlp();
    Graph::Graph graph;
    trace_mlp(model, graph);
    SA_ASSERT_OK_AND_ASSIGN(NN::ModelState state, NN::ModelState::create(*engine, model));

    Graph::TensorPool first(*engine);
    Graph::TensorPool second(*engine);
    SA_EXPECT_OK(state.attach(graph, first));
    SA_EXPECT_OK(state.attach(graph, second));

    const Graph::ValueID leaf = graph.state_leaves().front().second;
    const float written = 42.5f;
    SA_EXPECT_OK(::SushiAI::write_elements(first.tensor(leaf), 0, SushiRuntime::span<const float>(&written, 1)));
    float read = 0.0f;
    SA_EXPECT_OK(::SushiAI::read_elements(second.tensor(leaf), 0, SushiRuntime::span<float>(&read, 1)));
    EXPECT_EQ(read, written);
}
