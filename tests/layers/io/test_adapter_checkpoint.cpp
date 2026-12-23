/**************************************************************************/
/* test_adapter_checkpoint.cpp                                            */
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
 * @file test_adapter_checkpoint.cpp
 * @brief Tests the adapter files and that a merged file reproduces the adapted model.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <memory>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/compiled_step.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/io/adapter_checkpoint.hpp>
#include <SushiAI/io/checkpoint.hpp>
#include <SushiAI/layer_rows/layer_registry.hpp>
#include <SushiAI/model_text/model_text.hpp>
#include <SushiAI/nn/adapter_registry.hpp>
#include <SushiAI/nn/adapter_slot.hpp>
#include <SushiAI/nn/init.hpp>
#include <SushiAI/nn/model_graph.hpp>
#include <SushiAI/nn/model_state.hpp>
#include <SushiAI/nn/node_registry.hpp>
#include <SushiAI/nn/trace.hpp>
#include <SushiAI/scratch_files/scratch_file.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>

using namespace SushiAI;
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief A convolution and a linear layer, which both take an adapter. */
    constexpr std::string_view K_MODEL = R"({
        "format_version": 2,
        "input": {"shape": [3, 3, 2]},
        "layers": [{"type": "conv2d", "filters": 2, "kernel": 3, "padding": 1},
                   {"type": "flatten"},
                   {"type": "linear", "units": 3}]
    })";

    /** @brief The shape of one batch of two samples. */
    const Shape K_BATCH{2, 3, 3, 2};

    /** @brief Returns the model of K_MODEL, with a rank-2 adapter of @p type on each slot. */
    NN::ModelGraph make_model(std::string_view type = {})
    {
        NN::ModelGraph model = SaTest::require_value(NN::build_model(
            SaTest::make_layer_registry(), SaTest::model_from(K_MODEL)));
        if (type.empty())
            return model;

        const NN::AdapterEntry entry = SaTest::require_value(NN::find_adapter(type));
        NN::AdapterOptions options{};
        options.rank = 2;
        auto ignore = [](const std::string&, auto&)
        {

        };
        auto attach = [&options, &entry](const std::string&, NN::AdapterSlot& slot)
        {
            slot.attach(entry.make(options));
        };
        const NN::StateVisitor visitor(ignore, ignore, attach);
        model.walk_state({}, visitor);
        return model;
    }

    /** @brief Traces @p model once and returns its initialised state. */
    NN::ModelState make_state(ExecutionBackend& backend, NN::ModelGraph& model,
                              std::uint64_t seed)
    {
        Graph::Graph graph;
        const Graph::GraphBuilder builder(graph);
        model.forward(NN::Trace::evaluation(builder), builder.input(K_BATCH, "x"));
        NN::ModelState state =
            SaTest::require_value(NN::ModelState::create(backend.engine(), model));
        NN::InitPolicy policy;
        policy.seed = seed;
        policy.zero_final_layer = false;
        SA_EXPECT_OK(NN::initialize(backend, state, policy));
        return state;
    }

    /** @brief Writes distinct values over every adapter entry of @p state. */
    void fill_adapters(NN::ModelState& state)
    {
        for (const NN::StateEntry& entry : state.entries())
        {
            if (!entry.adapter)
                continue;

            std::vector<double> values;
            for (std::int64_t i = 0; i < entry.shape.num_elements(); ++i)
                values.push_back(0.05 * static_cast<double>(i % 7) - 0.1);

            SaTest::write_tensor(*SaTest::require_value(state.tensor(entry.state)), values);
        }
    }

    /** @brief Returns the output of @p model over a fixed batch with the tensors of @p state. */
    std::vector<double> run(ExecutionBackend& backend, NN::ModelGraph& model,
                            NN::ModelState& state)
    {
        Graph::Graph graph;
        const Graph::GraphBuilder builder(graph);
        const Graph::ValueID x = builder.input(K_BATCH, "x");
        const Graph::ValueID y = model.forward(NN::Trace::evaluation(builder), x);

        Graph::TensorPool pool(backend.engine());
        SA_EXPECT_OK(state.attach(graph, pool));
        SA_EXPECT_OK(pool.materialise_leaves(graph));
        std::vector<double> input;
        for (std::int64_t i = 0; i < K_BATCH.num_elements(); ++i)
            input.push_back(0.1 * static_cast<double>(i % 11) - 0.5);
        SaTest::write_tensor(pool.tensor(x), input);

        Result<std::unique_ptr<Graph::CompiledStep>> step =
            Graph::CompiledStep::compile(backend, graph, pool);
        SA_EXPECT_OK(step);
        if (!step.has_value())
            return {};
        SA_EXPECT_OK(step.value()->run());
        return SaTest::read_tensor(pool.tensor(y));
    }

    class Medium_AdapterCheckpoint : public SaTest::EngineTest {};

    /** @brief Expects a plain model loaded from the merged adapters of @p type to match. */
    void expect_merge_reproduces(ExecutionBackend& backend, std::string_view type)
    {
        NN::ModelGraph adapted = make_model(type);
        NN::ModelState state = make_state(backend, adapted, 11);
        fill_adapters(state);
        const std::vector<double> expected = run(backend, adapted, state);

        SaTest::ScratchFile file("sushiai_adapter_merged.sushi");
        SA_EXPECT_OK(IO::merge_adapters(adapted, state));
        SA_EXPECT_OK(IO::save_base_checkpoint(file.path(), state));
        NN::ModelGraph plain = make_model();
        NN::ModelState loaded = make_state(backend, plain, 22);
        SA_EXPECT_OK(IO::load_checkpoint(file.path(), loaded));
        const std::vector<double> merged = run(backend, plain, loaded);

        ASSERT_EQ(merged.size(), expected.size());
        for (std::size_t i = 0; i < expected.size(); ++i)
            EXPECT_NEAR(merged[i], expected[i], 1e-5) << "output " << i;
    }
} // namespace

/** @brief Tests that merged LoRA weights give a plain model the adapted model's output. */
TEST_F(Medium_AdapterCheckpoint, AMergedFileReproducesTheAdaptedModel)
{
    expect_merge_reproduces(backend(), "lora");
}

/** @brief Tests that merged DoRA weights give a plain model the adapted model's output. */
TEST_F(Medium_AdapterCheckpoint, AMergedDoraFileReproducesTheAdaptedModel)
{
    expect_merge_reproduces(backend(), "dora");
}

/** @brief Tests that a plain weight file loads into an adapted model and leaves B at zero. */
TEST_F(Medium_AdapterCheckpoint, ABaseFileLoadsIntoAnAdaptedModel)
{
    NN::ModelGraph plain = make_model();
    NN::ModelState base = make_state(backend(), plain, 11);
    SaTest::ScratchFile file("sushiai_adapter_base.sushi");
    SA_EXPECT_OK(IO::save_checkpoint(file.path(), base));
    NN::ModelGraph adapted = make_model("lora");
    NN::ModelState state = make_state(backend(), adapted, 22);

    SA_EXPECT_OK(IO::load_checkpoint(file.path(), state));

    EXPECT_EQ(run(backend(), adapted, state), run(backend(), plain, base));
    SA_EXPECT_FAILURE(IO::load_adapter_checkpoint(file.path(), state), StatusCode::Incompatible,
                      "lora_a");
}

/** @brief Tests that an adapter file holds the adapters alone and supplies nothing else. */
TEST_F(Medium_AdapterCheckpoint, AnAdapterFileHoldsTheAdaptersAlone)
{
    NN::ModelGraph adapted = make_model("lora");
    NN::ModelState state = make_state(backend(), adapted, 11);
    fill_adapters(state);
    SaTest::ScratchFile file("sushiai_adapter_only.sushi");

    SA_EXPECT_OK(IO::save_adapter_checkpoint(file.path(), state));

    NN::ModelState other = make_state(backend(), adapted, 22);
    SA_EXPECT_OK(IO::load_adapter_checkpoint(file.path(), other));
    SA_EXPECT_FAILURE(IO::load_checkpoint(file.path(), other), StatusCode::Incompatible,
                      "does not supply");
    NN::ModelGraph plain = make_model();
    NN::ModelState base = make_state(backend(), plain, 11);
    SA_EXPECT_FAILURE(IO::save_adapter_checkpoint(file.path(), base),
                      StatusCode::InvalidDescription, "no adapter parameter");
}
