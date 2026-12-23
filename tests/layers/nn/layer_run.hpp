/**************************************************************************/
/* layer_run.hpp                                                          */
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
 * @file layer_run.hpp
 * @brief Declares the helpers that run a layer once, or build a model of one model-file row.
 * @author Mustafa Garip
 */

#pragma once

#include <functional>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/execution/execution_backend.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/compiled_step.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/model_text/model_text.hpp>
#include <SushiAI/nn/layer_registry.hpp>
#include <SushiAI/nn/model_graph.hpp>
#include <SushiAI/nn/module.hpp>
#include <SushiAI/nn/node_registry.hpp>
#include <SushiAI/nn/trace.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>

namespace SushiAI::Test
{
    /** @brief Names the leaves a run fills, each with its values. */
    using LeafValues = std::vector<std::pair<Graph::ValueID, std::vector<double>>>;

    /**
     * @brief Returns the output of @p emit over a float64 input of @p shape holding @p input,
     *        after filling the leaves @p leaves names.
     */
    inline std::vector<double> run_layer(
        ExecutionBackend& backend, const Shape& shape, const std::vector<double>& input,
        const std::function<Graph::ValueID(const Graph::GraphBuilder&, Graph::ValueID)>& emit,
        const std::function<LeafValues(const Graph::Graph&)>& leaves = {})
    {
        Graph::Graph graph;
        const Graph::GraphBuilder builder(graph);
        const Graph::ValueID x = builder.input(shape, "x", DType::Float64);
        const Graph::ValueID y = emit(builder, x);

        Graph::TensorPool pool(backend.engine());
        SA_EXPECT_OK(pool.materialise_leaves(graph));
        write_tensor(pool.tensor(x), input);
        if (leaves)
        {
            for (const auto& [id, values] : leaves(graph))
                write_tensor(pool.tensor(id), values);
        }

        Result<std::unique_ptr<Graph::CompiledStep>> step =
            Graph::CompiledStep::compile(backend, graph, pool);
        SA_EXPECT_OK(step);
        if (!step.has_value())
            return {};
        SA_EXPECT_OK(step.value()->run());

        return read_tensor(pool.tensor(y));
    }

    /** @brief Names the values a run gives the parameters of a layer, by parameter name. */
    using NamedValues = std::map<std::string, std::vector<double>>;

    /**
     * @brief Returns the evaluation output of @p layer over @p input of @p shape, with the
     *        parameters @p values names set.
     */
    template<typename L>
    std::vector<double> run_module(ExecutionBackend& backend, L& layer, const Shape& shape,
                                   const std::vector<double>& input, const NamedValues& values)
    {
        return run_layer(
            backend, shape, input,
            [&layer](const Graph::GraphBuilder& builder, Graph::ValueID x) {
                return layer.forward(NN::Trace::evaluation(builder), x);
            },
            [&layer, &values](const Graph::Graph& graph) {
                LeafValues leaves;
                NN::for_each_parameter(layer, [&](const std::string& name, NN::Parameter& held)
                {
                    const auto found = values.find(name);
                    if (found != values.end())
                        leaves.emplace_back(held.id_in(graph), found->second);
                });
                return leaves;
            });
    }

    /** @brief Returns @p count values from -0.7 upward in steps of @p step. */
    inline std::vector<double> ramp(std::int64_t count, double step)
    {
        std::vector<double> values;
        for (std::int64_t i = 0; i < count; ++i)
            values.push_back(step * static_cast<double>(i) - 0.7);

        return values;
    }

    /** @brief Returns the model of one model-file row @p row over samples of @p shape. */
    inline Result<NN::ModelGraph> one_row_model(std::string_view shape, std::string_view row)
    {
        NN::NodeRegistry registry;
        SA_TRY(NN::register_layers(registry));
        const std::string text = R"({"format_version": 2, "input": {"shape": )" +
                                 std::string(shape) + R"(}, "layers": [)" + std::string(row) +
                                 "]}";

        return NN::build_model(registry, model_from(text));
    }
} // namespace SushiAI::Test
