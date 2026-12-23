/**************************************************************************/
/* graph_evaluation.hpp                                                   */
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
 * @file graph_evaluation.hpp
 * @brief Declares a helper that compiles a graph once and reads values of it.
 * @author Mustafa Garip
 */

#pragma once

#include <memory>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/execution/execution_backend.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/compiled_step.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>

namespace SushiAI::Test
{
    /**
     * @brief Runs @p graph once with the leaves of @p filled holding their values, and returns
     *        the values of @p wanted in order.
     */
    inline std::vector<std::vector<double>> evaluate_graph(
        ExecutionBackend& backend, Graph::Graph& graph,
        const std::vector<std::pair<Graph::ValueID, std::vector<double>>>& filled,
        const std::vector<Graph::ValueID>& wanted)
    {
        Graph::TensorPool pool(backend.engine());
        SA_EXPECT_OK(pool.materialise_leaves(graph));
        for (const auto& [id, values] : filled)
            write_tensor(pool.tensor(id), values);

        Result<std::unique_ptr<Graph::CompiledStep>> step =
            Graph::CompiledStep::compile(backend, graph, pool);
        SA_EXPECT_OK(step);
        std::vector<std::vector<double>> read(wanted.size());
        if (!step.has_value())
            return read;

        SA_EXPECT_OK(step.value()->run());
        for (std::size_t i = 0; i < wanted.size(); ++i)
            read[i] = read_tensor(pool.tensor(wanted[i]));

        return read;
    }
} // namespace SushiAI::Test
