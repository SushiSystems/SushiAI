/**************************************************************************/
/* onnx_fusion.hpp                                                        */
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
 * @file onnx_fusion.hpp
 * @brief Declares the plan that reads an activation spelled in several nodes as one row.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <vector>
#include <SushiAI/interchange/onnx_graph.hpp>
#include "onnx_node_reader.hpp"

namespace SushiAI
{
    namespace Vision::Importers
    {
        namespace Detail
        {
            /** @brief Holds one activation several nodes spell: its row and the nodes it covers. */
            struct OnnxFusion
            {
                std::string_view row_type;         /**< The type of the row, such as "silu". */
                std::string source;                /**< The tensor the activation reads. */
                std::optional<double> slope;       /**< The "slope" key, when the row has one. */
                std::vector<std::size_t> absorbed; /**< The nodes before the last, by index. */
            };

            /** @brief Returns the activation whose last node is @p node, or nothing. */
            using OnnxFusionMatcher = std::optional<OnnxFusion> (*)(const OnnxNodeReader& reader,
                                                                    std::size_t node);

            /** @brief Matches x * sigmoid(x). */
            [[nodiscard]] std::optional<OnnxFusion> match_onnx_silu(const OnnxNodeReader& reader,
                                                                    std::size_t node);

            /** @brief Matches x * tanh(softplus(x)) and the arithmetic an export writes for it. */
            [[nodiscard]] std::optional<OnnxFusion> match_onnx_mish(const OnnxNodeReader& reader,
                                                                    std::size_t node);

            /** @brief Matches relu(x) - relu(-slope * x). */
            [[nodiscard]] std::optional<OnnxFusion> match_onnx_leaky_relu(
                const OnnxNodeReader& reader, std::size_t node);

            /** @brief Holds what each node of a graph is for the translation, by node position. */
            struct OnnxNodePlan
            {
                /** @brief Holds the activation a node ends; empty for any other node. */
                std::vector<std::optional<OnnxFusion>> fusions;

                /** @brief Holds whether the row of a later node covers the node. */
                std::vector<bool> absorbed;
            };

            /**
             * @brief Finds every activation that several nodes of @p nodes spell and no other node
             *        reads into.
             * @param nodes The nodes in file order, as fold_constants returns them.
             * @param graph The graph they come from, for its outputs and its constants.
             */
            [[nodiscard]] OnnxNodePlan plan_onnx_nodes(
                const std::vector<Interchange::OnnxNode>& nodes,
                const Interchange::OnnxGraph& graph);
        } // namespace Detail
    } // namespace Vision::Importers
} // namespace SushiAI
