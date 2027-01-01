/**************************************************************************/
/* onnx_fusion.cpp                                                        */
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
 * @file onnx_fusion.cpp
 * @brief Implements the plan that reads an activation spelled in several nodes as one row.
 * @author Mustafa Garip
 */

#include "onnx_fusion.hpp"

#include <utility>

namespace SushiAI
{
    namespace Vision::Importers
    {
        namespace Detail
        {
            namespace
            {
                /** @brief Lists the activations the plan looks for. */
                constexpr OnnxFusionMatcher K_MATCHERS[] = {
                    &match_onnx_silu,
                    &match_onnx_mish,
                    &match_onnx_leaky_relu,
                };
            } // namespace

            OnnxNodePlan plan_onnx_nodes(const std::vector<Interchange::OnnxNode>& nodes,
                                         const Interchange::OnnxGraph& graph)
            {
                OnnxNodePlan plan;
                plan.fusions.resize(nodes.size());
                plan.absorbed.assign(nodes.size(), false);
                const OnnxNodeReader reader(nodes, graph);
                for (std::size_t at = 0; at < nodes.size(); ++at)
                {
                    for (const OnnxFusionMatcher match : K_MATCHERS)
                    {
                        std::optional<OnnxFusion> found = match(reader, at);
                        if (!found.has_value())
                            continue;
                        for (const std::size_t node : found->absorbed)
                            plan.absorbed[node] = true;
                        plan.fusions[at] = std::move(found);
                        break;
                    }
                }
                return plan;
            }
        } // namespace Detail
    } // namespace Vision::Importers
} // namespace SushiAI
