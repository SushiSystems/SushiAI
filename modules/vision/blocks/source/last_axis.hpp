/**************************************************************************/
/* last_axis.hpp                                                          */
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
 * @file last_axis.hpp
 * @brief Defines the trace of a Linear over the last axis of a value of any rank.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/nn/layers.hpp>
#include <SushiAI/nn/trace.hpp>
#include <SushiAI/shape/shape.hpp>

namespace SushiAI
{
    namespace Vision::Blocks
    {
        namespace Detail
        {
            /**
             * @brief Traces @p layer over the last axis of @p x, keeping the outer axes.
             * @return The value, or why @p x does not end in the layer's input width.
             */
            [[nodiscard]] inline Result<Graph::ValueID> trace_last_axis(NN::Linear& layer,
                                                                        const NN::Trace& trace,
                                                                        Graph::ValueID x)
            {
                const Graph::GraphBuilder& builder = trace.builder();

                // Held by value: every emission below grows the value table.
                const Shape shape = builder.graph().value(x).shape;
                SA_FAIL_IF(shape.rank() < 2 || layer.in_features <= 0 ||
                               shape[shape.rank() - 1] != layer.in_features,
                           StatusCode::InvalidDescription,
                           "a projection of width {} needs a [..., {}] input; got {}",
                           layer.in_features, layer.in_features, shape.to_string());

                const std::int64_t rows = shape.num_elements() / layer.in_features;
                SA_TRY_ASSIGN(const Graph::ValueID flat,
                              builder.reshape(x, Shape{rows, layer.in_features}));
                const Graph::ValueID mapped = NN::trace_layer(layer, trace, flat);
                SA_TRY(trace.status());

                std::vector<std::int64_t> extents(shape.data(), shape.data() + shape.rank());
                extents.back() = layer.out_features;
                const Shape widened(SushiRuntime::span<const std::int64_t>(extents.data(),
                                                                           extents.size()));
                SA_TRY_ASSIGN(const Graph::ValueID shaped, builder.reshape(mapped, widened));

                return shaped;
            }
        } // namespace Detail
    } // namespace Vision::Blocks
} // namespace SushiAI
