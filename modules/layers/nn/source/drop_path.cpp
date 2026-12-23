/**************************************************************************/
/* drop_path.cpp                                                          */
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
 * @file drop_path.cpp
 * @brief Implements DropPath and its node factory.
 * @author Mustafa Garip
 */

#include <SushiAI/nn/drop_path.hpp>

#include <cstdint>
#include <utility>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/dropout_mask.hpp>
#include <SushiAI/nn/node_attributes.hpp>

namespace SushiAI
{
    namespace NN
    {
        namespace
        {
            /** @brief Names the key that holds a row's drop rate. */
            constexpr std::string_view K_RATE_KEY = "rate";

            /** @brief Lists every key a "droppath" row accepts. */
            constexpr std::string_view K_DROP_PATH_KEYS[] = {K_RATE_KEY};

            /** @brief Returns InvalidDescription unless @p rate lies in [0, 1). */
            [[nodiscard]] Status check_rate(double rate)
            {
                SA_FAIL_IF(!(rate >= 0.0 && rate < 1.0), StatusCode::InvalidDescription,
                           "DropPath needs a rate in [0, 1); got {}", rate);

                return Status();
            }

            /** @brief Returns @p x times one mask value per sample, or why it cannot. */
            [[nodiscard]] Result<Graph::ValueID> trace_dropped(const DropPath& layer,
                                                               const Trace& trace,
                                                               Graph::ValueID x)
            {
                SA_TRY(check_rate(layer.rate));
                if (layer.rate == 0.0)
                    return x;

                const Graph::GraphBuilder& builder = trace.builder();
                const std::int64_t batch = builder.graph().value(x).shape[0];
                const DType dtype = builder.graph().value(x).dtype;
                const std::uint64_t seed =
                    Graph::dropout_site_seed(trace.seed(), trace.claim_random_site());

                SA_TRY_ASSIGN(const Graph::ValueID ones,
                              builder.constant(Shape{batch}, 1.0, dtype));
                SA_TRY_ASSIGN(const Graph::DropoutResult mask,
                              builder.dropout(ones, layer.rate, seed));
                SA_TRY_ASSIGN(const Graph::ValueID kept,
                              builder.broadcast_mul(x, mask.output,
                                                    Graph::BroadcastSide::Leading));
                return kept;
            }
        } // namespace

        Graph::ValueID DropPath::trace_training(const Trace& trace, Graph::ValueID x) noexcept
        {
            return trace.value_or_fail(trace_dropped(*this, trace, x), x);
        }

        Graph::ValueID DropPath::trace_evaluation(const Trace& trace, Graph::ValueID x) noexcept
        {
            const Status checked = check_rate(rate);
            if (!checked.is_ok())
                trace.fail(checked);

            return x;
        }

        Result<Shape> DropPath::output_shape(const Shape& input) const noexcept
        {
            return input;
        }

        Result<std::unique_ptr<Node>> make_drop_path_node(ShapeSpan inputs,
                                                          const Config::Value& attributes,
                                                          std::string_view context) noexcept
        {
            SA_TRY(Detail::reject_unknown_keys(attributes, Detail::KeySpan(K_DROP_PATH_KEYS),
                                               context));
            SA_FAIL_IF(inputs.size() != 1, StatusCode::InvalidDescription,
                       "{} reads one input, but it was given {}", context, inputs.size());

            DropPath layer{};
            SA_TRY_ASSIGN(layer.rate, Detail::read_real(attributes, K_RATE_KEY, context));
            SA_TRY(SA_ANNOTATE(check_rate(layer.rate), "{} '{}'", context, K_RATE_KEY));

            return Detail::wrap_block(std::move(layer), inputs[0]);
        }

    } // namespace NN
} // namespace SushiAI
