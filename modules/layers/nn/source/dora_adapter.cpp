/**************************************************************************/
/* dora_adapter.cpp                                                       */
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
 * @file dora_adapter.cpp
 * @brief Traces and merges DoRA over the LoRA pair it holds.
 * @author Mustafa Garip
 */

#include <SushiAI/nn/dora_adapter.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#include <SushiBLAS/tensor/tensor.hpp>

#include <SushiAI/allocation/host_copy.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/graph/traced.hpp>
#include <SushiAI/nn/model_state.hpp>
#include <SushiAI/nn/trace.hpp>
#include <SushiAI/seam/seam.hpp>

namespace SushiAI
{
    namespace NN
    {
        namespace
        {
            constexpr std::string_view K_MAGNITUDE_NAME = "dora_magnitude";

            /** @brief The floor of a squared output norm, which keeps a zero row finite. */
            constexpr double K_SQUARED_FLOOR = 1e-12;

            /** @brief Traces the [out] norms of an [out, ...] weight, floored above zero. */
            [[nodiscard]] Graph::Traced output_norms(const Graph::GraphBuilder& builder,
                                                     const Graph::Traced& weight,
                                                     const Shape& outputs) noexcept
            {
                const Graph::Traced squares = builder.sum_along(
                    builder.mul(weight, weight), outputs, Graph::BroadcastSide::Leading);
                return builder.sqrt(builder.maximum(
                    squares, builder.constant_like(squares, K_SQUARED_FLOOR)));
            }

            /** @brief Returns output_norms() of the @p outputs rows of @p weight, on the host. */
            [[nodiscard]] std::vector<double> row_norms(const std::vector<double>& weight,
                                                        std::size_t outputs) noexcept
            {
                const std::size_t taps = weight.size() / outputs;
                std::vector<double> norms(outputs, 0.0);
                for (std::size_t i = 0; i < weight.size(); ++i)
                    norms[i / taps] += weight[i] * weight[i];

                for (double& norm : norms)
                    norm = std::sqrt(std::max(norm, K_SQUARED_FLOOR));

                return norms;
            }
        } // namespace

        DoraAdapter::DoraAdapter(const AdapterOptions& options) noexcept
            : pair_(options)
        {

        }

        std::unique_ptr<WeightAdapter> DoraAdapter::clone() const noexcept
        {
            return std::make_unique<DoraAdapter>(*this);
        }

        Result<Graph::ValueID> DoraAdapter::apply(const Trace& trace,
                                                  const AdaptedLayer& layer) noexcept
        {
            SA_TRY_ASSIGN(const Graph::ValueID sum, pair_.apply(trace, layer));

            const Graph::GraphBuilder& builder = trace.builder();
            const std::int64_t count = builder.graph().value(layer.weight).shape[0];
            const DType dtype = builder.graph().value(layer.weight).dtype;
            const DType working = dtype == DType::Half ? DType::Float32 : dtype;
            const Shape outputs{count};
            SA_TRY_ASSIGN(const Graph::ValueID offset,
                          magnitude_.declare(builder, outputs, ParameterRole::Bias,
                                             ParameterInit::constant_value(0.0), count, count,
                                             K_MAGNITUDE_NAME, dtype));
            magnitude_.mark_adapter();

            const Graph::Traced base = builder.cast(layer.weight, working);
            const Graph::Traced changed =
                builder.add(base, builder.cast(pair_.weight_change(builder, layer), working));
            const Graph::Traced magnitude = builder.add(output_norms(builder, base, outputs),
                                                        builder.cast(offset, working));
            const Graph::Traced gain =
                builder.div(magnitude, output_norms(builder, changed, outputs));

            // y = sum + (g - 1) (sum - b), which is sum bit for bit while g is 1.
            const Graph::Traced excess = builder.cast(
                builder.sub(gain, builder.constant_like(gain, 1.0)),
                builder.graph().value(sum).dtype);
            const Graph::Traced free =
                layer.bias == Graph::K_NO_VALUE
                    ? Graph::Traced(sum)
                    : builder.broadcast_sub(sum, layer.bias, Graph::BroadcastSide::Trailing);
            SA_TRY_ASSIGN(const Graph::ValueID rescaled,
                          builder.add(sum, builder.broadcast_mul(
                                               free, excess, Graph::BroadcastSide::Trailing)));
            return rescaled;
        }

        void DoraAdapter::walk_state(std::string_view prefix,
                                     const StateVisitor& visitor) noexcept
        {
            pair_.walk_state(prefix, visitor);
            if (magnitude_.declared())
                visitor.parameter(Detail::join(prefix, K_MAGNITUDE_NAME), magnitude_);
        }

        Status DoraAdapter::merge_into(ModelState& state, Graph::StateID weight) const noexcept
        {
            return SushiAI::Detail::guard(SushiAI::Detail::SeamPhase::Allocate, [&]() -> Status
            {
                SA_TRY_ASSIGN(SushiBLAS::Tensor* const target, state.tensor(weight));
                SA_TRY_ASSIGN(SushiBLAS::Tensor* const stored, state.tensor(magnitude_.state()));
                SA_TRY_ASSIGN(const std::vector<double> offsets, read_reals(*stored));
                SA_TRY_ASSIGN(const std::vector<double> base, read_reals(*target));
                const std::vector<double> magnitudes = row_norms(base, offsets.size());

                // The pair folds W + s B A into the target; each output is then rescaled.
                SA_TRY(pair_.merge_into(state, weight));
                SA_TRY_ASSIGN(std::vector<double> values, read_reals(*target));
                const std::vector<double> norms = row_norms(values, offsets.size());
                const std::size_t taps = values.size() / offsets.size();
                for (std::size_t i = 0; i < values.size(); ++i)
                {
                    const std::size_t out = i / taps;
                    values[i] *= (magnitudes[out] + offsets[out]) / norms[out];
                }

                return write_reals(*target, values);
            });
        }

    } // namespace NN
} // namespace SushiAI
