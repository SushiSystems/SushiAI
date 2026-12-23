/**************************************************************************/
/* lora_adapter.cpp                                                       */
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
 * @file lora_adapter.cpp
 * @brief Implements the LoRA adapter and its merge into a weight.
 * @author Mustafa Garip
 */

#include <SushiAI/nn/lora_adapter.hpp>

#include <cstddef>
#include <cstdint>
#include <vector>

#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiRuntime/core/span.hpp>

#include <SushiAI/allocation/host_copy.hpp>
#include <SushiAI/graph/traced.hpp>
#include <SushiAI/nn/dropout.hpp>
#include <SushiAI/nn/model_state.hpp>
#include <SushiAI/nn/trace.hpp>
#include <SushiAI/seam/seam.hpp>

namespace SushiAI
{
    namespace NN
    {
        namespace
        {
            constexpr std::string_view K_DOWN_NAME = "lora_a";
            constexpr std::string_view K_UP_NAME = "lora_b";

            /** @brief Returns @p shape with its extent @p axis replaced by @p extent. */
            [[nodiscard]] Result<Shape> with_extent(const Shape& shape, std::int32_t axis,
                                                    std::int64_t extent) noexcept
            {
                std::vector<std::int64_t> dims(shape.data(), shape.data() + shape.rank());
                dims[static_cast<std::size_t>(axis)] = extent;
                return Shape::make(
                    SushiRuntime::span<const std::int64_t>(dims.data(), dims.size()));
            }

            /** @brief Adds @p scale * up @ down, both row-major, to @p weight. */
            void add_product(std::vector<double>& weight, const std::vector<double>& down,
                             const std::vector<double>& up, std::size_t rank,
                             double scale) noexcept
            {
                const std::size_t taps = down.size() / rank;
                for (std::size_t i = 0; i < weight.size(); ++i)
                {
                    const std::size_t out = i / taps;
                    double sum = 0.0;
                    for (std::size_t r = 0; r < rank; ++r)
                        sum += up[out * rank + r] * down[r * taps + i % taps];
                    weight[i] += scale * sum;
                }
            }
        } // namespace

        LoraAdapter::LoraAdapter(const AdapterOptions& options) noexcept
            : options_(options)
        {

        }

        std::unique_ptr<WeightAdapter> LoraAdapter::clone() const noexcept
        {
            return std::make_unique<LoraAdapter>(*this);
        }

        Status LoraAdapter::declare(const Graph::GraphBuilder& builder, const AdaptedLayer& layer,
                                    Graph::ValueID& down, Graph::ValueID& up) noexcept
        {
            // Held by value; declaring a parameter grows the value table.
            const Shape base = builder.graph().value(layer.weight).shape;
            const DType dtype = builder.graph().value(layer.weight).dtype;
            const std::int64_t outputs = base[0];
            const std::int64_t taps = base.num_elements() / outputs;
            SA_TRY_ASSIGN(const Shape lowered, with_extent(base, 0, options_.rank));

            SA_TRY_ASSIGN(down, down_.declare(builder, lowered, ParameterRole::Weight,
                                              ParameterInit::fan_scaled(), taps, options_.rank,
                                              K_DOWN_NAME, dtype));
            down_.set_layout(layer.layout);
            down_.mark_adapter();

            // B starts at zero, so the first step's output is the base layer's.
            SA_TRY_ASSIGN(up, up_.declare(builder, Shape{outputs, options_.rank},
                                          ParameterRole::Weight,
                                          ParameterInit::constant_value(0.0), options_.rank,
                                          outputs, K_UP_NAME, dtype));
            up_.mark_adapter();
            return Status();
        }

        Result<Graph::ValueID> LoraAdapter::apply(const Trace& trace,
                                                  const AdaptedLayer& layer) noexcept
        {
            const Graph::GraphBuilder& builder = trace.builder();
            Graph::ValueID down = Graph::K_NO_VALUE;
            Graph::ValueID up = Graph::K_NO_VALUE;
            SA_TRY(declare(builder, layer, down, up));

            Graph::ValueID x = layer.input;
            if (trace.mode() == TraceMode::Training)
            {
                Dropout drop{};
                drop.rate = options_.dropout;
                x = drop.trace_training(trace, x);
                SA_TRY(trace.status());
            }

            SA_TRY_ASSIGN(const Graph::ValueID narrow, layer.project(x, down));
            const Shape produced = builder.graph().value(narrow).shape;
            const std::int64_t outputs = builder.graph().value(up).shape[0];
            SA_TRY_ASSIGN(const Shape widened,
                          with_extent(produced, produced.rank() - 1, outputs));

            const Graph::Traced rows = builder.reshape(
                narrow, Shape{produced.num_elements() / options_.rank, options_.rank});
            const Graph::Traced raised = builder.matmul(rows, up, false, true);
            const Graph::Traced delta =
                builder.scale(builder.reshape(raised, widened), options_.scale());

            SA_TRY_ASSIGN(const Graph::ValueID sum, builder.add(layer.output, delta));
            return sum;
        }

        Graph::Traced LoraAdapter::weight_change(const Graph::GraphBuilder& builder,
                                                 const AdaptedLayer& layer) const noexcept
        {
            const Shape base = builder.graph().value(layer.weight).shape;
            const std::int64_t outputs = base[0];
            const std::int64_t taps = base.num_elements() / outputs;

            const Graph::Traced rows = builder.reshape(down_.id_in(builder.graph()),
                                                       Shape{options_.rank, taps});
            const Graph::Traced product =
                builder.matmul(up_.id_in(builder.graph()), rows, false, false);
            return builder.scale(builder.reshape(product, base), options_.scale());
        }

        void LoraAdapter::walk_state(std::string_view prefix,
                                     const StateVisitor& visitor) noexcept
        {
            if (down_.declared())
                visitor.parameter(Detail::join(prefix, K_DOWN_NAME), down_);
            if (up_.declared())
                visitor.parameter(Detail::join(prefix, K_UP_NAME), up_);
        }

        Status LoraAdapter::merge_into(ModelState& state, Graph::StateID weight) const noexcept
        {
            return SushiAI::Detail::guard(SushiAI::Detail::SeamPhase::Allocate, [&]() -> Status
            {
                SA_TRY_ASSIGN(SushiBLAS::Tensor* const target, state.tensor(weight));
                SA_TRY_ASSIGN(SushiBLAS::Tensor* const down, state.tensor(down_.state()));
                SA_TRY_ASSIGN(SushiBLAS::Tensor* const up, state.tensor(up_.state()));
                SA_TRY_ASSIGN(std::vector<double> values, read_reals(*target));
                SA_TRY_ASSIGN(const std::vector<double> lowered, read_reals(*down));
                SA_TRY_ASSIGN(const std::vector<double> raised, read_reals(*up));

                const std::size_t rank = static_cast<std::size_t>(options_.rank);
                const std::size_t taps = lowered.size() / rank;
                SA_FAIL_IF(values.size() != raised.size() / rank * taps,
                           StatusCode::Incompatible,
                           "a LoRA pair of {} by {} does not fit a weight of {} elements",
                           raised.size() / rank, taps, values.size());

                add_product(values, lowered, raised, rank, options_.scale());
                return write_reals(*target, values);
            });
        }

    } // namespace NN
} // namespace SushiAI
