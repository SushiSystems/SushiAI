/**************************************************************************/
/* fake_quant_adapter.cpp                                                 */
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
 * @file fake_quant_adapter.cpp
 * @brief Traces fake quantised layers and fits their scales.
 * @author Mustafa Garip
 */

#include <SushiAI/nn/fake_quant_adapter.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string_view>
#include <vector>

#include <SushiBLAS/tensor/tensor.hpp>

#include <SushiAI/allocation/host_copy.hpp>
#include <SushiAI/graph/fake_quant_grid.hpp>
#include <SushiAI/nn/model_state.hpp>
#include <SushiAI/nn/quantized_port.hpp>
#include <SushiAI/nn/trace.hpp>
#include <SushiAI/seam/seam.hpp>

namespace SushiAI
{
    namespace NN
    {
        namespace
        {
            constexpr std::string_view K_WEIGHT_SCALE = "weight_scale";
            constexpr std::string_view K_INPUT_SCALE = "activation_scale";
            constexpr std::string_view K_INPUT_OFFSET = "activation_offset";

            /** @brief The smallest scale a grid divides by, representable in HALF. */
            constexpr double K_SCALE_FLOOR = 1e-5;

            /** @brief Returns the signed symmetric grid of @p bits. */
            [[nodiscard]] Graph::FakeQuantGrid signed_grid(std::int32_t bits) noexcept
            {
                Graph::FakeQuantGrid grid;
                grid.q_max = (1 << (bits - 1)) - 1;
                grid.q_min = -grid.q_max - 1;
                return grid;
            }

            /** @brief Returns the unsigned grid of @p bits, which an offset shifts. */
            [[nodiscard]] Graph::FakeQuantGrid unsigned_grid(std::int32_t bits) noexcept
            {
                Graph::FakeQuantGrid grid;
                grid.q_min = 0;
                grid.q_max = (1 << bits) - 1;
                return grid;
            }

            /** @brief Returns the step size gradient factor 1 / sqrt(count * q_max). */
            [[nodiscard]] double step_factor(std::int64_t count, std::int32_t q_max) noexcept
            {
                return 1.0 / std::sqrt(static_cast<double>(count) * q_max);
            }

            /** @brief Traces |scale| bounded below by the floor. */
            [[nodiscard]] Graph::Traced positive(const Graph::GraphBuilder& builder,
                                                 Graph::ValueID scale) noexcept
            {
                const Graph::Traced size = builder.abs(scale);
                return builder.maximum(size, builder.constant_like(size, K_SCALE_FLOOR));
            }

            /** @brief Traces the layer's operator over @p x and @p weight, its bias added. */
            [[nodiscard]] Result<Graph::ValueID> operate(const Graph::GraphBuilder& builder,
                                                         const AdaptedLayer& layer,
                                                         const Graph::Traced& x,
                                                         const Graph::Traced& weight) noexcept
            {
                SA_TRY_ASSIGN(const Graph::ValueID input, x);
                SA_TRY_ASSIGN(const Graph::ValueID rows, weight);
                Graph::Traced y = layer.project(input, rows);
                if (layer.bias != Graph::K_NO_VALUE)
                    y = builder.broadcast_add(y, layer.bias, Graph::BroadcastSide::Trailing);
                SA_TRY_ASSIGN(const Graph::ValueID out, y);
                return out;
            }

            /** @brief Returns the largest |value| of each of @p channels, over q_max. */
            [[nodiscard]] std::vector<double> channel_scales(const std::vector<double>& values,
                                                             std::size_t channels, bool trailing,
                                                             std::int32_t q_max)
            {
                const std::size_t width = values.size() / channels;
                std::vector<double> scales(channels, 0.0);
                for (std::size_t i = 0; i < values.size(); ++i)
                {
                    double& largest = scales[trailing ? i % channels : i / width];
                    largest = std::max(largest, std::abs(values[i]));
                }
                for (double& scale : scales)
                    scale = std::max(scale / q_max, K_SCALE_FLOOR);

                return scales;
            }
        } // namespace

        FakeQuantAdapter::FakeQuantAdapter(const FakeQuantOptions& options) noexcept
            : options_(options)
        {
            weight_scale_.mark_adapter();
            input_scale_.mark_adapter();
            input_offset_.mark_adapter();
            input_offset_.mark_constant();
            if (!options_.learn_scale)
            {
                weight_scale_.mark_constant();
                input_scale_.mark_constant();
            }
        }

        std::unique_ptr<WeightAdapter> FakeQuantAdapter::clone() const noexcept
        {
            return std::make_unique<FakeQuantAdapter>(*this);
        }

        bool FakeQuantAdapter::replaces_output() const noexcept
        {
            return true;
        }

        const FakeQuantOptions& FakeQuantAdapter::options() const noexcept
        {
            return options_;
        }

        Result<Graph::ValueID> FakeQuantAdapter::apply(const Trace& trace,
                                                       const AdaptedLayer& layer) noexcept
        {
            const Graph::GraphBuilder& builder = trace.builder();
            Graph::ValueID weight_scale = Graph::K_NO_VALUE;
            Graph::ValueID input_scale = Graph::K_NO_VALUE;
            SA_TRY(declare(builder, layer, weight_scale, input_scale));

            // A calibrating trace runs the float operator and reports what it reads.
            if (QuantizedPortList* const ports = trace.collection<QuantizedPortList>())
            {
                ports->push_back(QuantizedPort{layer.input, layer.weight, this});
                return operate(builder, layer, layer.input, layer.weight);
            }

            const Shape shape = builder.graph().value(layer.weight).shape;
            const std::int64_t channels = weight_scale_.shape()[0];
            Graph::FakeQuantGrid grid = signed_grid(options_.weight_bits);
            grid.axis = !options_.per_channel ? Graph::QuantAxis::PerTensor
                        : trailing_channels_   ? Graph::QuantAxis::Trailing
                                               : Graph::QuantAxis::Leading;
            grid.gradient_scale = step_factor(shape.num_elements() / channels, grid.q_max);
            const Graph::Traced weight =
                builder.fake_quantize(layer.weight, positive(builder, weight_scale), grid);

            if (options_.activation_bits == 0)
                return operate(builder, layer, layer.input, weight);

            return operate(builder, layer, quantize_input(builder, layer.input, input_scale),
                           weight);
        }

        Status FakeQuantAdapter::declare(const Graph::GraphBuilder& builder,
                                         const AdaptedLayer& layer, Graph::ValueID& weight,
                                         Graph::ValueID& input) noexcept
        {
            // Held by value; declaring a parameter grows the value table.
            const Shape shape = builder.graph().value(layer.weight).shape;
            const DType dtype = builder.graph().value(layer.weight).dtype;
            trailing_channels_ = layer.layout == StateLayout::DepthwiseKernelLast;
            const std::int64_t channels =
                !options_.per_channel ? 1
                : trailing_channels_  ? shape[shape.rank() - 1]
                                      : shape[0];

            SA_TRY_ASSIGN(weight, weight_scale_.declare(
                                      builder, Shape{channels}, ParameterRole::Bias,
                                      ParameterInit::constant_value(0.0), channels, channels,
                                      K_WEIGHT_SCALE, dtype));
            if (options_.activation_bits == 0)
                return Status();

            const DType input_dtype = builder.graph().value(layer.input).dtype;
            SA_TRY_ASSIGN(input, input_scale_.declare(builder, Shape{1}, ParameterRole::Bias,
                                                      ParameterInit::constant_value(0.0), 1, 1,
                                                      K_INPUT_SCALE, input_dtype));
            if (!options_.symmetric_activations)
            {
                SA_TRY(input_offset_.declare(builder, Shape{1}, ParameterRole::Bias,
                                             ParameterInit::constant_value(0.0), 1, 1,
                                             K_INPUT_OFFSET, input_dtype));
            }

            return Status();
        }

        Graph::Traced FakeQuantAdapter::quantize_input(const Graph::GraphBuilder& builder,
                                                       Graph::ValueID x,
                                                       Graph::ValueID scale) noexcept
        {
            const Shape shape = builder.graph().value(x).shape;
            // The step size gradient counts the activations of one row.
            const std::int64_t per_row = shape.num_elements() / shape[0];
            if (options_.symmetric_activations)
            {
                Graph::FakeQuantGrid grid = signed_grid(options_.activation_bits);
                grid.gradient_scale = step_factor(per_row, grid.q_max);
                return builder.fake_quantize(x, positive(builder, scale), grid);
            }

            Graph::FakeQuantGrid grid = unsigned_grid(options_.activation_bits);
            grid.gradient_scale = step_factor(per_row, grid.q_max);
            // A [1] vector is a suffix of the [elements, 1] view, never of the input itself.
            const Graph::ValueID offset = input_offset_.id_in(builder.graph());
            const Graph::Traced column =
                builder.reshape(x, Shape{shape.num_elements(), 1});
            const Graph::Traced shifted =
                builder.broadcast_sub(column, offset, Graph::BroadcastSide::Trailing);
            const Graph::Traced rounded =
                builder.fake_quantize(shifted, positive(builder, scale), grid);
            return builder.reshape(
                builder.broadcast_add(rounded, offset, Graph::BroadcastSide::Trailing), shape);
        }

        void FakeQuantAdapter::walk_state(std::string_view prefix,
                                          const StateVisitor& visitor) noexcept
        {
            if (weight_scale_.declared())
                visitor.parameter(Detail::join(prefix, K_WEIGHT_SCALE), weight_scale_);
            if (input_scale_.declared())
                visitor.parameter(Detail::join(prefix, K_INPUT_SCALE), input_scale_);
            if (input_offset_.declared())
                visitor.parameter(Detail::join(prefix, K_INPUT_OFFSET), input_offset_);
        }

        Status FakeQuantAdapter::fit_scales(ModelState& state, Graph::StateID weight, double low,
                                            double high) noexcept
        {
            return SushiAI::Detail::guard(SushiAI::Detail::SeamPhase::Allocate, [&]() -> Status
            {
                const std::int32_t q_max = signed_grid(options_.weight_bits).q_max;
                SA_TRY_ASSIGN(SushiBLAS::Tensor* const source, state.tensor(weight));
                SA_TRY_ASSIGN(SushiBLAS::Tensor* const scales,
                              state.tensor(weight_scale_.state()));
                SA_TRY_ASSIGN(const std::vector<double> values, read_reals(*source));
                SA_TRY(write_reals(
                    *scales, channel_scales(values,
                                            static_cast<std::size_t>(scales->num_elements),
                                            trailing_channels_, q_max)));
                if (options_.activation_bits == 0)
                    return Status();

                double scale = 0.0;
                double offset = 0.0;
                if (options_.symmetric_activations)
                {
                    scale = std::max(std::abs(low), std::abs(high)) /
                            signed_grid(options_.activation_bits).q_max;
                    scale = std::max(scale, K_SCALE_FLOOR);
                }
                else
                {
                    const double bottom = std::min(low, 0.0);
                    scale = (std::max(high, 0.0) - bottom) /
                            unsigned_grid(options_.activation_bits).q_max;
                    scale = std::max(scale, K_SCALE_FLOOR);
                    // Zero stays on the grid: the offset is a whole number of steps.
                    offset = std::nearbyint(bottom / scale) * scale;
                }

                SA_TRY_ASSIGN(SushiBLAS::Tensor* const step, state.tensor(input_scale_.state()));
                SA_TRY(write_reals(*step, std::vector<double>{scale}));
                if (options_.symmetric_activations)
                    return Status();

                SA_TRY_ASSIGN(SushiBLAS::Tensor* const shift,
                              state.tensor(input_offset_.state()));
                return write_reals(*shift, std::vector<double>{offset});
            });
        }

        Result<bool> FakeQuantAdapter::fitted(ModelState& state) const noexcept
        {
            return SushiAI::Detail::guard_value(
                SushiAI::Detail::SeamPhase::Allocate, [&]() -> Result<bool>
            {
                for (const Parameter* scale : {&weight_scale_, &input_scale_})
                {
                    if (!scale->declared())
                        continue;
                    SA_TRY_ASSIGN(SushiBLAS::Tensor* const tensor, state.tensor(scale->state()));
                    SA_TRY_ASSIGN(const std::vector<double> values, read_reals(*tensor));
                    if (std::find(values.begin(), values.end(), 0.0) != values.end())
                        return false;
                }

                return true;
            });
        }

        Status FakeQuantAdapter::merge_into(ModelState& state,
                                            Graph::StateID weight) const noexcept
        {
            return SushiAI::Detail::guard(SushiAI::Detail::SeamPhase::Allocate, [&]() -> Status
            {
                const Graph::FakeQuantGrid grid = signed_grid(options_.weight_bits);
                SA_TRY_ASSIGN(SushiBLAS::Tensor* const target, state.tensor(weight));
                SA_TRY_ASSIGN(SushiBLAS::Tensor* const scales,
                              state.tensor(weight_scale_.state()));
                SA_TRY_ASSIGN(std::vector<double> values, read_reals(*target));
                SA_TRY_ASSIGN(const std::vector<double> steps, read_reals(*scales));

                const std::size_t width = values.size() / steps.size();
                for (std::size_t i = 0; i < values.size(); ++i)
                {
                    const std::size_t at = trailing_channels_ ? i % steps.size() : i / width;
                    const double step = std::max(std::abs(steps[at]), K_SCALE_FLOOR);
                    const double q = std::min(
                        std::max(std::nearbyint(values[i] / step), double(grid.q_min)),
                        double(grid.q_max));
                    values[i] = q * step;
                }

                return write_reals(*target, values);
            });
        }

    } // namespace NN
} // namespace SushiAI
