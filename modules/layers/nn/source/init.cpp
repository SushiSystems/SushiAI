/**************************************************************************/
/* init.cpp                                                               */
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
 * @file init.cpp
 * @brief Implements neural network parameter initializers and gain calculations.
 * @author Mustafa Garip
 */

#include <SushiAI/nn/init.hpp>

#include <cmath>
#include <cstddef>
#include <string>
#include <SushiBLAS/random/random.hpp>
#include <SushiBLAS/engine/rng_stream.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiAI/execution/execution.hpp>
#include <SushiAI/nn/model_state.hpp>

namespace SushiAI
{
    namespace NN
    {
        double calculate_gain(Nonlinearity nonlinearity, double negative_slope) noexcept
        {
            switch (nonlinearity)
            {
                case Nonlinearity::Linear:    return 1.0;
                case Nonlinearity::Sigmoid:   return 1.0;
                case Nonlinearity::Tanh:      return 5.0 / 3.0;
                case Nonlinearity::ReLU:      return std::sqrt(2.0);
                case Nonlinearity::LeakyReLU:
                    return std::sqrt(2.0 / (1.0 + negative_slope * negative_slope));
            }
            return 1.0;
        }

        Status constant(SushiBLAS::RandomOps& random, SushiBLAS::Tensor& tensor, double value) noexcept
        {
            return SushiAI::Detail::guard(SushiAI::Detail::SeamPhase::Record, [&]() -> Status
            {
                random.constant(tensor, value);
                return Status();
            });
        }

        Status normal(SushiBLAS::RandomOps& random, SushiBLAS::Tensor& tensor, double deviation) noexcept
        {
            // The comparison is false for a NaN, which is refused with the other values.
            SA_FAIL_IF(!(deviation > 0.0) || !std::isfinite(deviation),
                       StatusCode::InvalidDescription,
                       "A normal initialisation needs a positive, finite deviation; got {}",
                       deviation);

            return SushiAI::Detail::guard(SushiAI::Detail::SeamPhase::Record, [&]() -> Status
            {
                random.normal(tensor, 0.0, deviation);
                return Status();
            });
        }

        Status kaiming_normal(SushiBLAS::RandomOps& random, SushiBLAS::Tensor& tensor,
                              int64_t fan_in, double gain) noexcept
        {
            SA_FAIL_IF(fan_in <= 0, StatusCode::InvalidDescription,
                       "Kaiming initialisation needs a positive fan-in; got {}", fan_in);

            const double deviation = gain / std::sqrt(static_cast<double>(fan_in));
            return SushiAI::Detail::guard(SushiAI::Detail::SeamPhase::Record, [&]() -> Status
            {
                random.normal(tensor, 0.0, deviation);
                return Status();
            });
        }

        Status kaiming_uniform(SushiBLAS::RandomOps& random, SushiBLAS::Tensor& tensor,
                               int64_t fan_in, double gain) noexcept
        {
            SA_FAIL_IF(fan_in <= 0, StatusCode::InvalidDescription,
                       "Kaiming initialisation needs a positive fan-in; got {}", fan_in);

            // Bound matches normal standard deviation: b = gain * sqrt(3 / fan_in).
            const double bound = gain * std::sqrt(3.0 / static_cast<double>(fan_in));
            return SushiAI::Detail::guard(SushiAI::Detail::SeamPhase::Record, [&]() -> Status
            {
                random.uniform(tensor, -bound, bound);
                return Status();
            });
        }

        Status xavier_normal(SushiBLAS::RandomOps& random, SushiBLAS::Tensor& tensor,
                             int64_t fan_in, int64_t fan_out, double gain) noexcept
        {
            SA_FAIL_IF(fan_in + fan_out <= 0, StatusCode::InvalidDescription,
                       "Xavier initialisation needs positive fans; got {} and {}", fan_in, fan_out);

            const double deviation =
                gain * std::sqrt(2.0 / static_cast<double>(fan_in + fan_out));
            return SushiAI::Detail::guard(SushiAI::Detail::SeamPhase::Record, [&]() -> Status
            {
                random.normal(tensor, 0.0, deviation);
                return Status();
            });
        }

        Status xavier_uniform(SushiBLAS::RandomOps& random, SushiBLAS::Tensor& tensor,
                              int64_t fan_in, int64_t fan_out, double gain) noexcept
        {
            SA_FAIL_IF(fan_in + fan_out <= 0, StatusCode::InvalidDescription,
                       "Xavier initialisation needs positive fans; got {} and {}", fan_in, fan_out);

            const double bound = gain * std::sqrt(6.0 / static_cast<double>(fan_in + fan_out));
            return SushiAI::Detail::guard(SushiAI::Detail::SeamPhase::Record, [&]() -> Status
            {
                random.uniform(tensor, -bound, bound);
                return Status();
            });
        }

        Status zeros(SushiBLAS::RandomOps& random, SushiBLAS::Tensor& tensor) noexcept
        {
            return constant(random, tensor, 0.0);
        }

        namespace
        {
            /** @brief The deviations a truncated normal fill keeps each draw within. */
            constexpr double K_TRUNCATION = 2.0;

            /** @brief Returns the factor @p policy shrinks the fill of @p init by. */
            double residual_factor(const ParameterInit& init, const InitPolicy& policy) noexcept
            {
                if (!init.residual_output || policy.residual_depth <= 0)
                    return 1.0;

                return 1.0 / std::sqrt(2.0 * static_cast<double>(policy.residual_depth));
            }

            /** @brief Reports whether @p entries hold a parameter that sets @p mark. */
            bool holds_mark(SushiRuntime::span<const StateEntry> entries,
                            bool ParameterInit::*mark) noexcept
            {
                for (const StateEntry& entry : entries)
                {
                    if (entry.init.*mark)
                        return true;
                }
                return false;
            }

            /** @brief Records the fill of a fan-scaled entry by the family of @p policy. */
            [[nodiscard]] Status fill_scaled(SushiBLAS::RandomOps& random,
                                             SushiBLAS::Tensor& tensor, const StateEntry& entry,
                                             const InitPolicy& policy, double residual) noexcept
            {
                const double gain =
                    residual * calculate_gain(policy.nonlinearity, policy.negative_slope);

                if (policy.family == InitFamily::TruncatedNormal)
                    return truncated_normal(random, tensor, policy.deviation * residual);

                if (policy.family == InitFamily::Orthogonal)
                {
                    // A depthwise kernel's channels are separate filters; one matrix would mix them
                    if (entry.layout == StateLayout::DepthwiseKernelLast)
                        return kaiming_normal(random, tensor, entry.fan_in, gain);
                    return orthogonal(random, tensor, gain);
                }

                if (policy.family == InitFamily::Kaiming)
                {
                    if (policy.uniform)
                        return kaiming_uniform(random, tensor, entry.fan_in, gain);
                    return kaiming_normal(random, tensor, entry.fan_in, gain);
                }

                if (policy.uniform)
                    return xavier_uniform(random, tensor, entry.fan_in, entry.fan_out, gain);
                return xavier_normal(random, tensor, entry.fan_in, entry.fan_out, gain);
            }

            /**
             * @brief Returns the index of the bias beside the weight at @p weight.
             * @return The index, or InvalidDescription when there is no such weight or bias.
             */
            [[nodiscard]] Result<std::size_t> find_head_bias(
                SushiRuntime::span<const StateEntry> entries, std::size_t weight) noexcept
            {
                SA_FAIL_IF(weight >= entries.size(), StatusCode::InvalidDescription,
                           "A head prior was asked for, but no layer draws a fan-scaled weight");

                const std::string& name = entries[weight].name;
                const std::size_t dot = name.rfind('.');
                const std::size_t stem = dot == std::string::npos ? 0 : dot + 1;

                return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate,
                                                    [&]() -> Result<std::size_t>
                {
                    const std::string bias = name.substr(0, stem) + "bias";
                    std::size_t found = 0;
                    while (found < entries.size() && entries[found].name != bias)
                        ++found;

                    SA_FAIL_IF(found == entries.size(), StatusCode::InvalidDescription,
                               "A head prior was asked for, but '{}' has no bias beside it", name);
                    return found;
                });
            }
        } // namespace

        Status truncated_normal(SushiBLAS::RandomOps& random, SushiBLAS::Tensor& tensor,
                                double deviation) noexcept
        {
            SA_FAIL_IF(!(deviation > 0.0) || !std::isfinite(deviation),
                       StatusCode::InvalidDescription,
                       "A truncated normal initialisation needs a positive, finite deviation; "
                       "got {}",
                       deviation);

            return SushiAI::Detail::guard(SushiAI::Detail::SeamPhase::Record, [&]() -> Status
            {
                random.truncated_normal(tensor, 0.0, deviation, -K_TRUNCATION, K_TRUNCATION);
                return Status();
            });
        }

        Status orthogonal(SushiBLAS::RandomOps& random, SushiBLAS::Tensor& tensor,
                          double gain) noexcept
        {
            SA_FAIL_IF(tensor.rank < 2, StatusCode::InvalidDescription,
                       "An orthogonal initialisation needs at least two extents; got rank {}",
                       tensor.rank);
            SA_FAIL_IF(!(gain > 0.0) || !std::isfinite(gain), StatusCode::InvalidDescription,
                       "An orthogonal initialisation needs a positive, finite gain; got {}", gain);

            return SushiAI::Detail::guard(SushiAI::Detail::SeamPhase::Record, [&]() -> Status
            {
                // The draw takes a matrix; the view shares the storage and binds it by value.
                const std::int64_t extents[2] = {tensor.shape[0],
                                                 tensor.num_elements / tensor.shape[0]};
                SushiBLAS::Tensor matrix(tensor.storage,
                                         SushiRuntime::span<const std::int64_t>(extents, 2),
                                         tensor.dtype, tensor.storage_offset, tensor.layout);
                random.orthogonal(matrix, gain);
                return Status();
            });
        }

        Result<double> prior_probability_bias(double prior) noexcept
        {
            SA_FAIL_IF(!(prior > 0.0) || !(prior < 1.0), StatusCode::InvalidDescription,
                       "A prior probability lies strictly between 0 and 1; got {}", prior);

            return -std::log((1.0 - prior) / prior);
        }

        namespace Detail
        {
            Status apply_initializer(SushiBLAS::RandomOps& random, SushiBLAS::Tensor& tensor,
                                     const StateEntry& entry, const InitPolicy& policy,
                                     bool is_final_layer)
            {
                const ParameterInit& init = entry.init;
                const double residual = residual_factor(init, policy);

                // A fill that the entry states is taken before the final-layer zeroing.
                switch (init.kind)
                {
                    case ParameterInit::Kind::Constant:
                        return constant(random, tensor,
                                        init.ends_residual_branch && policy.zero_residual_norm
                                            ? 0.0
                                            : init.constant);
                    case ParameterInit::Kind::Normal:
                        return normal(random, tensor, init.deviation * residual);
                    case ParameterInit::Kind::TruncatedNormal:
                        return truncated_normal(random, tensor, init.deviation * residual);
                    case ParameterInit::Kind::Orthogonal:
                        return orthogonal(random, tensor, init.gain * residual);
                    case ParameterInit::Kind::FanScaled:
                        break;
                }

                if (is_final_layer)
                    return zeros(random, tensor);

                return fill_scaled(random, tensor, entry, policy, residual);
            }
        }

        Status initialize(ExecutionBackend& backend, ModelState& state,
                          const InitPolicy& policy) noexcept
        {
            SA_FAIL_IF(policy.residual_depth < 0, StatusCode::InvalidDescription,
                       "A residual depth of {} is negative", policy.residual_depth);

            const SushiRuntime::span<const StateEntry> entries = state.entries();
            SA_FAIL_IF(policy.residual_depth > 0 &&
                           !holds_mark(entries, &ParameterInit::residual_output),
                       StatusCode::InvalidDescription,
                       "residual_depth is {}, but no parameter of the model is marked as a "
                       "residual projection, which model-file 'add' rows do not mark; build the "
                       "branches from the bottleneck, sppf or transformer_block rows, or leave "
                       "the key out",
                       policy.residual_depth);
            SA_FAIL_IF(policy.zero_residual_norm &&
                           !holds_mark(entries, &ParameterInit::ends_residual_branch),
                       StatusCode::InvalidDescription,
                       "zero_residual_norm is true, but no parameter of the model is marked as "
                       "ending a residual branch, which model-file 'add' rows do not mark; "
                       "build the branches from the bottleneck or sppf rows, or leave the key "
                       "out");

            // A stream of its own leaves the engine's stream, which dropout keys on, untouched.
            SushiBLAS::RNGStream stream;

            // The final weight is the last model entry drawn from its fans, never an adapter's.
            std::size_t final_weight = entries.size();
            for (std::size_t i = 0; i < entries.size(); ++i)
                if (entries[i].init.kind == ParameterInit::Kind::FanScaled && !entries[i].adapter)
                    final_weight = i;

            std::size_t head_bias = entries.size();
            double head_value = 0.0;
            if (policy.head_prior_probability != 0.0)
            {
                SA_TRY_ASSIGN(head_value, prior_probability_bias(policy.head_prior_probability));
                SA_TRY_ASSIGN(head_bias, find_head_bias(entries, final_weight));
            }

            return SushiAI::Detail::record_and_run(backend,
                                                   [&](SushiBLAS::TaskRecorder& recorder) -> Status
            {
                SushiBLAS::RandomOps random(recorder, stream);
                random.set_seed(policy.seed);

                for (std::size_t i = 0; i < entries.size(); ++i)
                {
                    SA_TRY_ASSIGN(SushiBLAS::Tensor* tensor, state.tensor(entries[i].state));
                    const bool is_final = policy.zero_final_layer && i == final_weight;
                    SA_TRY(i == head_bias
                               ? constant(random, *tensor, head_value)
                               : Detail::apply_initializer(random, *tensor, entries[i], policy,
                                                           is_final));
                }
                return Status();
            });
        }

    } // namespace NN
} // namespace SushiAI
