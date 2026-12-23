/**************************************************************************/
/* lamb.cpp                                                               */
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
 * @file lamb.cpp
 * @brief Implements the LAMB optimizer, which scales each slot's Adam step by a trust ratio.
 * @author Mustafa Garip
 */

#include <SushiAI/optim/lamb.hpp>

#include <array>
#include <cmath>
#include <limits>
#include <string>
#include <utility>
#include <SushiBLAS/reductions/reductions.hpp>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/allocation/allocation.hpp>
#include <SushiAI/device_kernels/optim_kernels.hpp>
#include <SushiAI/execution/execution.hpp>
#include <SushiAI/execution/execution_backend.hpp>
#include <SushiAI/ops/ops.hpp>
#include <SushiAI/optim/gradient_transform_registry.hpp>
#include <SushiAI/optim/run_state.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiAI/shape/shape.hpp>

#include "attribute_reader.hpp"
#include "record_initial_values.hpp"

namespace SushiAI
{
    namespace Optim
    {
        namespace
        {
            /** @brief Names the layout of the tuple the kernels read. */
            namespace Scalar = DeviceKernels::LambScalar;

            /** @brief The task name of the direction; the OpID's own string. */
            constexpr const char* K_DIRECTION_TASK = "sushiai.optim.lamb_direction";

            /** @brief The task name of the trust ratio; the OpID's own string. */
            constexpr const char* K_RATIO_TASK = "sushiai.optim.lamb_ratio";

            /** @brief The task name of the step; the OpID's own string. */
            constexpr const char* K_APPLY_TASK = "sushiai.optim.lamb_apply";

            static_assert(Ops::K_LAMB_DIRECTION.name == std::string_view(K_DIRECTION_TASK) &&
                              Ops::K_LAMB_RATIO.name == std::string_view(K_RATIO_TASK) &&
                              Ops::K_LAMB_APPLY.name == std::string_view(K_APPLY_TASK),
                          "each task name must be the string its OpID hashes");
        } // namespace

        Status check_lamb_options(const LambOptions& options) noexcept
        {
            SA_FAIL_IF(!(options.beta1 >= 0.0 && options.beta1 < 1.0),
                       StatusCode::InvalidDescription,
                       "LAMB beta1 must lie in [0, 1); got {}", options.beta1);
            SA_FAIL_IF(!(options.beta2 >= 0.0 && options.beta2 < 1.0),
                       StatusCode::InvalidDescription,
                       "LAMB beta2 must lie in [0, 1); got {}", options.beta2);
            SA_FAIL_IF(!(options.eps > 0.0), StatusCode::InvalidDescription,
                       "LAMB eps must be positive; got {}", options.eps);
            SA_FAIL_IF(!(options.weight_norm_floor >= 0.0), StatusCode::InvalidDescription,
                       "LAMB weight_norm_floor must not be negative; got {}",
                       options.weight_norm_floor);
            SA_FAIL_IF(options.weight_norm_ceiling &&
                           !(*options.weight_norm_ceiling >= options.weight_norm_floor),
                       StatusCode::InvalidDescription,
                       "LAMB weight_norm_ceiling {} is below weight_norm_floor {}",
                       *options.weight_norm_ceiling, options.weight_norm_floor);
            return Status();
        }

        Result<std::unique_ptr<Lamb>> Lamb::make(ExecutionBackend& backend,
                                                 std::vector<ParameterSlot> parameters,
                                                 LambOptions options,
                                                 std::vector<ParameterGroup> groups) noexcept
        {
            SushiBLAS::Engine& engine = backend.engine();
            SA_TRY(validate_slots(parameters));
            SA_TRY(check_lamb_options(options));
            SA_TRY_ASSIGN(std::vector<ParameterGroup> resolved,
                          resolve_parameter_groups(std::move(groups)));
            SA_TRY(check_slot_groups(parameters, resolved.size()));
            // One tuple of scalars per group, in group order.
            SA_TRY_ASSIGN(StepScalars scalars,
                          StepScalars::make(engine, Scalar::K_COUNT * resolved.size()));
            std::vector<State> state;
            SA_TRY(Detail::guard(Detail::SeamPhase::Allocate, [&]() -> Status
            {
                state.reserve(parameters.size());
                for (const ParameterSlot& slot : parameters)
                {
                    State entry;
                    SA_TRY_ASSIGN(entry.momentum, allocate_like(engine, slot.parameter));
                    SA_TRY_ASSIGN(entry.velocity, allocate_like(engine, slot.parameter));
                    SA_TRY_ASSIGN(entry.direction, allocate_like(engine, slot.parameter));
                    const DType dtype = slot.parameter.dtype;
                    SA_TRY_ASSIGN(entry.parameter_norm,
                                  allocate_tensor(engine, Shape{1}, dtype));
                    SA_TRY_ASSIGN(entry.direction_norm,
                                  allocate_tensor(engine, Shape{1}, dtype));
                    SA_TRY_ASSIGN(entry.ratio, allocate_tensor(engine, Shape{1}, dtype));
                    state.push_back(std::move(entry));
                }

                return Status();
            }));
            // Invariant: both moments start at zero, before the first step.
            SA_TRY(record_initial_values(backend, [&](auto& fill, SushiBLAS::TaskRecorder&)
            {
                for (State& entry : state)
                {
                    fill(entry.momentum, 0.0);
                    fill(entry.velocity, 0.0);
                }
            }));
            return Detail::guard_value(Detail::SeamPhase::Allocate, [&]()
            {
                return std::unique_ptr<Lamb>(new Lamb(backend, std::move(parameters),
                                                      std::move(resolved), options,
                                                      std::move(state), std::move(scalars)));
            });
        }

        Lamb::Lamb(ExecutionBackend& backend, std::vector<ParameterSlot> parameters,
                   std::vector<ParameterGroup> groups, LambOptions options,
                   std::vector<State> state, StepScalars scalars) noexcept
            : Optimizer(backend, std::move(parameters), std::move(groups)), options_(options),
              state_(std::move(state)), scalars_(std::move(scalars))
        {
        }

        void Lamb::append_state_tensors(std::vector<StateTensor>& tensors)
        {
            const std::vector<ParameterSlot>& parameters = slots();
            tensors.reserve(tensors.size() + 2 * parameters.size());
            for (std::size_t i = 0; i < parameters.size(); ++i)
            {
                tensors.push_back(
                    StateTensor{parameters[i].name + std::string(K_FIRST_MOMENT_ROLE),
                                state_[i].momentum});
                tensors.push_back(
                    StateTensor{parameters[i].name + std::string(K_SECOND_MOMENT_ROLE),
                                state_[i].velocity});
            }
        }

        void Lamb::write_step_scalars()
        {
            const double t = static_cast<double>(step_count() + 1);
            std::array<float, Scalar::K_COUNT> values{};
            values[Scalar::K_BETA2] = static_cast<float>(options_.beta2);
            values[Scalar::K_ONE_MINUS_BETA2] = static_cast<float>(1.0 - options_.beta2);
            values[Scalar::K_INVERSE_BC2] =
                static_cast<float>(1.0 / (1.0 - std::pow(options_.beta2, t)));
            values[Scalar::K_EPSILON] = static_cast<float>(options_.eps);
            values[Scalar::K_INVERSE_LOSS_SCALE] = inverse_loss_scale();
            values[Scalar::K_NORM_FLOOR] = static_cast<float>(options_.weight_norm_floor);
            values[Scalar::K_NORM_CEILING] =
                options_.weight_norm_ceiling
                    ? static_cast<float>(*options_.weight_norm_ceiling)
                    : std::numeric_limits<float>::infinity();

            // A group changes the step size, decay and beta1 of its tuple and nothing else.
            for (std::size_t group = 0; group < groups().size(); ++group)
            {
                const double beta1 = group_momentum(group, options_.beta1);
                values[Scalar::K_BETA1] = static_cast<float>(beta1);
                values[Scalar::K_ONE_MINUS_BETA1] = static_cast<float>(1.0 - beta1);
                values[Scalar::K_INVERSE_BC1] =
                    static_cast<float>(1.0 / (1.0 - std::pow(beta1, t)));
                values[Scalar::K_WEIGHT_DECAY] =
                    static_cast<float>(group_weight_decay(group, options_.weight_decay));
                values[Scalar::K_NEG_LEARNING_RATE] =
                    -static_cast<float>(group_learning_rate(group));
                scalars_.write_at(group * Scalar::K_COUNT,
                                  SushiRuntime::span<const float>(values.data(), values.size()));
            }
        }

        std::size_t Lamb::record_update(SushiBLAS::TaskRecorder& recorder)
        {
            const float* const scalars = scalars_.device_pointer();
            // Null without a loss scaler, and then no update declares a read of the count.
            const SushiBLAS::Tensor* const overflow = step_overflow();
            // Null without a clip, and then no update declares a read of the factor.
            const SushiBLAS::Tensor* const clip = clip_scale();
            std::size_t recorded = 0;
            for (std::size_t i = 0; i < slots().size(); ++i)
            {
                ParameterSlot& slot = slots()[i];
                State& state = state_[i];
                const float* const group = scalars + slot.group_id * Scalar::K_COUNT;
                const bool decays = slot_decays(slot, options_.decay_all);
                DeviceKernels::record_lamb_direction(
                    recorder, slot.parameter, slot.gradient, state.momentum, state.velocity,
                    state.direction, group, overflow, clip, decays, K_DIRECTION_TASK,
                    Ops::K_LAMB_DIRECTION.id);
                ++recorded;
                if (decays)
                {
                    // Parallel reductions: a single work item never sums a whole weight.
                    SushiBLAS::ReductionOps reductions(recorder);
                    reductions.nrm2(slot.parameter, state.parameter_norm);
                    reductions.nrm2(state.direction, state.direction_norm);
                    DeviceKernels::record_lamb_ratio(recorder, state.ratio, state.parameter_norm,
                                                     state.direction_norm, group, K_RATIO_TASK,
                                                     Ops::K_LAMB_RATIO.id);
                    recorded += 3;
                }

                DeviceKernels::record_lamb_apply(recorder, slot.parameter, state.direction,
                                                 group, overflow,
                                                 decays ? &state.ratio : nullptr, K_APPLY_TASK,
                                                 Ops::K_LAMB_APPLY.id);
                ++recorded;
            }

            return recorded;
        }

        Result<std::unique_ptr<Optimizer>> make_lamb(ExecutionBackend& backend,
                                                     std::vector<ParameterSlot> parameters,
                                                     const Config::Value& attributes,
                                                     std::string_view context,
                                                     std::vector<ParameterGroup> groups) noexcept
        {
            static constexpr std::string_view keys[] = {
                "learning_rate", "beta1", "beta2", "eps", "weight_decay",
                "weight_norm_floor", "weight_norm_ceiling",
                K_DECAY_ALL_KEY, K_GRADIENT_TRANSFORMS_KEY, K_CLIP_NORM_KEY,
            };

            SA_TRY(attributes.reject_unknown_keys(context, keys));

            const std::string prefix(context);
            LambOptions options;
            const Config::SectionReader reader(attributes, prefix);
            SA_TRY(reader.read_optional("learning_rate", options.learning_rate));
            SA_TRY(reader.read_optional("beta1", options.beta1));
            SA_TRY(reader.read_optional("beta2", options.beta2));
            SA_TRY(reader.read_optional("eps", options.eps));
            SA_TRY(reader.read_optional("weight_decay", options.weight_decay));
            SA_TRY(reader.read_optional("weight_norm_floor", options.weight_norm_floor));
            if (attributes.has("weight_norm_ceiling"))
            {
                SA_TRY_ASSIGN(const double ceiling,
                              read_stated_real(attributes, "weight_norm_ceiling", prefix));
                options.weight_norm_ceiling = ceiling;
            }

            SA_TRY(reader.read_optional(K_DECAY_ALL_KEY, options.decay_all));
            SA_TRY(check_learning_rate(prefix, options.learning_rate));

            SA_TRY_ASSIGN(std::unique_ptr<Lamb> made,
                          Lamb::make(backend, std::move(parameters), options,
                                     std::move(groups)));
            SA_TRY(apply_gradient_keys(backend, *made, attributes, prefix));

            std::unique_ptr<Optimizer> base = std::move(made);
            return std::move(base);
        }
    } // namespace Optim
} // namespace SushiAI
