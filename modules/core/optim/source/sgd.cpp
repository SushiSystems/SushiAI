/**************************************************************************/
/* sgd.cpp                                                                */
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
 * @file sgd.cpp
 * @brief Implements stochastic gradient descent parameter updates with momentum.
 * @author Mustafa Garip
 */

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>
#include <SushiBLAS/blas/blas.hpp>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/allocation/allocation.hpp>
#include <SushiAI/device_kernels/optim_kernels.hpp>
#include <SushiAI/execution/execution.hpp>
#include <SushiAI/execution/execution_backend.hpp>
#include <SushiAI/failure/check.hpp>
#include <SushiAI/ops/ops.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/optim/sgd.hpp>
#include <SushiAI/optim/gradient_transform_registry.hpp>

#include "attribute_reader.hpp"
#include "record_initial_values.hpp"

namespace SushiAI
{
    namespace Optim
    {
        namespace
        {
            /** @brief Names the layout of the tuple the update reads. */
            namespace Scalar = DeviceKernels::SGDScalar;

            /** @brief The task name; proved below to be the OpID's own string. */
            constexpr const char* K_TASK_NAME = "sushiai.optim.sgd";

            static_assert(Ops::K_SGD_UPDATE.name == std::string_view(K_TASK_NAME),
                          "the fused update's task name must be the string its OpID hashes");
        }

        Result<std::unique_ptr<SGD>> SGD::make(ExecutionBackend& backend,
                                               std::vector<ParameterSlot> parameters,
                                               SGDOptions options,
                                               std::vector<ParameterGroup> groups) noexcept
        {
            SushiBLAS::Engine& engine = backend.engine();

            SA_TRY(validate_slots(parameters));

            SA_FAIL_IF(options.nesterov && options.momentum <= 0.0,
                       StatusCode::InvalidDescription,
                       "Nesterov momentum needs a positive momentum coefficient; got {}",
                       options.momentum);
            SA_FAIL_IF(options.nesterov && options.dampening != 0.0,
                       StatusCode::InvalidDescription,
                       "Nesterov momentum is undefined with dampening; got {}",
                       options.dampening);

            const bool has_momentum = options.momentum != 0.0;
            const bool separate = options.kernel == UpdateKernel::Separate;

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

                    // Allocate staging buffer for separate kernel launches.
                    if (separate)
                    {
                        SA_TRY_ASSIGN(entry.staged, allocate_like(engine, slot.parameter));
                    }
                    if (has_momentum)
                    {
                        SA_TRY_ASSIGN(entry.buffer, allocate_like(engine, slot.parameter));
                    }

                    state.push_back(std::move(entry));
                }
                return Status();
            }));

            // Invariant: every momentum starts at zero; a thawed slot takes no first-step copy.
            if (has_momentum)
            {
                SA_TRY(record_initial_values(backend,
                                             [&](auto& fill, SushiBLAS::TaskRecorder&)
                {
                    for (State& entry : state)
                        fill(entry.buffer, 0.0);
                }));
            }

            return Detail::guard_value(Detail::SeamPhase::Allocate, [&]()
            {
                return std::unique_ptr<SGD>(new SGD(backend, std::move(parameters),
                                                    std::move(resolved), options,
                                                    std::move(state), std::move(scalars),
                                                    has_momentum));
            });
        }

        SGD::SGD(ExecutionBackend& backend, std::vector<ParameterSlot> parameters,
                 std::vector<ParameterGroup> groups, SGDOptions options,
                 std::vector<State> state, StepScalars scalars, bool has_momentum) noexcept
            : Optimizer(backend, std::move(parameters), std::move(groups)), options_(options),
              state_(std::move(state)), scalars_(std::move(scalars)),
              has_momentum_(has_momentum)
        {
        }

        std::vector<std::string> sgd_state_names(const std::vector<std::string>& parameter_names,
                                                 const SGDOptions& options)
        {
            std::vector<std::string> names;
            if (options.momentum == 0.0)
                return names;

            names.reserve(parameter_names.size());
            for (const std::string& name : parameter_names)
                names.push_back(name + std::string(K_MOMENTUM_ROLE));

            return names;
        }

        void SGD::append_state_tensors(std::vector<StateTensor>& tensors)
        {
            const std::vector<ParameterSlot>& parameters = slots();
            std::vector<std::string> parameter_names;
            parameter_names.reserve(parameters.size());
            for (const ParameterSlot& slot : parameters)
                parameter_names.push_back(slot.name);

            std::vector<std::string> names = sgd_state_names(parameter_names, options_);
            tensors.reserve(tensors.size() + names.size());
            for (std::size_t i = 0; i < names.size(); ++i)
                tensors.push_back(StateTensor{std::move(names[i]), state_[i].buffer});
        }

        void SGD::write_step_scalars()
        {
            // Validate momentum buffer configuration is structural at initialization.
            SA_FATAL_IF(!has_momentum_ && options_.momentum != 0.0,
                        "SGD was constructed with momentum 0, so it has no momentum buffer; "
                        "setting momentum to {} afterwards cannot take effect. Construct the "
                        "optimizer with the momentum you intend to use.",
                        options_.momentum);
            SA_FATAL_IF(options_.nesterov && !has_momentum_,
                        "Nesterov momentum needs a momentum buffer, and this SGD was "
                        "constructed without one.");

            std::array<float, Scalar::K_COUNT> values{};
            values[Scalar::K_RETAINED] = static_cast<float>(1.0 - options_.dampening);
            values[Scalar::K_FIRST_STEP] = step_count() == 0 ? 1.0f : 0.0f;
            values[Scalar::K_NESTEROV] = options_.nesterov ? 1.0f : 0.0f;

            // Write inverse loss scale factor for exact gradient descaling.
            values[Scalar::K_INVERSE_LOSS_SCALE] = inverse_loss_scale();

            // A group changes the step size, decay and momentum of its tuple and nothing else.
            for (std::size_t group = 0; group < groups().size(); ++group)
            {
                values[Scalar::K_MOMENTUM] =
                    static_cast<float>(group_momentum(group, options_.momentum));
                values[Scalar::K_NEG_LEARNING_RATE] =
                    -static_cast<float>(group_learning_rate(group));
                values[Scalar::K_WEIGHT_DECAY] =
                    static_cast<float>(group_weight_decay(group, options_.weight_decay));

                scalars_.write_at(group * Scalar::K_COUNT,
                                  SushiRuntime::span<const float>(values.data(), values.size()));
            }
        }

        std::size_t SGD::record_update(SushiBLAS::TaskRecorder& recorder)
        {
            return options_.kernel == UpdateKernel::Fused ? record_fused(recorder)
                                                          : record_separate(recorder);
        }

        std::size_t SGD::record_fused(SushiBLAS::TaskRecorder& recorder)
        {
            const float* const scalars = scalars_.device_pointer();

            // Null without a loss scaler, and then no update declares a read of the count.
            const SushiBLAS::Tensor* const overflow = step_overflow();

            // Null without a clip, and then no update declares a read of the factor.
            const SushiBLAS::Tensor* const clip = clip_scale();

            for (std::size_t i = 0; i < slots().size(); ++i)
            {
                ParameterSlot& slot = slots()[i];
                const bool decays = slot_decays(slot, options_.decay_all);

                // The kernel reads the tuple of the slot's group.
                const float* const s = scalars + slot.group_id * Scalar::K_COUNT;

                if (has_momentum_)
                    DeviceKernels::record_sgd_fused_momentum(
                        recorder, slot.parameter, slot.gradient, state_[i].buffer, s, overflow,
                        clip, decays, K_TASK_NAME, Ops::K_SGD_UPDATE.id);
                else
                    DeviceKernels::record_sgd_fused_plain(
                        recorder, slot.parameter, slot.gradient, s, overflow, clip, decays,
                        K_TASK_NAME, Ops::K_SGD_UPDATE.id);
            }

            return slots().size();
        }

        std::size_t SGD::record_separate(SushiBLAS::TaskRecorder& recorder)
        {
            // Read scalar parameters from common device buffer for separate kernel launches.
            const float* const scalars = scalars_.device_pointer();

            SushiBLAS::BLASOps blas(recorder);

            std::size_t recorded = 0;

            for (std::size_t i = 0; i < slots().size(); ++i)
            {
                ParameterSlot& slot = slots()[i];
                State& state = state_[i];

                // The tuple of the slot's group, as the fused kernel reads it.
                const float* const s = scalars + slot.group_id * Scalar::K_COUNT;
                const float neg_learning_rate = s[Scalar::K_NEG_LEARNING_RATE];
                const float momentum = s[Scalar::K_MOMENTUM];
                const float decay = s[Scalar::K_WEIGHT_DECAY];
                const float retained = s[Scalar::K_RETAINED];
                const bool first = s[Scalar::K_FIRST_STEP] != 0.0f;
                const bool nesterov = s[Scalar::K_NESTEROV] != 0.0f;

                // Copy gradient into staging buffer to avoid modifying forward graph memory.
                blas.copy(slot.gradient, state.staged);
                ++recorded;

                if (decay != 0.0f && slot_decays(slot, options_.decay_all))
                {
                    blas.axpy(decay, slot.parameter, state.staged);
                    ++recorded;
                }

                if (has_momentum_)
                {
                    if (first)
                    {
                        // Initialize momentum buffer directly on first step to omit dampening.
                        blas.copy(state.staged, state.buffer);
                        ++recorded;
                    }
                    else
                    {
                        blas.scal(momentum, state.buffer);
                        blas.axpy(retained, state.staged, state.buffer);
                        recorded += 2;
                    }

                    if (nesterov)
                        blas.axpy(momentum, state.buffer, state.staged);
                    else
                        blas.copy(state.buffer, state.staged);
                    ++recorded;
                }

                blas.axpy(neg_learning_rate, state.staged, slot.parameter);
                ++recorded;
            }

            return recorded;
        }

        Result<std::unique_ptr<Optimizer>> make_sgd(ExecutionBackend& backend,
                                                    std::vector<ParameterSlot> parameters,
                                                    const Config::Value& attributes,
                                                    std::string_view context,
                                                    std::vector<ParameterGroup> groups) noexcept
        {
            static constexpr std::string_view keys[] = {
                "learning_rate", "momentum", "dampening", "weight_decay", "nesterov",
                K_DECAY_ALL_KEY, K_GRADIENT_TRANSFORMS_KEY, K_CLIP_NORM_KEY,
            };

            SA_TRY(attributes.reject_unknown_keys(context, keys));

            const std::string prefix(context);
            SGDOptions options;
            const Config::SectionReader reader(attributes, prefix);
            SA_TRY(reader.read_optional("learning_rate", options.learning_rate));
            SA_TRY(reader.read_optional("momentum", options.momentum));
            SA_TRY(reader.read_optional("dampening", options.dampening));
            SA_TRY(reader.read_optional("weight_decay", options.weight_decay));
            SA_TRY(reader.read_optional("nesterov", options.nesterov));
            SA_TRY(reader.read_optional(K_DECAY_ALL_KEY, options.decay_all));
            SA_TRY(check_learning_rate(prefix, options.learning_rate));

            SA_TRY_ASSIGN(std::unique_ptr<SGD> made,
                          SGD::make(backend, std::move(parameters), options,
                                    std::move(groups)));
            SA_TRY(apply_gradient_keys(backend, *made, attributes, prefix));

            std::unique_ptr<Optimizer> base = std::move(made);
            return std::move(base);
        }
    } // namespace Optim
} // namespace SushiAI
