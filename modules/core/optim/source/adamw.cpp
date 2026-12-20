/**************************************************************************/
/* adamw.cpp                                                              */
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
 * @file adamw.cpp
 * @brief Implements AdamW parameter updates for fused and unfused kernels.
 * @author Mustafa Garip
 */

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string_view>
#include <type_traits>
#include <utility>
#include <SushiBLAS/blas/blas.hpp>
#include <SushiBLAS/elementwise/elementwise.hpp>
#include <SushiBLAS/random/random.hpp>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/allocation/allocation.hpp>
#include <SushiAI/device_kernels/optim_kernels.hpp>
#include <SushiAI/failure/check.hpp>
#include <SushiAI/ops/ops.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiAI/execution/execution.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/optim/adamw.hpp>
#include <SushiAI/optim/gradient_transform_registry.hpp>

#include "attribute_reader.hpp"

namespace SushiAI
{
    namespace Optim
    {
        namespace
        {
            /** @brief Names the layout of the tuple the update reads. */
            namespace Scalar = DeviceKernels::AdamWScalar;

            /**
             * @brief The task's human-readable name, in the form the seam wants.
             *
             * @c execute_zip_inplace takes a @c const @c char*, and the profiler
             * shows this string next to the row @c Ops::K_ADAMW_UPDATE's hash
             * selects. The assertion below makes it impossible for the two to
             * name different things.
             */
            constexpr const char* K_TASK_NAME = "sushiai.optim.adamw";

            static_assert(Ops::K_ADAMW_UPDATE.name == std::string_view(K_TASK_NAME),
                          "the fused update's task name must be the string its OpID hashes");
            static_assert(Scalar::K_ONE_MINUS_BETA1 == Scalar::K_BETA1 + 1,
                          "the agreement mask reads 1 - beta1 behind beta1");
        }

        Status check_adamw_options(const AdamWOptions& options) noexcept
        {
            SA_FAIL_IF(options.beta1 < 0.0 || options.beta1 >= 1.0,
                       StatusCode::InvalidDescription,
                       "AdamW beta1 must lie in [0, 1); got {}", options.beta1);
            SA_FAIL_IF(options.beta2 < 0.0 || options.beta2 >= 1.0,
                       StatusCode::InvalidDescription,
                       "AdamW beta2 must lie in [0, 1); got {}", options.beta2);
            SA_FAIL_IF(options.eps <= 0.0, StatusCode::InvalidDescription,
                       "AdamW eps must be positive; got {}", options.eps);
            SA_FAIL_IF(options.kernel == UpdateKernel::Separate
                           && (options.cautious || options.cautious_weight_decay),
                       StatusCode::InvalidDescription,
                       "The separate AdamW kernel spells the plain update; 'cautious' and "
                       "'cautious_weight_decay' need the fused kernel");
            return Status();
        }

        Result<std::unique_ptr<AdamW>> AdamW::make(ExecutionBackend& backend,
                                                   std::vector<ParameterSlot> parameters,
                                                   AdamWOptions options,
                                                   std::vector<ParameterGroup> groups) noexcept
        {
            SushiBLAS::Engine& engine = backend.engine();

            SA_TRY(validate_slots(parameters));

            SA_TRY(check_adamw_options(options));

            SA_TRY_ASSIGN(std::vector<ParameterGroup> resolved,
                          resolve_parameter_groups(std::move(groups)));
            SA_TRY(check_slot_groups(parameters, resolved.size()));

            // One tuple of scalars per group, in group order.
            SA_TRY_ASSIGN(StepScalars scalars,
                          StepScalars::make(engine, Scalar::K_COUNT * resolved.size()));

            const bool separate = options.kernel == UpdateKernel::Separate;

            std::vector<State> state;
            SA_TRY(Detail::guard(Detail::SeamPhase::Allocate, [&]() -> Status
            {
                state.reserve(parameters.size());
                for (const ParameterSlot& slot : parameters)
                {
                    State entry;
                    SA_TRY_ASSIGN(entry.first, allocate_like(engine, slot.parameter));
                    SA_TRY_ASSIGN(entry.second, allocate_like(engine, slot.parameter));

                    // Scratch buffers are allocated only when separate kernels execute.
                    if (separate)
                    {
                        SA_TRY_ASSIGN(entry.denom, allocate_like(engine, slot.parameter));
                        SA_TRY_ASSIGN(entry.update, allocate_like(engine, slot.parameter));
                        SA_TRY_ASSIGN(entry.ones, allocate_like(engine, slot.parameter));
                    }

                    state.push_back(std::move(entry));
                }
                return Status();
            }));

            // Invariant: Moments and constant buffers are initialized eagerly before first step.
            SA_TRY(Detail::record_and_run(backend, [&](SushiBLAS::TaskRecorder& recorder)
            {
                SushiBLAS::RandomOps random(recorder, engine.rng());
                for (State& entry : state)
                {
                    random.constant(entry.first, 0.0);
                    random.constant(entry.second, 0.0);
                    if (separate)
                    {
                        random.constant(entry.ones, 1.0);
                    }
                }
                return Status();
            }));

            // The masks exist only for an update that reads them.
            std::unique_ptr<AgreementMask> agreement;
            if (options.cautious)
            {
                SA_TRY_ASSIGN(agreement, AgreementMask::make(engine, parameters));
            }

            return Detail::guard_value(Detail::SeamPhase::Allocate, [&]()
            {
                return std::unique_ptr<AdamW>(new AdamW(backend, std::move(parameters),
                                                        std::move(resolved), options,
                                                        std::move(state), std::move(scalars),
                                                        std::move(agreement)));
            });
        }

        AdamW::AdamW(ExecutionBackend& backend, std::vector<ParameterSlot> parameters,
                     std::vector<ParameterGroup> groups, AdamWOptions options,
                     std::vector<State> state, StepScalars scalars,
                     std::unique_ptr<AgreementMask> agreement) noexcept
            : Optimizer(backend, std::move(parameters), std::move(groups)), options_(options),
              state_(std::move(state)), scalars_(std::move(scalars)),
              agreement_(std::move(agreement))
        {
        }

        void AdamW::append_state_tensors(std::vector<StateTensor>& tensors)
        {
            const std::vector<ParameterSlot>& parameters = slots();
            tensors.reserve(tensors.size() + 2 * parameters.size());
            for (std::size_t i = 0; i < parameters.size(); ++i)
            {
                tensors.push_back(
                    StateTensor{parameters[i].name + std::string(K_FIRST_MOMENT_ROLE),
                                state_[i].first});
                tensors.push_back(
                    StateTensor{parameters[i].name + std::string(K_SECOND_MOMENT_ROLE),
                                state_[i].second});
            }
        }

        void AdamW::write_step_scalars()
        {
            const double t = static_cast<double>(step_count() + 1);
            const double bias_correction1 = 1.0 - std::pow(options_.beta1, t);
            const double bias_correction2 = 1.0 - std::pow(options_.beta2, t);

            // Invariant: Floats match separate path precision for bit-identical comparison.
            std::array<float, Scalar::K_COUNT> values{};
            values[Scalar::K_BETA1] = static_cast<float>(options_.beta1);
            values[Scalar::K_ONE_MINUS_BETA1] = static_cast<float>(1.0 - options_.beta1);
            values[Scalar::K_BETA2] = static_cast<float>(options_.beta2);
            values[Scalar::K_ONE_MINUS_BETA2] = static_cast<float>(1.0 - options_.beta2);
            values[Scalar::K_INVERSE_BC2] = static_cast<float>(1.0 / bias_correction2);
            values[Scalar::K_EPSILON] = static_cast<float>(options_.eps);

            // Invariant: Inverse loss scale is an exact power of two or unit identity.
            values[Scalar::K_INVERSE_LOSS_SCALE] = inverse_loss_scale();

            // A group changes the step size and the decay of its tuple and nothing else.
            for (std::size_t group = 0; group < groups().size(); ++group)
            {
                const double rate = group_learning_rate(group);
                const double decay = group_weight_decay(group, options_.weight_decay);
                values[Scalar::K_DECAY_FACTOR] = static_cast<float>(1.0 - rate * decay);
                values[Scalar::K_STEP_SIZE] = static_cast<float>(-rate / bias_correction1);

                scalars_.write_at(group * Scalar::K_COUNT,
                                  SushiRuntime::span<const float>(values.data(), values.size()));
            }
        }

        Status check_moment_index(std::size_t index, std::size_t parameters) noexcept
        {
            SA_FAIL_IF(index >= parameters, StatusCode::InvalidDescription,
                       "This AdamW updates {} parameters; there is no moment {}", parameters,
                       index);
            return Status();
        }

        const SushiBLAS::Tensor& AdamW::first_moment(std::size_t index) const noexcept
        {
            const Status checked = check_moment_index(index, state_.size());
            SA_FATAL_IF(!checked.is_ok(), "{}", checked.message());
            return state_[index].first;
        }

        const SushiBLAS::Tensor& AdamW::second_moment(std::size_t index) const noexcept
        {
            const Status checked = check_moment_index(index, state_.size());
            SA_FATAL_IF(!checked.is_ok(), "{}", checked.message());
            return state_[index].second;
        }

        std::size_t AdamW::record_update(SushiBLAS::TaskRecorder& recorder)
        {
            if (options_.kernel == UpdateKernel::Separate)
                return record_separate(recorder);
            if (options_.cautious || options_.cautious_weight_decay)
                return record_cautious(recorder);
            return record_fused(recorder);
        }

        std::size_t AdamW::record_cautious(SushiBLAS::TaskRecorder& recorder)
        {
            const float* const scalars = scalars_.device_pointer();
            const SushiBLAS::Tensor* const overflow = step_overflow();
            const SushiBLAS::Tensor* const clip = clip_scale();

            std::size_t recorded = 0;
            for (std::size_t i = 0; i < slots().size(); ++i)
            {
                ParameterSlot& slot = slots()[i];
                State& state = state_[i];
                const float* const s = scalars + slot.group_id * Scalar::K_COUNT;

                DeviceKernels::AdamWCaution caution;
                caution.decay = options_.cautious_weight_decay;
                if (agreement_ != nullptr)
                {
                    AgreementOperands operands;
                    operands.gradient = &slot.gradient;
                    operands.momentum = &state.first;
                    operands.beta = s + Scalar::K_BETA1;
                    operands.inverse_loss_scale = s + Scalar::K_INVERSE_LOSS_SCALE;
                    operands.clip = clip;
                    caution.agreement = &agreement_->record(recorder, i, operands);
                    recorded += K_AGREEMENT_TASKS;
                }

                DeviceKernels::record_adamw_cautious_slot(
                    recorder, slot.parameter, slot.gradient, state.first, state.second, caution,
                    s, overflow, clip, slot_decays(slot, options_.decay_all), K_TASK_NAME,
                    Ops::K_ADAMW_UPDATE.id);
                ++recorded;
            }
            return recorded;
        }

        std::size_t AdamW::record_fused(SushiBLAS::TaskRecorder& recorder)
        {
            // Device pointer captures step scalars by reference across replays.
            const float* const s = scalars_.device_pointer();

            // Null without a loss scaler, and then no update declares a read of the count.
            const SushiBLAS::Tensor* const overflow = step_overflow();

            // Null without a clip, and then no update declares a read of the factor.
            const SushiBLAS::Tensor* const clip = clip_scale();

            for (std::size_t i = 0; i < slots().size(); ++i)
            {
                ParameterSlot& slot = slots()[i];
                State& state = state_[i];
                const bool decays = slot_decays(slot, options_.decay_all);

                // The kernel reads the tuple of the slot's group.
                DeviceKernels::record_adamw_fused_slot(
                    recorder, slot.parameter, slot.gradient, state.first, state.second,
                    s + slot.group_id * Scalar::K_COUNT, overflow, clip, decays, K_TASK_NAME,
                    Ops::K_ADAMW_UPDATE.id);
            }

            return slots().size();
        }

        std::size_t AdamW::record_separate(SushiBLAS::TaskRecorder& recorder)
        {
            SushiBLAS::BLASOps blas(recorder);
            SushiBLAS::ElementwiseOps elementwise(recorder);

            // Invariant: Separate reference path reads identical device scalar constants.
            const float* const scalars = scalars_.device_pointer();

            std::size_t recorded = 0;

            for (std::size_t i = 0; i < slots().size(); ++i)
            {
                ParameterSlot& slot = slots()[i];
                State& state = state_[i];

                // The tuple of the slot's group, as the fused kernel reads it.
                const float* const s = scalars + slot.group_id * Scalar::K_COUNT;
                const float decay_factor = s[Scalar::K_DECAY_FACTOR];
                const float beta1 = s[Scalar::K_BETA1];
                const float one_minus_beta1 = s[Scalar::K_ONE_MINUS_BETA1];
                const float beta2 = s[Scalar::K_BETA2];
                const float one_minus_beta2 = s[Scalar::K_ONE_MINUS_BETA2];
                const float inverse_correction2 = s[Scalar::K_INVERSE_BC2];
                const float eps = s[Scalar::K_EPSILON];
                const float step_size = s[Scalar::K_STEP_SIZE];

                // 1. Decoupled decay, on theta_{t-1}, before anything else.
                if (decay_factor != 1.0f && slot_decays(slot, options_.decay_all))
                {
                    blas.scal(decay_factor, slot.parameter);
                    ++recorded;
                }

                // 2. m <- beta1 * m + (1 - beta1) * g
                blas.scal(beta1, state.first);
                blas.axpy(one_minus_beta1, slot.gradient, state.first);

                // 3. v <- beta2 * v + (1 - beta2) * g^2, borrowing denom for g^2.
                elementwise.mul(slot.gradient, slot.gradient, state.denom);
                blas.scal(beta2, state.second);
                blas.axpy(one_minus_beta2, state.denom, state.second);

                // Invariant: Bias correction scales v before square root and epsilon addition.
                blas.copy(state.second, state.denom);
                blas.scal(inverse_correction2, state.denom);
                elementwise.sqrt(state.denom);
                blas.axpy(eps, state.ones, state.denom);

                // 5. theta <- theta - (lr / bc1) * m / denom
                elementwise.div(state.first, state.denom, state.update);
                blas.axpy(step_size, state.update, slot.parameter);

                recorded += 11;
            }

            return recorded;
        }

        Result<std::unique_ptr<Optimizer>> make_adamw(ExecutionBackend& backend,
                                                      std::vector<ParameterSlot> parameters,
                                                      const Config::Value& attributes,
                                                      std::string_view context,
                                                      std::vector<ParameterGroup> groups) noexcept
        {
            static constexpr std::string_view keys[] = {
                "learning_rate", "beta1", "beta2", "eps", "weight_decay",
                "cautious", "cautious_weight_decay",
                K_DECAY_ALL_KEY, K_GRADIENT_TRANSFORMS_KEY, K_CLIP_NORM_KEY,
            };

            SA_TRY(attributes.reject_unknown_keys(context, as_span(keys)));

            const std::string prefix(context);
            AdamWOptions options;
            SA_TRY_ASSIGN(options.learning_rate,
                          read_real_or(attributes, "learning_rate", prefix, options.learning_rate));
            SA_TRY_ASSIGN(options.beta1,
                          read_real_or(attributes, "beta1", prefix, options.beta1));
            SA_TRY_ASSIGN(options.beta2,
                          read_real_or(attributes, "beta2", prefix, options.beta2));
            SA_TRY_ASSIGN(options.eps,
                          read_real_or(attributes, "eps", prefix, options.eps));
            SA_TRY_ASSIGN(options.weight_decay,
                          read_real_or(attributes, "weight_decay", prefix, options.weight_decay));
            SA_TRY_ASSIGN(options.decay_all,
                          read_bool_or(attributes, K_DECAY_ALL_KEY, prefix, options.decay_all));
            SA_TRY_ASSIGN(options.cautious,
                          read_bool_or(attributes, "cautious", prefix, options.cautious));
            SA_TRY_ASSIGN(options.cautious_weight_decay,
                          read_bool_or(attributes, "cautious_weight_decay", prefix,
                                       options.cautious_weight_decay));
            SA_TRY(check_learning_rate(prefix, options.learning_rate));

            SA_TRY_ASSIGN(std::unique_ptr<AdamW> made,
                          AdamW::make(backend, std::move(parameters), options,
                                      std::move(groups)));
            SA_TRY(apply_gradient_keys(backend, *made, attributes, prefix));

            std::unique_ptr<Optimizer> base = std::move(made);
            return std::move(base);
        }
    } // namespace Optim
} // namespace SushiAI
