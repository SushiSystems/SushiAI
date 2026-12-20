/**************************************************************************/
/* adopt.cpp                                                              */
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
 * @file adopt.cpp
 * @brief Implements ADOPT: its checks, its state and the scalars of each step.
 * @author Mustafa Garip
 */

#include <SushiAI/optim/adopt.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <SushiBLAS/random/random.hpp>
#include <SushiLog/text/text_format.hpp>
#include <SushiRuntime/core/span.hpp>

#include <SushiAI/allocation/allocation.hpp>
#include <SushiAI/device_kernels/optim_kernels.hpp>
#include <SushiAI/execution/execution.hpp>
#include <SushiAI/failure/check.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/ops/ops.hpp>
#include <SushiAI/optim/run_state.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiAI/optim/gradient_transform_registry.hpp>

#include "attribute_reader.hpp"

namespace SushiAI
{
    namespace Optim
    {
        namespace
        {
            /** @brief Names the layout of the tuple the update reads. */
            namespace Scalar = DeviceKernels::AdoptScalar;

            /** @brief The task name; proved below to be the OpID's own string. */
            constexpr const char* K_TASK_NAME = "sushiai.optim.adopt";
            static_assert(Ops::K_ADOPT_UPDATE.name == std::string_view(K_TASK_NAME),
                          "the fused update's task name must be the string its OpID hashes");

            /** @brief Holds the power the bound of the normalised gradient grows by. */
            constexpr double K_CLIP_EXPONENT = 0.25;
        } // namespace

        Status check_adopt_options(const AdoptOptions& options) noexcept
        {
            SA_FAIL_IF(!(options.beta1 >= 0.0 && options.beta1 < 1.0),
                       StatusCode::InvalidDescription,
                       "ADOPT beta1 must lie in [0, 1); got {}", options.beta1);
            SA_FAIL_IF(!(options.beta2 >= 0.0 && options.beta2 < 1.0),
                       StatusCode::InvalidDescription,
                       "ADOPT beta2 must lie in [0, 1); got {}", options.beta2);
            SA_FAIL_IF(!(options.eps > 0.0), StatusCode::InvalidDescription,
                       "ADOPT eps must be positive; got {}", options.eps);
            return Status();
        }

        double adopt_clip_bound(std::uint64_t steps_taken) noexcept
        {
            return std::pow(static_cast<double>(steps_taken), K_CLIP_EXPONENT);
        }

        Result<std::unique_ptr<Adopt>> Adopt::make(ExecutionBackend& backend,
                                                   std::vector<ParameterSlot> parameters,
                                                   AdoptOptions options,
                                                   std::vector<ParameterGroup> groups) noexcept
        {
            SushiBLAS::Engine& engine = backend.engine();
            SA_TRY(validate_slots(parameters));
            SA_TRY(check_adopt_options(options));
            SA_TRY_ASSIGN(std::vector<ParameterGroup> resolved,
                          resolve_parameter_groups(std::move(groups)));
            SA_TRY(check_slot_groups(parameters, resolved.size()));

            // One tuple of scalars per group, in group order.
            SA_TRY_ASSIGN(StepScalars scalars,
                          StepScalars::make(engine, Scalar::K_COUNT * resolved.size()));

            std::vector<Moments> moments;
            SA_TRY(Detail::guard(Detail::SeamPhase::Allocate, [&]() -> Status
            {
                moments.reserve(parameters.size());
                for (const ParameterSlot& slot : parameters)
                {
                    Moments entry;
                    SA_TRY_ASSIGN(entry.first, allocate_like(engine, slot.parameter));
                    SA_TRY_ASSIGN(entry.second, allocate_like(engine, slot.parameter));
                    moments.push_back(std::move(entry));
                }
                return Status();
            }));

            // Invariant: both moments start at zero, before the first step.
            SA_TRY(Detail::record_and_run(backend, [&](SushiBLAS::TaskRecorder& recorder)
            {
                SushiBLAS::RandomOps random(recorder, engine.rng());
                for (Moments& entry : moments)
                {
                    random.constant(entry.first, 0.0);
                    random.constant(entry.second, 0.0);
                }
                return Status();
            }));

            return Detail::guard_value(Detail::SeamPhase::Allocate, [&]()
            {
                return std::unique_ptr<Adopt>(new Adopt(backend, std::move(parameters),
                                                        std::move(resolved), options,
                                                        std::move(moments), std::move(scalars)));
            });
        }

        Adopt::Adopt(ExecutionBackend& backend, std::vector<ParameterSlot> parameters,
                     std::vector<ParameterGroup> groups, AdoptOptions options,
                     std::vector<Moments> moments, StepScalars scalars) noexcept
            : Optimizer(backend, std::move(parameters), std::move(groups)), options_(options),
              moments_(std::move(moments)), scalars_(std::move(scalars))
        {

        }

        void Adopt::append_state_tensors(std::vector<StateTensor>& tensors)
        {
            const std::vector<ParameterSlot>& parameters = slots();
            tensors.reserve(tensors.size() + 2 * parameters.size());
            for (std::size_t i = 0; i < parameters.size(); ++i)
            {
                tensors.push_back(
                    StateTensor{parameters[i].name + std::string(K_FIRST_MOMENT_ROLE),
                                moments_[i].first});
                tensors.push_back(
                    StateTensor{parameters[i].name + std::string(K_SECOND_MOMENT_ROLE),
                                moments_[i].second});
            }
        }

        void Adopt::write_step_scalars()
        {
            // A skipped step does not count, so the step that measures is the first applied.
            const std::uint64_t taken = step_count();

            std::array<float, Scalar::K_COUNT> values{};
            values[Scalar::K_BETA1] = static_cast<float>(options_.beta1);
            values[Scalar::K_ONE_MINUS_BETA1] = static_cast<float>(1.0 - options_.beta1);
            values[Scalar::K_BETA2] = static_cast<float>(options_.beta2);
            values[Scalar::K_ONE_MINUS_BETA2] = static_cast<float>(1.0 - options_.beta2);
            values[Scalar::K_EPSILON] = static_cast<float>(options_.eps);
            values[Scalar::K_CLIP] = static_cast<float>(adopt_clip_bound(taken));
            values[Scalar::K_FIRST_STEP] = taken == 0 ? 1.0f : 0.0f;
            values[Scalar::K_INVERSE_LOSS_SCALE] = inverse_loss_scale();

            // A group changes the step size and the decay of its tuple and nothing else.
            for (std::size_t group = 0; group < groups().size(); ++group)
            {
                const double rate = group_learning_rate(group);
                const double decay = group_weight_decay(group, options_.weight_decay);
                values[Scalar::K_DECAY_FACTOR] = static_cast<float>(1.0 - rate * decay);
                values[Scalar::K_NEG_LEARNING_RATE] = -static_cast<float>(rate);
                scalars_.write_at(group * Scalar::K_COUNT,
                                  SushiRuntime::span<const float>(values.data(), values.size()));
            }
        }

        std::size_t Adopt::record_update(SushiBLAS::TaskRecorder& recorder)
        {
            const float* const scalars = scalars_.device_pointer();

            // Null without a loss scaler, and then no update declares a read of the count.
            const SushiBLAS::Tensor* const overflow = step_overflow();

            // Null without a clip, and then no update declares a read of the factor.
            const SushiBLAS::Tensor* const clip = clip_scale();

            for (std::size_t i = 0; i < slots().size(); ++i)
            {
                ParameterSlot& slot = slots()[i];
                DeviceKernels::record_adopt_fused_slot(
                    recorder, slot.parameter, slot.gradient, moments_[i].first,
                    moments_[i].second, scalars + slot.group_id * Scalar::K_COUNT, overflow,
                    clip, slot_decays(slot, options_.decay_all), K_TASK_NAME,
                    Ops::K_ADOPT_UPDATE.id);
            }
            return slots().size();
        }

        Result<std::unique_ptr<Optimizer>> make_adopt(ExecutionBackend& backend,
                                                      std::vector<ParameterSlot> parameters,
                                                      const Config::Value& attributes,
                                                      std::string_view context,
                                                      std::vector<ParameterGroup> groups) noexcept
        {
            static constexpr std::string_view keys[] = {
                "learning_rate", "beta1", "beta2", "eps", "weight_decay",
                K_DECAY_ALL_KEY, K_GRADIENT_TRANSFORMS_KEY, K_CLIP_NORM_KEY,
            };

            SA_TRY(attributes.reject_unknown_keys(context, as_span(keys)));

            const std::string prefix(context);
            AdoptOptions options;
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
            SA_TRY(check_learning_rate(prefix, options.learning_rate));

            SA_TRY_ASSIGN(std::unique_ptr<Adopt> made,
                          Adopt::make(backend, std::move(parameters), options,
                                      std::move(groups)));
            SA_TRY(apply_gradient_keys(backend, *made, attributes, prefix));

            std::unique_ptr<Optimizer> base = std::move(made);
            return std::move(base);
        }
    } // namespace Optim
} // namespace SushiAI
