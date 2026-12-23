/**************************************************************************/
/* schedule_free_sgd.cpp                                                  */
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
 * @file schedule_free_sgd.cpp
 * @brief Implements ScheduleFreeSGD, whose averaged iterates replace a decaying rate.
 * @author Mustafa Garip
 */

#include <SushiAI/optim/schedule_free_sgd.hpp>

#include <array>
#include <cmath>
#include <string>
#include <utility>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/allocation/allocation.hpp>
#include <SushiAI/device_kernels/optim_kernels.hpp>
#include <SushiAI/execution/execution_backend.hpp>
#include <SushiAI/ops/ops.hpp>
#include <SushiAI/optim/gradient_transform_registry.hpp>
#include <SushiAI/seam/seam.hpp>

#include "attribute_reader.hpp"
#include "schedule_free_average.hpp"

namespace SushiAI
{
    namespace Optim
    {
        namespace
        {
            /** @brief Names the layout of the tuple the kernel reads. */
            namespace Scalar = DeviceKernels::ScheduleFreeScalar;

            /** @brief The task name of the update; the OpID's own string. */
            constexpr const char* K_TASK = "sushiai.optim.schedule_free_sgd";

            static_assert(Ops::K_SCHEDULE_FREE_SGD_UPDATE.name == std::string_view(K_TASK),
                          "the update's task name must be the string its OpID hashes");
        } // namespace

        Status check_schedule_free_sgd_options(const ScheduleFreeSGDOptions& options) noexcept
        {
            SA_FAIL_IF(!(options.momentum > 0.0 && options.momentum < 1.0),
                       StatusCode::InvalidDescription,
                       "Schedule-Free SGD momentum must lie in (0, 1); got {}",
                       options.momentum);
            return Status();
        }

        Result<std::unique_ptr<ScheduleFreeSGD>> ScheduleFreeSGD::make(
            ExecutionBackend& backend, std::vector<ParameterSlot> parameters,
            ScheduleFreeSGDOptions options, std::vector<ParameterGroup> groups) noexcept
        {
            SushiBLAS::Engine& engine = backend.engine();
            SA_TRY(validate_slots(parameters));
            SA_TRY(check_schedule_free_sgd_options(options));
            SA_TRY_ASSIGN(std::vector<ParameterGroup> resolved,
                          resolve_parameter_groups(std::move(groups)));
            SA_TRY(check_slot_groups(parameters, resolved.size()));
            // One tuple of scalars per group, in group order.
            SA_TRY_ASSIGN(StepScalars scalars,
                          StepScalars::make(engine, Scalar::K_COUNT * resolved.size()));
            SA_TRY_ASSIGN(std::unique_ptr<ScheduleFreeAverage> average,
                          ScheduleFreeAverage::make(backend, parameters, options.momentum));
            return Detail::guard_value(Detail::SeamPhase::Allocate, [&]()
            {
                return std::unique_ptr<ScheduleFreeSGD>(new ScheduleFreeSGD(
                    backend, std::move(parameters), std::move(resolved), options,
                    std::move(average), std::move(scalars)));
            });
        }

        ScheduleFreeSGD::ScheduleFreeSGD(ExecutionBackend& backend, std::vector<ParameterSlot> parameters,
                                         std::vector<ParameterGroup> groups, ScheduleFreeSGDOptions options,
                                         std::unique_ptr<ScheduleFreeAverage> average,
                                         StepScalars scalars) noexcept
            : Optimizer(backend, std::move(parameters), std::move(groups)), options_(options),
              average_(std::move(average)), scalars_(std::move(scalars))
        {
        }

        ScheduleFreeSGD::~ScheduleFreeSGD() = default;

        EvaluationWeights* ScheduleFreeSGD::evaluation_weights() noexcept
        {
            return average_.get();
        }

        void ScheduleFreeSGD::append_state_tensors(std::vector<StateTensor>& tensors)
        {
            average_->append_tensors(tensors);
        }

        void ScheduleFreeSGD::append_state_scalars(std::vector<StateScalar>& scalars) const
        {
            average_->append_scalars(scalars);
        }

        void ScheduleFreeSGD::restore_state_scalars(
            SushiRuntime::span<const StateScalar> scalars) noexcept
        {
            average_->restore_scalars(scalars);
        }

        void ScheduleFreeSGD::commit_step() noexcept
        {
            average_->commit();
        }

        void ScheduleFreeSGD::write_step_scalars()
        {
            std::array<float, Scalar::K_COUNT> values{};
            values[Scalar::K_BETA1] = static_cast<float>(options_.momentum);
            values[Scalar::K_INVERSE_LOSS_SCALE] = inverse_loss_scale();
            // The average follows the optimizer's rate, so a group's scale leaves c as it is.
            values[Scalar::K_AVERAGING] =
                static_cast<float>(average_->prepare(learning_rate()));

            for (std::size_t group = 0; group < groups().size(); ++group)
            {
                values[Scalar::K_WEIGHT_DECAY] =
                    static_cast<float>(group_weight_decay(group, options_.weight_decay));
                values[Scalar::K_LEARNING_RATE] =
                    static_cast<float>(group_learning_rate(group));
                scalars_.write_at(group * Scalar::K_COUNT,
                                  SushiRuntime::span<const float>(values.data(), values.size()));
            }
        }

        std::size_t ScheduleFreeSGD::record_update(SushiBLAS::TaskRecorder& recorder)
        {
            const float* const scalars = scalars_.device_pointer();
            // Null without a loss scaler and without a clip; then no update declares a read.
            const SushiBLAS::Tensor* const overflow = step_overflow();
            const SushiBLAS::Tensor* const clip = clip_scale();
            for (std::size_t i = 0; i < slots().size(); ++i)
            {
                ParameterSlot& slot = slots()[i];
                DeviceKernels::record_schedule_free_sgd_slot(
                    recorder, slot.parameter, slot.gradient, average_->offset(i),
                    scalars + slot.group_id * Scalar::K_COUNT, overflow, clip,
                    slot_decays(slot, options_.decay_all), K_TASK,
                    Ops::K_SCHEDULE_FREE_SGD_UPDATE.id);
            }

            return slots().size();
        }

        Result<std::unique_ptr<Optimizer>> make_schedule_free_sgd(ExecutionBackend& backend,
                                                                  std::vector<ParameterSlot> parameters,
                                                                  const Config::Value& attributes,
                                                                  std::string_view context,
                                                                  std::vector<ParameterGroup> groups) noexcept
        {
            static constexpr std::string_view keys[] = {
                "learning_rate", "momentum", "weight_decay",
                K_DECAY_ALL_KEY, K_GRADIENT_TRANSFORMS_KEY, K_CLIP_NORM_KEY,
            };

            SA_TRY(attributes.reject_unknown_keys(context, keys));

            const std::string prefix(context);
            ScheduleFreeSGDOptions options;
            const Config::SectionReader reader(attributes, prefix);
            SA_TRY(reader.read_optional("learning_rate", options.learning_rate));
            SA_TRY(reader.read_optional("momentum", options.momentum));
            SA_TRY(reader.read_optional("weight_decay", options.weight_decay));
            SA_TRY(reader.read_optional(K_DECAY_ALL_KEY, options.decay_all));
            SA_TRY(check_learning_rate(prefix, options.learning_rate));

            SA_TRY_ASSIGN(std::unique_ptr<ScheduleFreeSGD> made,
                          ScheduleFreeSGD::make(backend, std::move(parameters), options,
                                                std::move(groups)));
            SA_TRY(apply_gradient_keys(backend, *made, attributes, prefix));

            std::unique_ptr<Optimizer> base = std::move(made);
            return std::move(base);
        }
    } // namespace Optim
} // namespace SushiAI
