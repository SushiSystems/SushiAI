/**************************************************************************/
/* gradient_accumulator.cpp                                               */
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
 * @file gradient_accumulator.cpp
 * @brief Implements GradientAccumulator.
 * @author Mustafa Garip
 */

#include <SushiAI/optim/gradient_accumulator.hpp>

#include <string_view>
#include <utility>
#include <SushiBLAS/blas/blas.hpp>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiAI/allocation/allocation.hpp>
#include <SushiAI/device_kernels/optim_kernels.hpp>
#include <SushiAI/execution/execution.hpp>
#include <SushiAI/failure/check.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/ops/ops.hpp>
#include <SushiAI/seam/seam.hpp>

#include "record_initial_values.hpp"
#include "scalar_view.hpp"

namespace SushiAI
{
    namespace Optim
    {
        namespace
        {

            /** @brief Names the task that writes a mean and zeroes its sum. */
            constexpr const char* K_RELEASE_TASK = "sushiai.optim.step_release";
            static_assert(Ops::K_STEP_RELEASE.name == std::string_view(K_RELEASE_TASK),
                          "the release task's name must be the string its OpID hashes");

            /**
             * @brief Allocates a sum for each of @p slots and copies the gradient handles.
             * @return The gradients and the sums in slot order, or an allocation's failure.
             */
            [[nodiscard]] Status allocate_sums(SushiBLAS::Engine& engine,
                                               SushiRuntime::span<const ParameterSlot> slots,
                                               std::vector<SushiBLAS::Tensor>& gradients,
                                               std::vector<SushiBLAS::Tensor>& sums)
            {
                return Detail::guard(Detail::SeamPhase::Allocate, [&]() -> Status
                {
                    gradients.reserve(slots.size());
                    sums.reserve(slots.size());
                    for (const ParameterSlot& slot : slots)
                    {
                        SA_TRY_ASSIGN(SushiBLAS::Tensor sum, allocate_like(engine, slot.gradient));
                        gradients.push_back(slot.gradient);
                        sums.push_back(std::move(sum));
                    }
                    return Status();
                });
            }
        } // namespace

        Result<std::unique_ptr<GradientAccumulator>> GradientAccumulator::make(
            ExecutionBackend& backend, SushiRuntime::span<const ParameterSlot> slots,
            GradientReduction reduction) noexcept
        {
            SA_FAIL_IF(slots.empty(), StatusCode::InvalidDescription,
                       "A gradient accumulator needs at least one parameter to sum the "
                       "gradient of");
            SA_TRY(validate_slots(slots));

            SushiBLAS::Engine& engine = backend.engine();
            std::vector<SushiBLAS::Tensor> gradients;
            std::vector<SushiBLAS::Tensor> sums;
            SA_TRY(allocate_sums(engine, slots, gradients, sums));
            SA_TRY_ASSIGN(StepScalars factor, StepScalars::make(engine, 1));

            // A sum starts at zero, so the first replay after a release writes its gradient.
            SA_TRY(record_initial_values(backend, [&](auto& fill, SushiBLAS::TaskRecorder&)
            {
                for (SushiBLAS::Tensor& sum : sums)
                    fill(sum, 0.0);
            }));

            return Detail::guard_value(Detail::SeamPhase::Allocate, [&]()
            {
                return std::unique_ptr<GradientAccumulator>(new GradientAccumulator(
                    std::move(gradients), std::move(sums), std::move(factor), reduction));
            });
        }

        GradientAccumulator::GradientAccumulator(std::vector<SushiBLAS::Tensor> gradients,
                                                 std::vector<SushiBLAS::Tensor> sums,
                                                 StepScalars factor,
                                                 GradientReduction reduction) noexcept
            : gradients_(std::move(gradients)), sums_(std::move(sums)),
              factor_(std::move(factor)), reduction_(reduction), summing_(*this),
              releasing_(*this)
        {

        }

        Result<std::unique_ptr<Graph::StepRecorder>> GradientAccumulator::make_summing() noexcept
        {
            return Detail::guard_value(Detail::SeamPhase::Allocate, [this]()
            {
                return std::unique_ptr<Graph::StepRecorder>(new Summing(*this));
            });
        }

        Result<std::size_t> GradientAccumulator::Summing::record_into_step(
            const Graph::StepRecording& recording)
        {
            GradientAccumulator& owner = *owner_;
            SA_FATAL_IF(recorded_,
                        "This summing recorder is already recorded into a step; a second step "
                        "needs a recorder of make_summing()");
            recorded_ = true;

            return Detail::guard_value(Detail::SeamPhase::Record, [&]()
            {
                // The factor is the constant 1, so the recorded task holds at every replay.
                SushiBLAS::BLASOps blas(recording.tasks());
                for (std::size_t i = 0; i < owner.gradients_.size(); ++i)
                    blas.axpy(1.0f, owner.gradients_[i], owner.sums_[i]);

                return owner.gradients_.size();
            });
        }

        void GradientAccumulator::Summing::after_replay()
        {
            ++owner_->pending_;
        }

        Result<std::size_t> GradientAccumulator::Releasing::record_into_step(
            const Graph::StepRecording& recording)
        {
            GradientAccumulator& owner = *owner_;
            SA_FATAL_IF(owner.is_releasing_recorded_,
                        "The release of this gradient accumulator is already recorded into a "
                        "step; a second step would release sums the first has zeroed");
            owner.is_releasing_recorded_ = true;

            return Detail::guard_value(Detail::SeamPhase::Record, [&]()
            {
                // The kernel reads the factor at execution, so a replay sees the last write.
                const DeviceKernels::StepScalarView factor = view_of(owner.factor_);
                SushiBLAS::TaskRecorder& recorder = recording.tasks();
                for (std::size_t i = 0; i < owner.gradients_.size(); ++i)
                    DeviceKernels::record_release_mean(recorder, owner.gradients_[i],
                                                       owner.sums_[i], factor,
                                                       K_RELEASE_TASK, Ops::K_STEP_RELEASE.id);
                return owner.gradients_.size();
            });
        }

        void GradientAccumulator::Releasing::before_replay()
        {
            SA_FATAL_IF(owner_->pending_ == 0,
                        "A gradient accumulator releases the replays it has summed, and none "
                        "has run since the last release");

            const double factor = owner_->reduction_ == GradientReduction::Sum
                                      ? 1.0
                                      : 1.0 / static_cast<double>(owner_->pending_);
            owner_->factor_.write(SushiRuntime::span<const double>(&factor, 1));
        }

        void GradientAccumulator::Releasing::after_replay()
        {
            owner_->pending_ = 0;
        }
    } // namespace Optim
} // namespace SushiAI
