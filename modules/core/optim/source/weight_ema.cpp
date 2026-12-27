/**************************************************************************/
/* weight_ema.cpp                                                         */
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
 * @file weight_ema.cpp
 * @brief Implements WeightEMA, its options check and the share of an update.
 * @author Mustafa Garip
 */

#include <SushiAI/optim/weight_ema.hpp>

#include <cmath>
#include <unordered_set>
#include <utility>
#include <variant>

#include <SushiBLAS/blas/blas.hpp>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiLog/text/text_format.hpp>

#include <SushiAI/allocation/allocation.hpp>
#include <SushiAI/device_kernels/optim_kernels.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/execution/execution.hpp>
#include <SushiAI/failure/check.hpp>
#include <SushiAI/ops/ops.hpp>
#include <SushiAI/seam/seam.hpp>

#include "scalar_view.hpp"

namespace SushiAI
{
    namespace Optim
    {
        namespace
        {
            /** @brief Names the task that moves a shadow towards its tensor. */
            constexpr const char* K_TASK = "sushiai.optim.ema";
            static_assert(Ops::K_EMA_UPDATE.name == std::string_view(K_TASK),
                          "the average task's name must be the string its OpID hashes");

            /**
             * @brief Checks the names and the element types of @p slots.
             * @return InvalidDescription for no slot, a name held twice, the name the count
             *         is saved under, or a tensor that is not float32 or float64.
             */
            [[nodiscard]] Status check_slots(const std::vector<EMASlot>& slots)
            {
                SA_FAIL_IF(slots.empty(), StatusCode::InvalidDescription,
                           "A weight average needs at least one tensor to follow");

                std::unordered_set<std::string_view> names;
                for (const EMASlot& slot : slots)
                {
                    SA_FAIL_IF(!names.insert(slot.name).second, StatusCode::InvalidDescription,
                               "A weight average follows '{}' twice", slot.name);
                    SA_FAIL_IF(std::string(K_EMA_STATE_PREFIX) + slot.name == K_EMA_UPDATES_STATE,
                               StatusCode::InvalidDescription,
                               "A weight average cannot follow a tensor called '{}': its "
                               "record would take the name '{}' of the count of updates",
                               slot.name, K_EMA_UPDATES_STATE);
                    SA_FAIL_IF(!is_real_float(slot.source.dtype) ||
                                   slot.source.dtype == DType::Half,
                               StatusCode::InvalidDescription,
                               "'{}' is {}; a weight average follows float32 and float64 "
                               "tensors only",
                               slot.name, dtype_name(slot.source.dtype));
                }

                return Status();
            }

            /**
             * @brief Allocates a shadow for each of @p slots, under the slot's name.
             * @return Success, or the failure of an allocation.
             */
            [[nodiscard]] Status allocate_shadows(SushiBLAS::Engine& engine,
                                                  std::vector<EMASlot>& slots,
                                                  std::vector<SushiBLAS::Tensor>& sources,
                                                  std::vector<StateTensor>& shadows)
            {
                return Detail::guard(Detail::SeamPhase::Allocate, [&]() -> Status
                {
                    sources.reserve(slots.size());
                    shadows.reserve(slots.size());

                    for (EMASlot& slot : slots)
                    {
                        SA_TRY_ASSIGN(SushiBLAS::Tensor shadow,
                                      allocate_like(engine, slot.source));
                        sources.push_back(slot.source);
                        shadows.push_back(StateTensor{std::move(slot.name), std::move(shadow)});
                    }

                    return Status();
                });
            }

            /** @brief Runs the copy of each of @p sources into the shadow at its position. */
            [[nodiscard]] Status copy_into_shadows(ExecutionBackend& backend,
                                                   const std::vector<SushiBLAS::Tensor>& sources,
                                                   std::vector<StateTensor>& shadows)
            {
                return Detail::record_and_run(backend, [&](SushiBLAS::TaskRecorder& recorder)
                {
                    SushiBLAS::BLASOps blas(recorder);
                    for (std::size_t i = 0; i < sources.size(); ++i)
                        blas.copy(sources[i], shadows[i].tensor);
                    return Status();
                });
            }
        } // namespace

        Status check_ema_options(const EMAOptions& options) noexcept
        {
            SA_FAIL_IF(!(options.decay > 0.0 && options.decay < 1.0),
                       StatusCode::InvalidDescription,
                       "A weight average's 'decay' must lie in (0, 1), but it is {}",
                       options.decay);
            SA_FAIL_IF(!(std::isfinite(options.warmup_tau) && options.warmup_tau >= 0.0),
                       StatusCode::InvalidDescription,
                       "A weight average's 'warmup_tau' must be finite and at least 0, but "
                       "it is {}",
                       options.warmup_tau);
            SA_FAIL_IF(options.update_every == 0, StatusCode::InvalidDescription,
                       "A weight average's 'update_every' is 0; it averages every update "
                       "at 1");
            return Status();
        }

        double ema_weight_at(const EMAOptions& options, std::uint64_t followed) noexcept
        {
            const std::uint64_t update = followed + 1;

            if (options.swa_mode)
            {
                if (update <= options.swa_start_step)
                    return 0.0;

                const std::uint64_t since = update - options.swa_start_step;
                if (since % options.update_every != 0)
                    return 0.0;

                return 1.0 / static_cast<double>(since / options.update_every);
            }

            if (update % options.update_every != 0)
                return 0.0;

            const double averaged = static_cast<double>(update / options.update_every);
            const double decay =
                options.warmup_tau > 0.0
                    ? options.decay * (1.0 - std::exp(-averaged / options.warmup_tau))
                    : options.decay;

            return 1.0 - decay;
        }

        std::string describe_ema(const EMAOptions& options)
        {
            if (options.swa_mode)
                return SushiLog::format_text("uniform, after update {}, every {}",
                                             options.swa_start_step, options.update_every);

            return SushiLog::format_text("exponential, decay {}, every {}", options.decay,
                                         options.update_every);
        }

        Result<std::unique_ptr<WeightEMA>> WeightEMA::make(ExecutionBackend& backend,
                                                           std::vector<EMASlot> slots,
                                                           const EMAOptions& options,
                                                           const UpdateGate* gate) noexcept
        {
            SA_TRY(check_ema_options(options));
            SA_TRY(Detail::guard(Detail::SeamPhase::Allocate,
                                 [&]() { return check_slots(slots); }));

            SushiBLAS::Engine& engine = backend.engine();
            std::vector<SushiBLAS::Tensor> sources;
            std::vector<StateTensor> shadows;
            SA_TRY(allocate_shadows(engine, slots, sources, shadows));
            SA_TRY_ASSIGN(StepScalars share, StepScalars::make(engine, 1));

            // A shadow starts as its tensor, so an average with no warm-up starts at the weights.
            SA_TRY(copy_into_shadows(backend, sources, shadows));

            return Detail::guard_value(Detail::SeamPhase::Allocate, [&]()
            {
                return std::unique_ptr<WeightEMA>(new WeightEMA(
                    std::move(sources), std::move(shadows), std::move(share), options, gate));
            });
        }

        WeightEMA::WeightEMA(std::vector<SushiBLAS::Tensor> sources,
                             std::vector<StateTensor> shadows, StepScalars share,
                             const EMAOptions& options, const UpdateGate* gate) noexcept
            : sources_(std::move(sources)), shadows_(std::move(shadows)),
              share_(std::move(share)), options_(options), gate_(gate)
        {
        }

        Result<std::size_t> WeightEMA::record_into_step(const Graph::StepRecording& recording)
        {
            SA_FATAL_IF(is_recorded_,
                        "This weight average is already recorded into a step; a second step "
                        "would average each update twice");
            is_recorded_ = true;

            return Detail::guard_value(Detail::SeamPhase::Record, [&]()
            {
                SushiBLAS::TaskRecorder& recorder = recording.tasks();
                const SushiBLAS::Tensor* const overflow =
                    gate_ != nullptr ? &gate_->overflow() : nullptr;

                for (std::size_t i = 0; i < sources_.size(); ++i)
                    DeviceKernels::record_ema_slot(recorder, shadows_[i].tensor, sources_[i],
                                                   view_of(share_), overflow, K_TASK,
                                                   Ops::K_EMA_UPDATE.id);

                return sources_.size();
            });
        }

        Status WeightEMA::restart(ExecutionBackend& backend) noexcept
        {
            SA_FAIL_IF(is_exchanged_, StatusCode::InvalidDescription,
                       "This weight average is exchanged with the tensors it follows; "
                       "leave the evaluation before it restarts");
            SA_TRY(copy_into_shadows(backend, sources_, shadows_));
            followed_ = 0;
            return Status();
        }

        Status WeightEMA::enter_evaluation(ExecutionBackend& backend) noexcept
        {
            SA_FAIL_IF(is_exchanged_, StatusCode::InvalidDescription,
                       "The tensors this weight average follows are already exchanged with "
                       "their averages");
            return exchange(backend);
        }

        Status WeightEMA::leave_evaluation(ExecutionBackend& backend) noexcept
        {
            SA_FAIL_IF(!is_exchanged_, StatusCode::InvalidDescription,
                       "The tensors this weight average follows hold their own values; no "
                       "evaluation was entered");
            return exchange(backend);
        }

        Status WeightEMA::exchange(ExecutionBackend& backend) noexcept
        {
            SA_TRY(Detail::record_and_run(backend, [&](SushiBLAS::TaskRecorder& recorder)
            {
                SushiBLAS::BLASOps blas(recorder);
                for (std::size_t i = 0; i < sources_.size(); ++i)
                    blas.swap(sources_[i], shadows_[i].tensor);
                return Status();
            }));

            is_exchanged_ = !is_exchanged_;
            return Status();
        }

        void WeightEMA::before_replay()
        {
            SA_FATAL_IF(is_exchanged_,
                        "A step replays while its weights are exchanged with their average; "
                        "call WeightEMA::leave_evaluation() before the step runs");

            const double share = ema_weight_at(options_, followed_);
            share_.write(SushiRuntime::span<const double>(&share, 1));
        }

        void WeightEMA::after_replay()
        {
            if (gate_ != nullptr && gate_->last_step_skipped())
                return;

            ++followed_;
        }

        Status WeightEMA::append_run_state(RunState& state) noexcept
        {
            SA_FAIL_IF(is_exchanged_, StatusCode::InvalidDescription,
                       "This weight average is exchanged with the tensors it follows; "
                       "leave the evaluation before its run state is saved");

            return Detail::guard(Detail::SeamPhase::Allocate, [&]()
            {
                for (const StateTensor& shadow : shadows_)
                    state.tensors.push_back(
                        StateTensor{std::string(K_EMA_STATE_PREFIX) + shadow.name,
                                    shadow.tensor});

                state.scalars.push_back(
                    StateScalar{std::string(K_EMA_UPDATES_STATE), followed_});
                return Status();
            });
        }

        Status WeightEMA::restore_run_scalars(
            SushiRuntime::span<const StateScalar> scalars) noexcept
        {
            const StateScalar* const held = find_scalar(scalars, K_EMA_UPDATES_STATE);
            SA_FAIL_IF(held == nullptr, StatusCode::Incompatible,
                       "The run state does not hold '{}', the count of updates this weight "
                       "average has followed",
                       K_EMA_UPDATES_STATE);

            const std::uint64_t* const count = std::get_if<std::uint64_t>(&held->value);
            SA_FAIL_IF(count == nullptr, StatusCode::Incompatible,
                       "The run state holds '{}' as a real number, but it is a count",
                       K_EMA_UPDATES_STATE);

            followed_ = *count;
            return Status();
        }
    } // namespace Optim
} // namespace SushiAI
