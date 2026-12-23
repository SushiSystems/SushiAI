/**************************************************************************/
/* optimizer.cpp                                                          */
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
 * @file optimizer.cpp
 * @brief Implements abstract base optimizer methods and parameter slot bindings.
 * @author Mustafa Garip
 */

#include <SushiAI/optim/optimizer.hpp>
#include <cmath>
#include <cstddef>
#include <memory>
#include <utility>
#include <variant>
#include <vector>
#include <SushiAI/allocation/allocation.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiAI/execution/execution.hpp>
#include <SushiAI/execution/execution_backend.hpp>
#include <SushiAI/optim/clip_by_global_norm.hpp>
#include <SushiRuntime/core/span.hpp>

namespace SushiAI
{
    namespace Optim
    {
        namespace
        {
            /**
             * @brief Lists the address of every slot's gradient, in slot order.
             * @param slots Slots whose gradients are listed; must outlive the list.
             * @return The addresses, or the failure of the allocation seam.
             */
            Result<std::vector<SushiBLAS::Tensor*>> list_gradients(
                std::vector<ParameterSlot>& slots)
            {
                return Detail::guard_value(Detail::SeamPhase::Allocate, [&]()
                {
                    std::vector<SushiBLAS::Tensor*> gradients;
                    gradients.reserve(slots.size());
                    for (ParameterSlot& slot : slots) gradients.push_back(&slot.gradient);
                    return gradients;
                });
            }
        }

        Status check_slot_groups(SushiRuntime::span<const ParameterSlot> slots,
                                 std::size_t group_count) noexcept
        {
            for (const ParameterSlot& slot : slots)
            {
                SA_FAIL_IF(slot.group_id >= group_count, StatusCode::InvalidDescription,
                           "Parameter '{}' names group {}, but the optimizer has {} group(s)",
                           slot.name, slot.group_id, group_count);
            }

            return Status();
        }

        Optimizer::Optimizer(ExecutionBackend& backend, std::vector<ParameterSlot> parameters,
                             std::vector<ParameterGroup> groups) noexcept
            : backend_(&backend), parameters_(std::move(parameters)), groups_(std::move(groups))
        {

        }

        double Optimizer::group_learning_rate(std::size_t group) const noexcept
        {
            const ParameterGroup& held = groups_[group];
            const double target = learning_rate() * held.lr_scale;
            const double progress = warmup_factor(held, step_count());

            // A finished warmup returns the target bit for bit.
            if (progress >= 1.0)
                return target;

            return held.warmup_initial_lr + (target - held.warmup_initial_lr) * progress;
        }

        double Optimizer::group_weight_decay(std::size_t group, double fallback) const noexcept
        {
            const ParameterGroup& held = groups_[group];
            return (held.override_decay ? held.weight_decay : fallback) * held.decay_scale;
        }

        double Optimizer::group_momentum(std::size_t group, double target) const noexcept
        {
            const ParameterGroup& held = groups_[group];
            const double progress = warmup_factor(held, step_count());
            if (!held.warmup_momentum || progress >= 1.0)
                return target;

            return *held.warmup_momentum + (target - *held.warmup_momentum) * progress;
        }

        bool Optimizer::slot_decays(const ParameterSlot& slot, bool decay_all) const noexcept
        {
            return decay_all || (slot.decays && groups_[slot.group_id].decays);
        }

        SushiBLAS::Engine& Optimizer::engine() const noexcept
        {
            return backend_->engine();
        }

        Status Optimizer::set_loss_scaler(LossScaler* scaler) noexcept
        {
            SA_FAIL_IF(scaler != nullptr && !is_replay_invariant(),
                       StatusCode::InvalidDescription,
                       "This optimizer records its update as separate operations, and a "
                       "skipped step has to be a branch taken inside one kernel. The separate "
                       "spelling has no branch to take: it would unscale the gradient "
                       "correctly and then apply the overflowed step anyway, converging on "
                       "whatever an infinity does to the moments. Use "
                       "Optim::UpdateKernel::Fused with loss scaling.");
            SA_FAIL_IF(scaler != nullptr && scaler->parameter_count() != parameters_.size(),
                       StatusCode::InvalidDescription,
                       "This loss scaler screens {} gradients but the optimizer updates {} "
                       "parameters; it screens the gradient of every slot of the optimizer, "
                       "so the two must be the same length",
                       scaler->parameter_count(), parameters_.size());

            scaler_ = scaler;
            return Status();
        }

        Status check_learning_rate(double rate) noexcept
        {
            // The comparison is false for a NaN, which is refused with the negative rates.
            SA_FAIL_IF(!(rate >= 0.0) || !std::isfinite(rate), StatusCode::InvalidDescription,
                       "A learning rate of {} is negative or not finite", rate);
            return Status();
        }

        void Optimizer::set_learning_rate(double rate) noexcept
        {
            const Status checked = check_learning_rate(rate);
            SA_FATAL_IF(!checked.is_ok(), "{}", checked.message());

            store_learning_rate(rate);
        }

        Result<RunState> Optimizer::run_state() noexcept
        {
            RunState state;
            SA_TRY(Detail::guard(Detail::SeamPhase::Allocate, [&]()
            {
                append_state_tensors(state.tensors);

                state.scalars.push_back(StateScalar{std::string(K_STEP_COUNT_STATE), step_});
                if (scaler_ != nullptr)
                {
                    state.scalars.push_back(
                        StateScalar{std::string(K_LOSS_SCALE_STATE), scaler_->scale()});
                    state.scalars.push_back(
                        StateScalar{std::string(K_LOSS_SCALE_GOOD_STEPS_STATE),
                                    scaler_->state().consecutive_good_steps()});
                }

                append_state_scalars(state.scalars);

                return Status();
            }));

            return std::move(state);
        }

        Status Optimizer::check_state_owner(std::string_view owner) const noexcept
        {
            return Optim::check_state_owner(owner, type_name());
        }

        Status Optimizer::restore_scalars(SushiRuntime::span<const StateScalar> scalars) noexcept
        {
            SA_TRY_ASSIGN(const RunState own, run_state());
            SA_TRY(check_scalar_list(
                SushiRuntime::span<const StateScalar>(own.scalars.data(), own.scalars.size()),
                scalars, type_name()));

            if (scaler_ != nullptr)
            {
                SA_TRY(scaler_->restore(
                    std::get<double>(find_scalar(scalars, K_LOSS_SCALE_STATE)->value),
                    std::get<std::uint64_t>(
                        find_scalar(scalars, K_LOSS_SCALE_GOOD_STEPS_STATE)->value)));
            }

            step_ = std::get<std::uint64_t>(find_scalar(scalars, K_STEP_COUNT_STATE)->value);
            restore_state_scalars(scalars);
            return Status();
        }

        Status Optimizer::append_run_state(RunState& state) noexcept
        {
            SA_TRY_ASSIGN(RunState own, run_state());
            return Detail::guard(Detail::SeamPhase::Allocate, [&]()
            {
                for (StateTensor& tensor : own.tensors)
                    state.tensors.push_back(std::move(tensor));

                for (StateScalar& scalar : own.scalars)
                    state.scalars.push_back(std::move(scalar));

                return Status();
            });
        }

        Status Optimizer::restore_run_scalars(
            SushiRuntime::span<const StateScalar> scalars) noexcept
        {
            SA_TRY_ASSIGN(const RunState own, run_state());
            std::vector<StateScalar> kept;
            SA_TRY(Detail::guard(Detail::SeamPhase::Allocate, [&]() -> Status
            {
                for (const StateScalar& scalar : own.scalars)
                {
                    const StateScalar* const held = find_scalar(scalars, scalar.name);
                    SA_FAIL_IF(held == nullptr, StatusCode::Incompatible,
                               "The run state does not hold '{}', which this '{}' optimizer "
                               "keeps",
                               scalar.name, type_name());
                    kept.push_back(*held);
                }

                return Status();
            }));
            return restore_scalars(
                SushiRuntime::span<const StateScalar>(kept.data(), kept.size()));
        }

        Status Optimizer::enable_gradient_clip(double max_norm) noexcept
        {
            SA_FATAL_IF(in_compiled_step_,
                        "This optimizer's update is already recorded into a compiled step; a "
                        "gradient clip adds tasks to that recording, so it is enabled first");
            SA_TRY(check_clip_kernel(is_replay_invariant()));
            SA_TRY_ASSIGN(std::unique_ptr<ClipByGlobalNorm> made,
                          ClipByGlobalNorm::make(
                              engine(),
                              SushiRuntime::span<const ParameterSlot>(parameters_.data(),
                                                                      parameters_.size()),
                              max_norm));

            GradientClip* const clip = &made->clip();
            SA_TRY(add_gradient_transform(std::move(made)));
            clip_ = clip;
            return Status();
        }

        Status Optimizer::add_gradient_transform(
            std::unique_ptr<GradientTransform> transform) noexcept
        {
            SA_FATAL_IF(in_compiled_step_,
                        "This optimizer's update is already recorded into a compiled step; a "
                        "gradient transform adds tasks to that recording, so it is added first");
            SA_FAIL_IF(transform == nullptr, StatusCode::InvalidDescription,
                       "An optimizer takes no null gradient transform");
            SA_FAIL_IF(update_scale_ != nullptr, StatusCode::InvalidDescription,
                       "'{}' scales the update inside its kernel, so it is the last gradient "
                       "transform; '{}' cannot follow it",
                       transforms_.at(transforms_.size() - 1).type_name(),
                       transform->type_name());

            const SushiBLAS::Tensor* const scale = transform->update_scale();
            if (scale != nullptr)
            {
                SA_TRY(check_clip_kernel(is_replay_invariant()));
            }

            SA_TRY(transforms_.add(std::move(transform)));
            update_scale_ = scale;
            return Status();
        }

        void Optimizer::set_clip_norm(double max_norm) noexcept
        {
            SA_FATAL_IF(clip_ == nullptr,
                        "This optimizer has no gradient clip; enable_gradient_clip() records "
                        "its tasks and must succeed before a norm is set");

            clip_->set_max_norm(max_norm);
        }

        const SushiBLAS::Tensor* Optimizer::clip_scale() const noexcept
        {
            return whole_ == nullptr ? update_scale_ : whole_->clip_scale();
        }

        float Optimizer::inverse_loss_scale() const noexcept
        {
            if (whole_ != nullptr)
                return whole_->inverse_loss_scale();

            return scaler_ == nullptr ? 1.0f : static_cast<float>(scaler_->inverse_scale());
        }

        const SushiBLAS::Tensor* Optimizer::step_overflow() const noexcept
        {
            if (whole_ != nullptr)
                return whole_->step_overflow();

            return scaler_ == nullptr ? nullptr : &scaler_->overflow();
        }

        Status Optimizer::attach_part(Optimizer& part) noexcept
        {
            SA_FAIL_IF(&part == this, StatusCode::InvalidDescription,
                       "A '{}' optimizer is no part of itself", type_name());
            SA_FAIL_IF(part.whole_ != nullptr || part.in_compiled_step_,
                       StatusCode::InvalidDescription,
                       "The '{}' optimizer is already a part of another optimizer or of a "
                       "compiled step",
                       part.type_name());
            SA_FAIL_IF(part.scaler_ != nullptr || part.transforms_.size() != 0,
                       StatusCode::InvalidDescription,
                       "The '{}' part has a loss scaler, a gradient transform or a clip of "
                       "its own; the optimizer it is a part of states them for every part",
                       part.type_name());
            SA_FAIL_IF(part.step_ != 0, StatusCode::InvalidDescription,
                       "The '{}' part has applied {} update(s) of its own; a part counts the "
                       "steps of the whole from the first one",
                       part.type_name(), part.step_);

            part.whole_ = this;

            return Status();
        }

        std::size_t Optimizer::record_part(Optimizer& part, SushiBLAS::TaskRecorder& recorder)
        {
            return part.record_update(recorder);
        }

        void Optimizer::write_part_scalars(Optimizer& part)
        {
            part.write_step_scalars();
        }

        void Optimizer::append_part_state(Optimizer& part, std::vector<StateTensor>& tensors)
        {
            part.append_state_tensors(tensors);
        }

        void Optimizer::commit_part(Optimizer& part) noexcept
        {
            part.commit_step();
        }

        void Optimizer::append_part_scalars(const Optimizer& part,
                                            std::vector<StateScalar>& scalars) const
        {
            part.append_state_scalars(scalars);
        }

        void Optimizer::restore_part_scalars(
            Optimizer& part, SushiRuntime::span<const StateScalar> scalars) noexcept
        {
            part.restore_state_scalars(scalars);
        }

        void Optimizer::before_replay()
        {
            if (scaler_ != nullptr) scaler_->before_replay();
            transforms_.before_replay(inverse_loss_scale());
            write_step_scalars();
        }

        void Optimizer::after_replay()
        {
            if (scaler_ != nullptr)
            {
                scaler_->after_replay();

                // Retain step counter without advancing when current step was skipped.
                if (scaler_->last_step_skipped()) return;
            }

            commit_step();
            advance();
        }

        Result<std::size_t> Optimizer::record_all(SushiBLAS::TaskRecorder& recorder)
        {
            // The screens read the gradients as the step wrote them, ahead of the transforms.
            std::size_t recorded = 0;

            if (scaler_ != nullptr)
            {
                SA_TRY_ASSIGN(const std::vector<SushiBLAS::Tensor*> gradients,
                              list_gradients(parameters_));
                SA_TRY_ASSIGN(const std::size_t screens,
                              scaler_->record_screens(recorder, gradients));
                recorded += screens;
            }

            SA_TRY_ASSIGN(const std::size_t transformed, transforms_.record(recorder));
            recorded += transformed;

            // record_update() may throw; this guard is the only place its exception is caught.
            SA_TRY_ASSIGN(const std::size_t updates,
                          Detail::guard_value(Detail::SeamPhase::Record,
                                              [&]() { return record_update(recorder); }));
            return recorded + updates;
        }

        Result<std::size_t> Optimizer::record_into_step(const Graph::StepRecording& recording)
        {
            // Mark step recording as owned by compiled step execution graph.
            in_compiled_step_ = true;
            return record_all(recording.tasks());
        }

        Status Optimizer::step() noexcept
        {
            SA_FATAL_IF(in_compiled_step_,
                        "This optimizer's update is already recorded into a compiled step, "
                        "which applies it on every replay. Calling step() as well would apply "
                        "it twice per batch - the loop would converge at double the learning "
                        "rate and report nothing wrong. Let the step drive it, or build the "
                        "trainer with OptimizerPlacement::PerStep.");

            // Execute three-phase update sequence matching compiled plan replay order.
            before_replay();
            SA_TRY(Detail::record_and_run(*backend_,
                                       [this](SushiBLAS::TaskRecorder& recorder) -> Status
            {
                SA_TRY(record_all(recorder));
                return Status();
            }));
            after_replay();
            return Status();
        }

        Result<SushiBLAS::Tensor> Optimizer::allocate_state(const SushiBLAS::Tensor& like) const
        {
            // Allocate distinct tensor storage matching target dtype and shape layout.
            return allocate_like(engine(), like);
        }

    } // namespace Optim
} // namespace SushiAI
