/**************************************************************************/
/* optimizer.hpp                                                          */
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
 * @file optimizer.hpp
 * @brief Declares abstract base optimizer class and common parameter slot types.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/graph/step_recorder.hpp>
#include <SushiAI/graph/step_recording.hpp>
#include <SushiAI/optim/gradient_clip.hpp>
#include <SushiAI/optim/gradient_transform_chain.hpp>
#include <SushiAI/optim/loss_scaler.hpp>
#include <SushiAI/optim/parameter_group.hpp>
#include <SushiAI/optim/parameter_slot.hpp>
#include <SushiAI/optim/run_state.hpp>
#include <SushiAI/optim/run_state_keeper.hpp>
#include <SushiAI/shape/shape.hpp>

namespace SushiAI
{
    class ExecutionBackend;

    namespace Optim
    {
        class EvaluationWeights;

        /**
         * @enum UpdateKernel
         * @brief How an optimizer spells its per-parameter update on the device.
         */
        enum class UpdateKernel : std::uint8_t
        {
            /**
             * @brief One fused kernel per parameter; the default.
             *
             * Every temporary stays in a register, so the update is one launch
             * and one pass over memory, and it is replay-invariant - which is
             * what lets it be compiled into the training step.
             */
            Fused,

            /**
             * @brief The original sequence of separate SushiBLAS calls.
             *
             * Kept reachable as the reference the fused kernel is checked
             * against, and as the fallback if a device ever mis-compiles the
             * fused functor. It bakes the step's scalars into the recorded
             * tasks, so it cannot join the compiled plan.
             */
            Separate,
        };

        /**
         * @brief Checks that each slot names one of @p group_count groups.
         * @return Success, or InvalidDescription naming the first slot whose group_id is not
         *         below @p group_count.
         */
        [[nodiscard]] Status check_slot_groups(SushiRuntime::span<const ParameterSlot> slots,
                                               std::size_t group_count) noexcept;

        /**
         * @brief Checks that @p rate is a step size an update can use.
         * @return Success, or InvalidDescription for a rate that is negative or not finite.
         */
        [[nodiscard]] Status check_learning_rate(double rate) noexcept;

        /**
         * @class Optimizer
         * @brief Common base class providing parameter update recording and lifecycle hooks.
         */
        class Optimizer : public Graph::StepRecorder, public RunStateKeeper
        {
            public:
                ~Optimizer() override = default;

                Optimizer(const Optimizer&) = delete;
                Optimizer& operator=(const Optimizer&) = delete;
                Optimizer(Optimizer&&) = delete;
                Optimizer& operator=(Optimizer&&) = delete;

                /**
                 * @brief Applies one update step standalone to every registered parameter.
                 * @return Success, or the status of the recording or the run that failed.
                 */
                [[nodiscard]] Status step() noexcept;

                /**
                 * @brief Indicates whether the recorded update survives graph replays unchanged.
                 * @return True if updates can be embedded directly into compiled training steps.
                 */
                virtual bool is_replay_invariant() const noexcept = 0;

                /** @brief How many parameters this optimizer updates. */
                std::size_t parameter_count() const noexcept { return parameters_.size(); }

                /**
                 * @brief How many updates have been applied; 0 before the first step().
                 *
                 * A part of another optimizer reports the count of the whole.
                 */
                std::uint64_t step_count() const noexcept
                {
                    return whole_ == nullptr ? step_ : whole_->step_count();
                }

                /** @brief Returns the name a training file and a checkpoint give this type. */
                [[nodiscard]] virtual std::string_view type_name() const noexcept = 0;

                /**
                 * @brief Lists what this optimizer keeps across updates, under stable names.
                 * @return Tensors that share this optimizer's storage and the scalars as they
                 *         are now, or the failure of the allocation of the lists.
                 */
                [[nodiscard]] Result<RunState> run_state() noexcept;

                /**
                 * @brief Refuses run state that an optimizer of another type wrote.
                 * @return Incompatible, naming @p owner and type_name(), unless they are equal.
                 */
                [[nodiscard]] Status check_state_owner(std::string_view owner) const noexcept;

                /**
                 * @brief Restores the scalars of run_state(), strictly in both directions.
                 * @param scalars Exactly the scalars run_state() lists, in any order.
                 * @return Incompatible, naming the scalar, for one that is missing, surplus,
                 *         repeated or of the other kind, and for a value that cannot be held.
                 */
                [[nodiscard]] Status restore_scalars(SushiRuntime::span<const StateScalar> scalars) noexcept;

                /** @brief Appends what run_state() lists to @p state. */
                [[nodiscard]] Status append_run_state(RunState& state) noexcept final;

                /**
                 * @brief Restores the scalars of run_state() from a listing of a whole run.
                 * @param scalars May also hold the scalars of other keepers, which are left.
                 * @return Incompatible, naming the scalar, for one of run_state() that is
                 *         missing or of the other kind.
                 */
                [[nodiscard]] Status restore_run_scalars(
                    SushiRuntime::span<const StateScalar> scalars) noexcept final;

                /** @brief Returns the step size the next update applies. */
                [[nodiscard]] virtual double learning_rate() const noexcept = 0;

                /**
                 * @brief Sets the step size of every update from the next one on.
                 * @param rate Read by the next replay, compiled or not; a rate that is
                 *             negative or not finite stops the process.
                 */
                void set_learning_rate(double rate) noexcept;

                /** @brief The parameters, for inspection. */
                const std::vector<ParameterSlot>& parameters() const noexcept
                {
                    return parameters_;
                }

                /** @brief The groups the slots name by group_id; never empty. */
                const std::vector<ParameterGroup>& groups() const noexcept { return groups_; }

                /**
                 * @brief Returns the weights to evaluate the model with, when the update keeps
                 *        its own beside the trained ones.
                 * @return Null, for an optimizer whose trained weights are the model's.
                 */
                [[nodiscard]] virtual EvaluationWeights* evaluation_weights() noexcept
                {
                    return nullptr;
                }

                /** @brief Returns whether the update reads a momentum a warmup can ramp. */
                [[nodiscard]] virtual bool takes_momentum_warmup() const noexcept
                {
                    return false;
                }

                /**
                 * @brief Attaches a gradient loss scaler to this optimizer.
                 * @param scaler Loss scaler to attach, or nullptr to detach.
                 * @return Success, or an InvalidDescription status if the scaler cannot be
                 *         attached to this optimizer.
                 */
                [[nodiscard]] Status set_loss_scaler(LossScaler* scaler) noexcept;

                /** @brief The scaler attached to this optimizer, or null. */
                LossScaler* loss_scaler() const noexcept { return scaler_; }

                /**
                 * @brief Clips every later update to a global gradient norm of @p max_norm.
                 * @pre No step has recorded this optimizer's update yet; a later call is fatal.
                 * @return Success, or InvalidDescription for a norm that is not positive and
                 *         finite, for a separate update kernel, for no parameter, for gradients
                 *         of more than one element type, or for a clip already enabled.
                 */
                [[nodiscard]] Status enable_gradient_clip(double max_norm) noexcept;

                /**
                 * @brief Sets the norm the next update is clipped to.
                 * @pre enable_gradient_clip() succeeded, and @p max_norm is positive and
                 *      finite; either broken stops the process.
                 */
                void set_clip_norm(double max_norm) noexcept;

                /** @brief The clip of this optimizer's gradients, or null when it has none. */
                const GradientClip* gradient_clip() const noexcept { return clip_; }

                /**
                 * @brief Appends @p transform to the rewrites of the gradients before the update.
                 * @pre No step has recorded this optimizer's update yet; a later call is fatal.
                 * @return Success, or InvalidDescription for a null transform and for one added
                 *         behind enable_gradient_clip(), whose clip is the last stage.
                 */
                [[nodiscard]] Status add_gradient_transform(
                    std::unique_ptr<GradientTransform> transform) noexcept;

                /** @brief The rewrites of the gradients, in the order they are recorded. */
                const GradientTransformChain& gradient_transforms() const noexcept
                {
                    return transforms_;
                }

                /**
                 * @brief Refreshes this step's numbers into device memory.
                 */
                void before_replay() final;

                /**
                 * @brief Advances loss scale state machine followed by step counter.
                 */
                void after_replay() final;

                /**
                 * @brief Records parameter update operations into a compiled execution plan.
                 * @return Number of device tasks recorded, or the failure of the recording.
                 */
                [[nodiscard]] Result<std::size_t> record_into_step(
                    const Graph::StepRecording& recording) final;

                /**
                 * @brief Whether a compiled step has taken ownership of this update.
                 *
                 * True from the moment a @c Graph::CompiledStep recorded it.
                 */
                bool is_in_compiled_step() const noexcept { return in_compiled_step_; }

            protected:
                /**
                 * @brief Stores the backend, the slots and their groups; checks nothing.
                 * @param backend Runs the update of step(); must outlive the optimizer.
                 * @param groups As resolve_parameter_groups() returned them.
                 * @pre validate_slots(parameters) and check_slot_groups(parameters,
                 *      groups.size()) have returned success.
                 */
                Optimizer(ExecutionBackend& backend, std::vector<ParameterSlot> parameters,
                          std::vector<ParameterGroup> groups) noexcept;

                /** @brief Returns the step size the next update of group @p group applies. */
                [[nodiscard]] double group_learning_rate(std::size_t group) const noexcept;

                /**
                 * @brief Returns the weight decay the next update of group @p group applies.
                 * @param fallback The optimizer's own weight decay, kept unless the group
                 *                 overrides it.
                 */
                [[nodiscard]] double group_weight_decay(std::size_t group,
                                                        double fallback) const noexcept;

                /**
                 * @brief Returns the momentum the next update of group @p group applies.
                 * @param target The optimizer's own momentum, reached once a warmup ends.
                 */
                [[nodiscard]] double group_momentum(std::size_t group,
                                                    double target) const noexcept;

                /**
                 * @brief Returns whether the update of @p slot applies weight decay.
                 * @param decay_all The optimizer's option that decays every slot.
                 */
                [[nodiscard]] bool slot_decays(const ParameterSlot& slot,
                                               bool decay_all) const noexcept;

                /**
                 * @brief Records one update for every parameter; the subclass's job.
                 *
                 * Records only: nothing is executed and nothing is waited on. A SushiBLAS
                 * exception may escape; record_all() is the only caller and guards it.
                 *
                 * @return How many device tasks were recorded.
                 */
                virtual std::size_t record_update(SushiBLAS::TaskRecorder& recorder) = 0;

                /**
                 * @brief Records the loss scaler's screens and total, the clip, then the updates.
                 * @param recorder The recorder the tasks are added to.
                 * @return Total number of device tasks recorded, or the failure of the recording.
                 */
                [[nodiscard]] Result<std::size_t> record_all(SushiBLAS::TaskRecorder& recorder);

                /**
                 * @brief Writes current step scalars into device memory before execution.
                 */
                virtual void write_step_scalars() = 0;

                /** @brief Takes up what write_step_scalars() prepared, once a step applied. */
                virtual void commit_step() noexcept
                {
                }

                /**
                 * @brief Appends the host scalars this optimizer keeps beside the step count.
                 *
                 * May throw when the list cannot grow; run_state() is the only caller and
                 * guards it.
                 */
                virtual void append_state_scalars(std::vector<StateScalar>&) const
                {
                }

                /**
                 * @brief Restores what append_state_scalars() lists.
                 * @param scalars Holds every listed name with its kind, already checked.
                 */
                virtual void restore_state_scalars(
                    SushiRuntime::span<const StateScalar>) noexcept
                {
                }

                /** @brief Stores a step size set_learning_rate() has checked. */
                virtual void store_learning_rate(double rate) noexcept = 0;

                /**
                 * @brief Appends this optimizer's state tensors, in slot order.
                 *
                 * May throw when the list cannot grow; run_state() is the only caller and
                 * guards it.
                 */
                virtual void append_state_tensors(std::vector<StateTensor>& tensors) = 0;

                /**
                 * @brief Returns multiplier for unscaling gradients before updates.
                 * @return Reciprocal of current loss scale factor.
                 */
                float inverse_loss_scale() const noexcept;

                /**
                 * @brief Returns the one-element count of the step's non-finite gradient elements.
                 * @return The loss scaler's int64 total, or null when no scaler is attached; an
                 *         update that reads it declares the read and skips on a non-zero count.
                 */
                const SushiBLAS::Tensor* step_overflow() const noexcept;

                /**
                 * @brief Returns the one-element factor an update multiplies its gradient by.
                 * @return The factor of the last gradient transform, of the gradients' element
                 *         type, or null when it states none; an update that reads it declares it.
                 */
                const SushiBLAS::Tensor* clip_scale() const noexcept;

                /** @brief Allocates a state buffer shaped like @p like, with its own Storage. */
                [[nodiscard]] Result<SushiBLAS::Tensor> allocate_state(
                    const SushiBLAS::Tensor& like) const;

                /** @brief The engine of the backend the update is recorded on. */
                SushiBLAS::Engine& engine() const noexcept;

                /** @brief The parameters being updated. */
                std::vector<ParameterSlot>& slots() noexcept { return parameters_; }

                /** @brief Bumps the step counter; call once per step(). */
                void advance() noexcept { ++step_; }

                /**
                 * @brief Makes @p part a part of this optimizer, from which it then reads the
                 *        step count, the loss scale, the overflow flag and the clip factor.
                 * @return Success, or InvalidDescription for a part that has a loss scaler or
                 *         a gradient transform, has stepped, or is already held elsewhere.
                 */
                [[nodiscard]] Status attach_part(Optimizer& part) noexcept;

                /**
                 * @brief Records the update of @p part; may throw as record_update() does.
                 * @pre attach_part(part) has returned success.
                 */
                std::size_t record_part(Optimizer& part, SushiBLAS::TaskRecorder& recorder);

                /**
                 * @brief Writes this step's scalars of @p part into device memory.
                 * @pre attach_part(part) has returned success.
                 */
                void write_part_scalars(Optimizer& part);

                /**
                 * @brief Appends the state tensors of @p part; may throw as
                 *        append_state_tensors() does.
                 * @pre attach_part(part) has returned success.
                 */
                void append_part_state(Optimizer& part, std::vector<StateTensor>& tensors);

                /**
                 * @brief Lets @p part take up what it prepared for the step that applied.
                 * @pre attach_part(part) has returned success.
                 */
                void commit_part(Optimizer& part) noexcept;

                /**
                 * @brief Appends the host scalars of @p part; may throw as
                 *        append_state_scalars() does.
                 * @pre attach_part(part) has returned success.
                 */
                void append_part_scalars(const Optimizer& part,
                                         std::vector<StateScalar>& scalars) const;

                /**
                 * @brief Restores the host scalars of @p part, as restore_state_scalars() does.
                 * @pre attach_part(part) has returned success.
                 */
                void restore_part_scalars(
                    Optimizer& part, SushiRuntime::span<const StateScalar> scalars) noexcept;

            private:
                ExecutionBackend* backend_;
                std::vector<ParameterSlot> parameters_;

                /// @brief The groups the slots name by group_id; never empty.
                std::vector<ParameterGroup> groups_;
                std::uint64_t step_ = 0;
                bool in_compiled_step_ = false;
                LossScaler* scaler_ = nullptr;

                /// @brief The rewrites of the gradients, recorded ahead of the update.
                GradientTransformChain transforms_;

                /// @brief The clip the last transform holds; null until enable_gradient_clip().
                GradientClip* clip_ = nullptr;

                /// @brief The factor the last transform hands the update kernel, or null.
                const SushiBLAS::Tensor* update_scale_ = nullptr;
                /// @brief The optimizer this one is a part of, or null.
                const Optimizer* whole_ = nullptr;
        };

    } // namespace Optim
} // namespace SushiAI
