/**************************************************************************/
/* micro_batch_step.hpp                                                   */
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
 * @file micro_batch_step.hpp
 * @brief Declares MicroBatchStep, which sums the gradients of several batches for one update.
 * @author Mustafa Garip
 * @see modules/layers/train/README.md
 */

#pragma once

#include <cstddef>
#include <functional>
#include <memory>
#include <utility>
#include <vector>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/graph/compiled_step.hpp>
#include <SushiAI/graph/fusion_selector.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/graph/step_recorder.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/optim/gradient_accumulator.hpp>
#include <SushiAI/optim/optimizer.hpp>
#include <SushiAI/train/buffer_update_recorder.hpp>
#include <SushiAI/train/staged_batch_step.hpp>
#include <SushiAI/train/training_step.hpp>
#include <SushiAI/train/update_plan.hpp>

namespace SushiAI
{
    namespace Train
    {
        /**
         * @struct MicroBatchStepOptions
         * @brief Holds what a MicroBatchStep compiles its two plans with.
         */
        struct MicroBatchStepOptions
        {
            /** @brief States whether an update applies the mean or the sum of the batches. */
            Optim::GradientReduction reduction = Optim::GradientReduction::Mean;
            /** @brief Selects the fusions of both plans; null takes every one. */
            const Graph::FusionSelector* fusion_selector = nullptr;
            /** @brief Cuts the plan of a batch around work the host does; empty for none. */
            HostStage host_stage{};
            /** @brief Recorded into the plan of the update before the optimizer; may be null. */
            Graph::StepRecorder* before_update = nullptr;
            /** @brief Recorded into the plan of the update behind the optimizer; may be null. */
            Graph::StepRecorder* after_update = nullptr;
            /**
             * @brief The update plan this step sums into, shared with steps of other input
             *        sizes. Null compiles one from reduction, before_update and after_update;
             *        a given plan leaves before_update and after_update null.
             */
            std::shared_ptr<UpdatePlan> update{};
        };

        /**
         * @class MicroBatchStep
         * @brief Owns the compiled plan that sums the gradients of a batch, and holds the
         *        UpdatePlan that applies one update from the batches summed.
         */
        class MicroBatchStep final : public StagedBatchStep
        {
            public:
                /**
                 * @brief Compiles @p graph without an update, and the update as a plan of its own.
                 * @param backend Must outlive the step, as must @p pool and @p optimizer.
                 * @return The step; InvalidDescription for an optimizer that is not replay
                 *         invariant or one with no parameter, or a shared plan given with a
                 *         before_update or an after_update; or what TrainingStep::make() or a
                 *         compilation refuses.
                 */
                [[nodiscard]] static Result<std::unique_ptr<MicroBatchStep>> make(
                    ExecutionBackend& backend, const Graph::Graph& graph, Graph::TensorPool& pool,
                    Optim::Optimizer& optimizer, std::vector<BufferUpdateSlot> updates,
                    MicroBatchStepOptions options = {}) noexcept;

                MicroBatchStep(const MicroBatchStep&) = delete;
                MicroBatchStep& operator=(const MicroBatchStep&) = delete;
                MicroBatchStep(MicroBatchStep&&) = delete;
                MicroBatchStep& operator=(MicroBatchStep&&) = delete;
                ~MicroBatchStep() override = default;

                /**
                 * @brief Replays the plan of one batch, which adds its gradients to the sums.
                 * @return Success, or the failure of the replay.
                 */
                [[nodiscard]] Status run() noexcept override;

                /**
                 * @brief Runs one batch around its host stage, as TrainingStep::run() does.
                 * @return Success, InvalidDescription for a step with no host stage, or the
                 *         failure of a replay or of @p host_work.
                 */
                template<typename HostWork>
                [[nodiscard]] Status run(HostWork&& host_work) noexcept
                {
                    return batch_->run(std::forward<HostWork>(host_work));
                }

                /** @brief Replays as run(host_work) does. */
                [[nodiscard]] Status run_staged(
                    const std::function<Status()>& host_work) noexcept override
                {
                    return batch_->run_staged(host_work);
                }

                /**
                 * @brief Applies one update from the batches run since the last.
                 * @return Success, InvalidDescription when no batch has run since the last
                 *         update, or the failure of the replay.
                 */
                [[nodiscard]] Status update() noexcept override;

                /** @brief Returns how many batches have run since the last update. */
                [[nodiscard]] std::size_t pending() const noexcept override
                {
                    return update_->pending();
                }

                /** @brief Returns the plan of one batch, which holds the graph and no update. */
                [[nodiscard]] const Graph::CompiledStep& step() const noexcept override
                {
                    return batch_->step();
                }

                /** @brief Returns the plan of a batch before the host stage, or null. */
                [[nodiscard]] const Graph::CompiledStep* lead() const noexcept override
                {
                    return batch_->lead();
                }

                /**
                 * @brief Sets the run count of the plan of a batch to that of a saved run.
                 *
                 * The plan of the update lowers no node, so nothing reads its count.
                 */
                [[nodiscard]] Status restore_run_count(std::size_t count) noexcept override
                {
                    return batch_->restore_run_count(count);
                }

                /** @brief Returns false: the plan of a batch holds no update. */
                [[nodiscard]] bool optimizer_is_in_plan() const noexcept override
                {
                    return false;
                }

                /** @brief Returns the plan that applies the update. */
                [[nodiscard]] const Graph::CompiledStep& update_step() const noexcept
                {
                    return update_->step();
                }

            private:
                /**
                 * @brief Stores the update plan and the recorders of a batch.
                 * @param scale_feed Writes the loss scale before a batch; never null.
                 * @param summing Adds a batch's gradients to the sums of @p update.
                 */
                MicroBatchStep(std::shared_ptr<UpdatePlan> update,
                               std::unique_ptr<Graph::StepRecorder> scale_feed,
                               std::unique_ptr<Graph::StepRecorder> summing) noexcept;

                /// @brief The plan of the update, declared first so it dies last.
                std::shared_ptr<UpdatePlan> update_;
                /// @brief Writes the loss scale the backward pass of a batch reads.
                std::unique_ptr<Graph::StepRecorder> scale_feed_;
                /// @brief Adds the gradients of a batch to the sums of update_.
                std::unique_ptr<Graph::StepRecorder> summing_;
                /// @brief The trailing work of a batch: the loss scale, then the sums.
                Graph::StepRecorderList batch_recorders_;
                /// @brief The step of one batch, declared last so it dies first.
                std::unique_ptr<TrainingStep> batch_;
        };
    } // namespace Train
} // namespace SushiAI
