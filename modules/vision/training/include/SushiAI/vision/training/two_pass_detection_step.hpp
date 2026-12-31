/**************************************************************************/
/* two_pass_detection_step.hpp                                            */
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
 * @file two_pass_detection_step.hpp
 * @brief Declares TwoPassDetectionStep, a training step that assigns its targets in the middle.
 * @author Mustafa Garip
 * @see modules/vision/training/README.md
 */

#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <SushiBLAS/engine/engine.hpp>
#include <SushiBLAS/tensor/tensor.hpp>

#include <SushiAI/data/input.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/optim/gradient_reduction.hpp>
#include <SushiAI/optim/optimizer.hpp>
#include <SushiAI/train/batch_step_factory.hpp>
#include <SushiAI/train/buffer_update_recorder.hpp>
#include <SushiAI/train/training_graph.hpp>
#include <SushiAI/train/training_step.hpp>
#include <SushiAI/vision/detect/ground_truth.hpp>
#include <SushiAI/vision/training/detection_step.hpp>
#include <SushiAI/vision/training/host_assignment.hpp>
#include <SushiAI/vision/training/step_losses.hpp>
#include <SushiAI/vision/training/target_assignment.hpp>

namespace SushiAI::Vision::Training
{
    /**
     * @brief Owns a training step that stops after the ports of the head, assigns the targets
     *        from the forward pass the step differentiates, then runs the rest.
     * @pre The backend, the pool, the optimizer and the assignment outlive the step.
     * @see docs/design/VISION/README.md, "Phase 10".
     */
    class TwoPassDetectionStep final : public DetectionStep
    {
        public:
            /**
             * @brief Compiles the step over @p built, bound into @p training_pool.
             * @param targets Names the ports and the leaves and assigns the truth.
             * @param reduction What an update makes of the batches, as the loss means it.
             * @param options Its step.host_stage and reduction are replaced by those above.
             * @return InvalidDescription for a port or a leaf with no value or tensor;
             *         Incompatible for one not float32 or of another size; or a compile failure.
             */
            [[nodiscard]] static Result<std::unique_ptr<TwoPassDetectionStep>> make(
                ExecutionBackend& backend, TargetAssignment& targets,
                Optim::GradientReduction reduction, const Train::TrainingGraph& built,
                Graph::TensorPool& training_pool, Optim::Optimizer& optimizer,
                std::vector<Train::BufferUpdateSlot> updates,
                Train::BatchStepOptions options = {}) noexcept;

            /**
             * @brief Compiles the step as the form above does, over a host assignment whose
             *        ports and leaves the step copies to the host and back.
             * @param host Names the ports and the leaves and assigns the truth.
             * @param reduction What an update makes of the batches, as the loss means it.
             * @param options Its step.host_stage and reduction are replaced by those above.
             * @return The failures of the form above.
             */
            [[nodiscard]] static Result<std::unique_ptr<TwoPassDetectionStep>> make(
                ExecutionBackend& backend, HostAssignment& host,
                Optim::GradientReduction reduction, const Train::TrainingGraph& built,
                Graph::TensorPool& training_pool, Optim::Optimizer& optimizer,
                std::vector<Train::BufferUpdateSlot> updates,
                Train::BatchStepOptions options = {}) noexcept;

            TwoPassDetectionStep(const TwoPassDetectionStep&) = delete;
            TwoPassDetectionStep& operator=(const TwoPassDetectionStep&) = delete;
            TwoPassDetectionStep(TwoPassDetectionStep&&) = delete;
            TwoPassDetectionStep& operator=(TwoPassDetectionStep&&) = delete;
            ~TwoPassDetectionStep() override = default;

            /**
             * @brief Runs the step up to the ports, assigns @p truth, writes every leaf, then
             *        runs the rest.
             * @pre The engine holds no recorded task.
             * @return The loss and the published terms, before their gains; what the host
             *         assignment refuses; or the failure of a feed or a replay.
             */
            [[nodiscard]] Result<StepLosses> run(const SushiBLAS::Tensor& inputs,
                                                 const Detect::GroundTruthBatch& truth) noexcept;

            /**
             * @brief Applies the update of the batches run since the last one.
             * @return Success; InvalidDescription for a step with an update of its own at
             *         one batch per update, or with no batch run since the last one; or the
             *         failure of the replay.
             */
            [[nodiscard]] Status apply_update() noexcept override;

            /** @brief Returns the training step, for its counters. */
            [[nodiscard]] const Train::StagedBatchStep& training() const noexcept override;

            /** @brief Returns how many times run() has finished, counted from a restored count. */
            [[nodiscard]] std::size_t run_count() const noexcept override;

            /**
             * @brief Sets the run count of both parts of the step to that of a saved run.
             * @return What Train::TrainingStep::restore_run_count() returns.
             */
            [[nodiscard]] Status restore_run_count(std::size_t count) noexcept override;

            /**
             * @brief Returns the input a dataset must publish to feed the step's input leaf.
             * @return The extents of the leaf past its batch axis and its element type, or
             *         InvalidDescription for a leaf of rank 0.
             */
            [[nodiscard]] Result<Data::InputDescription> input_description() const noexcept override;

            /** @brief Returns the optimizer whose update run() or apply_update() applies. */
            [[nodiscard]] Optim::Optimizer& optimizer() noexcept;

        private:
            /** @brief Takes the parts make() built; the tensors are found by make(). */
            TwoPassDetectionStep(ExecutionBackend& backend, TargetAssignment& targets,
                                 Graph::TensorPool& pool, SushiBLAS::Tensor& input,
                                 Optim::Optimizer& optimizer) noexcept;

            /**
             * @brief Names every port and leaf of the assignment in the graph.
             * @return The stage; InvalidDescription for a name the graph does not hold.
             */
            [[nodiscard]] Result<Train::HostStage> describe_host_stage(
                const Train::TrainingGraph& built);

            /**
             * @brief Finds the tensors of the ports and the leaves and binds the assignment.
             * @return InvalidDescription for a value with no tensor; Incompatible for a tensor
             *         that is not float32 or does not hold its described count.
             */
            [[nodiscard]] Status bind_targets(const Train::TrainingGraph& built);

            /**
             * @brief Finds the tensors of the loss and its terms.
             * @return The failures bind_targets() returns, for the same causes.
             */
            [[nodiscard]] Status find_losses(const Train::TrainingGraph& built);

            /**
             * @brief Copies to the host the loss and the terms the last replay left.
             * @return The losses, or the failure of a copy.
             */
            [[nodiscard]] Result<StepLosses> read_losses() const noexcept;

            /// @brief Records and runs the copy of the input; not owned.
            ExecutionBackend* backend_;

            /// @brief Names the ports and the leaves and assigns the truth; not owned.
            TargetAssignment* targets_;

            /// @brief Holds the assignment that runs a HostAssignment; null for any other.
            std::unique_ptr<TargetAssignment> hosted_;

            /// @brief Holds the tensor of every value of the training graph; not owned.
            Graph::TensorPool* pool_;

            /// @brief Replays the step around the host stage; never null once make() returns.
            std::unique_ptr<Train::StagedBatchStep> training_;

            /// @brief The optimizer whose update the step applies; not owned.
            Optim::Optimizer* optimizer_;

            /// @brief Points at the input leaf of the training graph, which its pool owns.
            SushiBLAS::Tensor* input_;

            /// @brief Holds the ids of the ports of the assignment, in their order.
            std::vector<Graph::ValueID> port_ids_;

            /// @brief Points at the `[1]` loss of the training graph; set by find_losses().
            const SushiBLAS::Tensor* loss_ = nullptr;

            /// @brief Names each published metric value and points at its `[1]` tensor.
            std::vector<std::pair<std::string, const SushiBLAS::Tensor*>> terms_;
    };

} // namespace SushiAI::Vision::Training
