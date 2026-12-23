/**************************************************************************/
/* free_training_step.hpp                                                 */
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
 * @file free_training_step.hpp
 * @brief Declares FreeTrainingStep, the two-part training step of an anchor-free detector.
 * @author Mustafa Garip
 * @see modules/vision/training/README.md
 */

#pragma once

#include <cstddef>
#include <memory>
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
#include <SushiAI/vision/training/free_assignment_stage.hpp>
#include <SushiAI/vision/training/free_loss_terms.hpp>
#include <SushiAI/vision/training/free_objective.hpp>

namespace SushiAI::Vision::Training
{
    /** @brief Holds what an update makes of the batches: the anchor-free loss is a sum. */
    inline constexpr Optim::GradientReduction K_FREE_GRADIENT_REDUCTION =
        Optim::GradientReduction::Sum;

    /**
     * @brief Owns a training step that stops after the ports of the head, so the host
     *        assigns the targets from the forward pass the step differentiates: the one-to-many
     *        ports, and the one-to-one ports of a model with that copy.
     * @pre The backend, the pool and the optimizer outlive the step.
     * @see docs/agent/2026_10_25_ULTRALYTICS_DETECTORS/PLAN.md, section 4.
     */
    class FreeTrainingStep final : public DetectionStep
    {
        public:
            /**
             * @brief Compiles the step of @p objective over @p built, bound into @p training_pool.
             * @param options Its step.host_stage and reduction are replaced by the objective's.
             * @return InvalidDescription for a port or a leaf with no value or tensor;
             *         Incompatible for one not float32 or of another size; or a compile failure.
             */
            [[nodiscard]] static Result<std::unique_ptr<FreeTrainingStep>> make(
                ExecutionBackend& backend, const FreeObjective& objective,
                const Train::TrainingGraph& built, Graph::TensorPool& training_pool,
                Optim::Optimizer& optimizer, std::vector<Train::BufferUpdateSlot> updates,
                Train::BatchStepOptions options = {}) noexcept;

            FreeTrainingStep(const FreeTrainingStep&) = delete;
            FreeTrainingStep& operator=(const FreeTrainingStep&) = delete;
            FreeTrainingStep(FreeTrainingStep&&) = delete;
            FreeTrainingStep& operator=(FreeTrainingStep&&) = delete;
            ~FreeTrainingStep() override = default;

            /**
             * @brief Runs the step up to the ports, assigns @p truth, writes every leaf, then
             *        runs the rest.
             * @pre The engine holds no recorded task.
             * @return The loss terms the graph computed, before their gains; Incompatible for a
             *         truth of another batch or size; InvalidDescription for a label that names
             *         no class; or the failure of a feed, the stage or a replay.
             */
            [[nodiscard]] Result<FreeLossTerms> run(const SushiBLAS::Tensor& inputs,
                                                    const Detect::GroundTruthBatch& truth) noexcept;

            /** @brief Returns the one-to-many stage as the last run() left it. */
            [[nodiscard]] const FreeAssignmentStage& stage() const noexcept;

            /**
             * @brief Sets the weight of the one-to-many loss; the one-to-one loss takes the
             *        rest of 1. The next run() writes both into their leaves.
             * @pre @p weight lies in 0..1. Ignored by a model without a one-to-one copy.
             */
            void set_one_to_many_weight(float weight) noexcept;

            /** @brief Returns the weight of the one-to-many loss the next run() writes. */
            [[nodiscard]] float one_to_many_weight() const noexcept;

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

            /** @brief Returns the objective that describes the ports and the leaves. */
            [[nodiscard]] const FreeObjective& objective() const noexcept;

            /** @brief Returns the optimizer whose update run() or apply_update() applies. */
            [[nodiscard]] Optim::Optimizer& optimizer() noexcept;

        private:
            /** @brief Holds one copy of the head: its stage, its ports and its leaves. */
            struct Branch
            {
                /// @brief Decodes the ports, assigns the truth and fills the leaves.
                FreeAssignmentStage stage;

                /// @brief Holds the port ids, boxes then scores of each level, finest first.
                std::vector<Graph::ValueID> port_ids;

                /// @brief Points at the tensor of each entry of port_ids.
                std::vector<const SushiBLAS::Tensor*> ports;

                /// @brief Points at the tensor of each stage leaf; null for one the loss skips.
                std::vector<SushiBLAS::Tensor*> leaves;

                /// @brief Holds a view of each level's ports as the stage reads them.
                std::vector<FreeLevelViews> views;

                /// @brief Holds the values of each entry of ports, copied to the host.
                std::vector<std::vector<float>> port_values;
            };

            /** @brief Takes the parts make() built; the tensor lists are filled by make(). */
            FreeTrainingStep(ExecutionBackend& backend, FreeObjective objective,
                             std::vector<Branch> branches, Graph::TensorPool& pool,
                             SushiBLAS::Tensor& input, Optim::Optimizer& optimizer) noexcept;

            /**
             * @brief Names every port of each copy and every declared leaf.
             * @return The stage; InvalidDescription for a port the model did not publish.
             */
            [[nodiscard]] Result<Train::HostStage> describe_host_stage(
                const Train::TrainingGraph& built);

            /**
             * @brief Resolves the tensors of the ports and the leaves of the compiled step.
             * @return InvalidDescription for a value with no tensor; Incompatible for a tensor
             *         that is not float32 or does not hold its described count.
             */
            [[nodiscard]] Status resolve_tensors(const Train::TrainingGraph& built);

            /** @brief Returns Incompatible or InvalidDescription for a truth run() cannot use. */
            [[nodiscard]] Status check_truth(const Detect::GroundTruthBatch& truth) const;

            /**
             * @brief Assigns @p truth over each copy's ports and writes every leaf, the
             *        projection and the branch weights.
             */
            [[nodiscard]] Status feed_leaves(const Detect::GroundTruthBatch& truth);

            /**
             * @brief Copies to the host the loss and its terms the last replay left in the pool.
             * @return The terms, or the failure of a copy.
             */
            [[nodiscard]] Result<FreeLossTerms> read_terms() const noexcept;

            /// @brief Records and runs the copy of the input; not owned.
            ExecutionBackend* backend_;

            /// @brief Describes the ports, the leaves and the gains.
            FreeObjective objective_;

            /// @brief Holds the one-to-many copy, then the one-to-one copy when there is one.
            std::vector<Branch> branches_;

            /// @brief Holds the tensor of every value of the training graph; not owned.
            Graph::TensorPool* pool_;

            /// @brief Replays the step around the host stage; never null once make() returns.
            std::unique_ptr<Train::StagedBatchStep> training_;

            /// @brief The optimizer whose update the step applies; not owned.
            Optim::Optimizer* optimizer_;

            /// @brief Points at the input leaf of the training graph, which its pool owns.
            SushiBLAS::Tensor* input_;

            /// @brief Points at the projection leaf; null at reg_max 1.
            SushiBLAS::Tensor* projection_ = nullptr;

            /// @brief Points at the two branch weight leaves; null without a one-to-one copy.
            SushiBLAS::Tensor* branch_weights_[2] = {nullptr, nullptr};

            /// @brief Holds the weight of the one-to-many loss the next run() writes.
            float one_to_many_weight_ = 1.0f;

            /// @brief Holds the values of the leaf feed_leaves() writes next, on the host.
            std::vector<float> staged_;

            /// @brief Points at the `[1]` loss of the training graph; set by resolve_tensors().
            const SushiBLAS::Tensor* loss_ = nullptr;

            /// @brief Points at the box, class, distribution and L1 terms; null for one absent.
            const SushiBLAS::Tensor* terms_[4] = {nullptr, nullptr, nullptr, nullptr};
    };

} // namespace SushiAI::Vision::Training
