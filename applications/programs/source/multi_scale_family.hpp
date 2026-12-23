/**************************************************************************/
/* multi_scale_family.hpp                                                 */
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
 * @file multi_scale_family.hpp
 * @brief Declares MultiScaleFamily, which trains each batch at the size its schedule draws.
 * @author Mustafa Garip
 * @see applications/programs/README.md, "Multi-scale training".
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

#include <SushiAI/data/dataset.hpp>
#include <SushiAI/execution/execution_backend.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/optim/gradient_reduction.hpp>
#include <SushiAI/train/update_plan.hpp>
#include <SushiAI/vision/detect/ground_truth.hpp>
#include <SushiAI/vision/training/multi_scale_section.hpp>

#include "detection_run.hpp"
#include "training_run.hpp"

namespace SushiAI
{
    namespace Apps
    {
        /**
         * @class MultiScaleFamily
         * @brief Trains each batch with the family of the size its schedule draws, resizing
         *        the images and their boxes to it.
         */
        class MultiScaleFamily final : public DetectionFamily
        {
            public:
                /**
                 * @brief Trains at the sizes of @p schedule, drawn from @p seed.
                 * @param base The family at the data's size @p base_size; it outlives this one.
                 * @param at_size The family of each size of @p schedule, in its order; the one
                 *        of @p base_size is @p base. Each outlives this one.
                 * @param updates_each_batch States that a batch is followed by its update.
                 */
                MultiScaleFamily(ExecutionBackend& backend, DetectionFamily& base,
                                 Vision::Training::TrainingSize base_size,
                                 Vision::Training::MultiScaleSchedule schedule,
                                 std::vector<DetectionFamily*> at_size, std::uint64_t seed,
                                 bool updates_each_batch) noexcept;

                [[nodiscard]] Vision::Training::DetectionRunSubject subject() const override;

                [[nodiscard]] Result<Data::InputDescription> input_description() const override;

                void enter_epoch(std::int64_t epoch_index,
                                 std::int64_t horizon) noexcept override;

                [[nodiscard]] Result<double> run_batch(
                    const Data::Batch& batch,
                    const Vision::Detect::GroundTruthBatch& truth) override;

                [[nodiscard]] Status apply_update() override;

                void print_epoch(std::int64_t epoch, std::int64_t epochs,
                                 double rate) const override;

                [[nodiscard]] std::size_t run_count() const noexcept override;

                [[nodiscard]] Status restore_run_count(std::size_t count) override;

                [[nodiscard]] Result<std::size_t> compile_count() const override;

            private:
                /** @brief Fills the batch and the truth of size @p index from the data's. */
                [[nodiscard]] Status resize_to(std::size_t index, const Data::Batch& batch,
                                               const Vision::Detect::GroundTruthBatch& truth);

                /// @brief Allocates and fills the resized images.
                ExecutionBackend* backend_;
                /// @brief The family at the data's size.
                DetectionFamily* base_;
                /// @brief The size of the images the data reads.
                Vision::Training::TrainingSize base_size_;
                /// @brief The sizes drawn from and how often.
                Vision::Training::MultiScaleSchedule schedule_;
                /// @brief The family of each size, in the order of the schedule.
                std::vector<DetectionFamily*> at_size_;
                /// @brief The seed of the draw.
                std::uint64_t seed_;
                /// @brief Whether a batch is followed by its update.
                bool updates_each_batch_;
                /// @brief The family that ran the last batch.
                DetectionFamily* last_;
                /// @brief The device images of each size, allocated at its first batch.
                std::vector<Data::Batch> batches_;
                /// @brief The boxes of the last resized batch.
                Vision::Detect::GroundTruthBatch truth_;
                /// @brief The data's images on the host.
                std::vector<float> read_;
                /// @brief The resized images on the host.
                std::vector<float> resized_;
        };

        /** @brief Holds what one family is built over: the data's graph or one of a size. */
        struct DetectionGraph
        {
            const Train::ObjectiveContext& given;          /**< What the objective is told. */
            const Train::TrainingGraph& built;             /**< The graph the step compiles. */
            Graph::TensorPool& pool;                       /**< Holds the values of the graph. */
            std::vector<Train::BufferUpdateSlot> updates;  /**< The buffers the step advances. */
        };

        /**
         * @brief Builds the family of one graph, which outlives it.
         *
         * The step sums into the update given, or compiles its own when it is null.
         */
        using MakeDetectionFamily = std::function<Result<std::unique_ptr<DetectionFamily>>(
            DetectionGraph, const std::shared_ptr<Train::UpdatePlan>&)>;

        /**
         * @brief Trains a detection run at the data's size, or at the sizes its file's
         *        "multi_scale" section lists, over one update.
         * @param reduction Whether an update applies the mean or the sum of the batches.
         * @return The summary of run_detection(); Unsupported for a run that cannot trace
         *         another size; or the failure of the section, a trace, a family or the run.
         */
        [[nodiscard]] Result<RunSummary> run_detection_at_sizes(
            ExecutionBackend& backend, PreparedRun& run, Optim::GradientReduction reduction,
            const MakeDetectionFamily& make_family);
    } // namespace Apps
} // namespace SushiAI
