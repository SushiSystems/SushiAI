/**************************************************************************/
/* detection_run.hpp                                                      */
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
 * @file detection_run.hpp
 * @brief Declares run_detection, which trains a detection step through run_epochs().
 * @author Mustafa Garip
 * @see applications/programs/README.md, "The run table".
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <SushiAI/data/dataset.hpp>
#include <SushiAI/data/input.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/train/batch_step_factory.hpp>
#include <SushiAI/train/update_plan.hpp>
#include <SushiAI/vision/detect/ground_truth.hpp>
#include <SushiAI/vision/training/detection_run_check.hpp>

#include "training_run.hpp"

namespace SushiAI
{
    namespace Apps
    {
        /**
         * @brief Returns how @p run builds a detection step.
         * @param update The plan the step sums into, which then records what follows an
         *        update; null gives the step an update of its own.
         */
        [[nodiscard]] Train::BatchStepOptions detection_step_options(
            const PreparedRun& run, const std::shared_ptr<Train::UpdatePlan>& update);

        /**
         * @class DetectionFamily
         * @brief Answers what one family of detection heads does at each point of
         *        run_detection().
         */
        class DetectionFamily
        {
            public:
                /** @brief Destroys the family through its interface. */
                virtual ~DetectionFamily() = default;

                /** @brief Returns what check_detection_run() checks the data against. */
                [[nodiscard]] virtual Vision::Training::DetectionRunSubject subject() const = 0;

                /** @brief Returns the input the step was compiled for. */
                [[nodiscard]] virtual Result<Data::InputDescription> input_description() const = 0;

                /**
                 * @brief Enters the data's epoch index @p epoch_index of a run whose indices
                 *        end before @p horizon; the default does nothing.
                 */
                virtual void enter_epoch(std::int64_t epoch_index, std::int64_t horizon) noexcept
                {
                    static_cast<void>(epoch_index);
                    static_cast<void>(horizon);
                }

                /** @brief Trains on @p batch and returns the total loss of it. */
                [[nodiscard]] virtual Result<double> run_batch(
                    const Data::Batch& batch, const Vision::Detect::GroundTruthBatch& truth) = 0;

                /** @brief Applies the update of the batches run since the last one. */
                [[nodiscard]] virtual Status apply_update() = 0;

                /** @brief Prints the line of epoch @p epoch of @p epochs from its last batch. */
                virtual void print_epoch(std::int64_t epoch, std::int64_t epochs,
                                         double rate) const = 0;

                /** @brief Returns how many batches the step has run, restored ones included. */
                [[nodiscard]] virtual std::size_t run_count() const noexcept = 0;

                /** @brief Sets the batches the step has run to those of a saved run. */
                [[nodiscard]] virtual Status restore_run_count(std::size_t count) = 0;

                /**
                 * @brief Returns how often the step of the run compiled its update.
                 * @return The count, or InvalidDescription for a part compiled more than once.
                 */
                [[nodiscard]] virtual Result<std::size_t> compile_count() const = 0;
        };

        /**
         * @brief Trains the step of @p family over the epochs of @p run through run_epochs(),
         *        so the run serves its lifecycle, its stop request and its phases.
         * @return The summary but its compile count, which the caller reads from the step;
         *         or the first failure of a check, a read, a step or a hook.
         */
        [[nodiscard]] Result<RunSummary> run_detection(const PreparedRun& run,
                                                       DetectionFamily& family);
    } // namespace Apps
} // namespace SushiAI
