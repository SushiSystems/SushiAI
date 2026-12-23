/**************************************************************************/
/* detection_step.hpp                                                     */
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
 * @file detection_step.hpp
 * @brief Declares DetectionStep, what a run does with a detection step beside running it.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>

#include <SushiAI/data/input.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>

namespace SushiAI
{
    namespace Train
    {
        class StagedBatchStep;
    } // namespace Train

    namespace Vision::Training
    {
        /**
         * @class DetectionStep
         * @brief The update, the counters and the input every detection step answers for.
         */
        class DetectionStep
        {
            public:
                virtual ~DetectionStep() = default;

                /**
                 * @brief Applies the update of the batches run since the last one.
                 * @return Success; InvalidDescription for a step with an update of its own at
                 *         one batch per update, or with no batch run since the last one; or
                 *         the failure of the replay.
                 */
                [[nodiscard]] virtual Status apply_update() noexcept = 0;

                /** @brief Returns the training step, for its counters. */
                [[nodiscard]] virtual const Train::StagedBatchStep& training() const noexcept = 0;

                /** @brief Returns how many times a batch has run, from a restored count. */
                [[nodiscard]] virtual std::size_t run_count() const noexcept = 0;

                /** @brief Sets the run count of the step to that of a saved run. */
                [[nodiscard]] virtual Status restore_run_count(std::size_t count) noexcept = 0;

                /**
                 * @brief Returns the input a dataset must publish to feed the step.
                 * @return The extents past the batch axis and the element type, or
                 *         InvalidDescription for a leaf of rank 0.
                 */
                [[nodiscard]] virtual Result<Data::InputDescription> input_description()
                    const noexcept = 0;
        };
    } // namespace Vision::Training
} // namespace SushiAI
