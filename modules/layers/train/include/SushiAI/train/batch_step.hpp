/**************************************************************************/
/* batch_step.hpp                                                         */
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
 * @file batch_step.hpp
 * @brief Declares the interface of a step that replays one batch and applies its update.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>

#include <SushiAI/failure/status.hpp>

namespace SushiAI
{
    namespace Graph
    {
        class CompiledStep;
    } // namespace Graph

    namespace Train
    {
        /**
         * @class BatchStep
         * @brief Replays the training graph over one batch and applies the update of the
         *        batches run.
         */
        class BatchStep
        {
            public:
                virtual ~BatchStep() = default;

                /** @brief Replays the graph over the batch its leaves hold. */
                [[nodiscard]] virtual Status run() noexcept = 0;

                /**
                 * @brief Applies the update of the batches run since the last one.
                 * @return InvalidDescription when pending() is 0, as it always is for a step
                 *         whose every run() updates; or the failure of the replay.
                 */
                [[nodiscard]] virtual Status update() noexcept = 0;

                /** @brief Counts the batches run that no update has read. */
                [[nodiscard]] virtual std::size_t pending() const noexcept = 0;

                /** @brief Returns the compiled plan of one batch. */
                [[nodiscard]] virtual const Graph::CompiledStep& step() const noexcept = 0;

                /**
                 * @brief Sets how many runs the plan of a batch counts, for a resumed run.
                 * @return What Graph::CompiledStep::restore_run_count returns.
                 */
                [[nodiscard]] virtual Status restore_run_count(std::size_t count) noexcept = 0;

                /** @brief Returns whether a replay of step() applies the optimizer's update. */
                [[nodiscard]] virtual bool optimizer_is_in_plan() const noexcept = 0;
        };

    } // namespace Train
} // namespace SushiAI
