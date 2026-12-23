/**************************************************************************/
/* staged_batch_step.hpp                                                  */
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
 * @file staged_batch_step.hpp
 * @brief Declares StagedBatchStep, a BatchStep whose graph the host works in the middle of.
 * @author Mustafa Garip
 */

#pragma once

#include <functional>

#include <SushiAI/failure/status.hpp>
#include <SushiAI/train/batch_step.hpp>

namespace SushiAI
{
    namespace Graph
    {
        class CompiledStep;
    } // namespace Graph

    namespace Train
    {
        /**
         * @class StagedBatchStep
         * @brief A BatchStep compiled around a host stage, such as a target assignment.
         */
        class StagedBatchStep : public BatchStep
        {
            public:
                /**
                 * @brief Replays one batch with @p host_work at the host stage of the graph.
                 * @param host_work Called once; it may read what the stage reads and write
                 *        what it writes.
                 * @return Success, InvalidDescription for a step with no host stage, or the
                 *         failure of a replay or of @p host_work.
                 */
                [[nodiscard]] virtual Status run_staged(
                    const std::function<Status()>& host_work) noexcept = 0;

                /** @brief Returns the plan of a batch before the host stage, or null. */
                [[nodiscard]] virtual const Graph::CompiledStep* lead() const noexcept = 0;
        };
    } // namespace Train
} // namespace SushiAI
