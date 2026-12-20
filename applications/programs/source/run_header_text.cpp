/**************************************************************************/
/* run_header_text.cpp                                                    */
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
 * @file run_header_text.cpp
 * @brief Writes the update line of a run's header and counts its learnable scalars.
 * @author Mustafa Garip
 * @see applications/programs/README.md
 */

#include "run_header_text.hpp"

#include <SushiLog/text/text_format.hpp>

namespace SushiAI
{
    namespace Apps
    {
        std::string describe_update(std::int64_t batches)
        {
            if (batches == 1)
                return "every batch";

            return SushiLog::format_text("the mean gradient of {} batches", batches);
        }

        std::int64_t learnable_scalars(SushiRuntime::span<const NN::StateEntry> entries) noexcept
        {
            std::int64_t total = 0;
            for (const NN::StateEntry& entry : entries)
            {
                if (entry.kind == NN::StateKind::Parameter)
                    total += entry.shape.num_elements();
            }
            return total;
        }
    } // namespace Apps
} // namespace SushiAI
