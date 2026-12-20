/**************************************************************************/
/* update_cycle.cpp                                                       */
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
 * @file update_cycle.cpp
 * @brief Implements the counter that says which batch of an epoch closes an update.
 * @author Mustafa Garip
 */

#include <SushiAI/train/update_cycle.hpp>

#include <SushiAI/failure/check.hpp>

namespace SushiAI
{
    namespace Train
    {
        Status check_batches_per_update(std::size_t batches_per_update) noexcept
        {
            SA_FAIL_IF(batches_per_update == 0, StatusCode::InvalidDescription,
                       "An update reads at least one batch, but the count of batches per "
                       "update is 0");
            return Status();
        }

        UpdateCycle::UpdateCycle(std::size_t batches_per_update) noexcept
            : batches_per_update_(batches_per_update)
        {
            const Status checked = check_batches_per_update(batches_per_update);
            SA_FATAL_IF(!checked.is_ok(), "{}", checked.message());
        }

        bool UpdateCycle::closes_update(bool ends_epoch) noexcept
        {
            ++pending_;
            if (pending_ < batches_per_update_ && !ends_epoch)
                return false;

            pending_ = 0;
            return true;
        }

    } // namespace Train
} // namespace SushiAI
