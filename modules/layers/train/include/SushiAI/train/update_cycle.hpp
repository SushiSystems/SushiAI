/**************************************************************************/
/* update_cycle.hpp                                                       */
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
 * @file update_cycle.hpp
 * @brief Declares the counter that says which batch of an epoch closes an update.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>

#include <SushiAI/failure/status.hpp>

namespace SushiAI
{
    namespace Train
    {
        /**
         * @brief Checks that an update can read @p batches_per_update batches.
         * @return Success, or InvalidDescription for 0.
         */
        [[nodiscard]] Status check_batches_per_update(std::size_t batches_per_update) noexcept;

        /**
         * @class UpdateCycle
         * @brief Counts the batches an update has read and says when the update closes.
         */
        class UpdateCycle final
        {
            public:
                /**
                 * @brief Stores how many batches one update reads at most.
                 * @pre check_batches_per_update(batches_per_update) returned success; a
                 *      count of 0 stops the process.
                 */
                explicit UpdateCycle(std::size_t batches_per_update) noexcept;

                /** @brief Returns whether the next batch is the first its update reads. */
                [[nodiscard]] bool opens_update() const noexcept { return pending_ == 0; }

                /**
                 * @brief Counts one batch and says whether an update closes behind it.
                 * @param ends_epoch Whether the batch is the last of its epoch, which closes
                 *                   an update over the batches the epoch leaves over.
                 * @return True for the batch that fills the count and for one that ends an
                 *         epoch; the count starts again behind either.
                 */
                [[nodiscard]] bool closes_update(bool ends_epoch) noexcept;

                /** @brief Returns how many batches the open update has read. */
                [[nodiscard]] std::size_t pending() const noexcept { return pending_; }

                /** @brief Returns how many batches one update reads at most. */
                [[nodiscard]] std::size_t batches_per_update() const noexcept
                {
                    return batches_per_update_;
                }

            private:
                /// @brief The batches one update reads at most; positive.
                std::size_t batches_per_update_;
                /// @brief The batches the open update has read.
                std::size_t pending_ = 0;
        };

    } // namespace Train
} // namespace SushiAI
