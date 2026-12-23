/**************************************************************************/
/* epoch.hpp                                                              */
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
 * @file epoch.hpp
 * @brief Declares the interface of a dataset whose batches depend on the epoch.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>

namespace SushiAI
{
    namespace Data
    {
        class Dataset;

        /**
         * @class EpochAware
         * @brief The interface of a dataset whose batches depend on the epoch they are read in.
         * @see modules/core/data/README.md, section "The epoch of a read".
         */
        class EpochAware
        {
            public:
                virtual ~EpochAware() = default;

                /**
                 * @brief Makes every read that follows return a batch of @p epoch.
                 * @param epoch Counted from 0; a negative one stops the process.
                 * @pre No other thread is reading the dataset or calling this.
                 */
                virtual void begin_epoch(std::int64_t epoch) const noexcept = 0;

                /**
                 * @brief Tells the dataset how many epochs the run has, before its first epoch.
                 *
                 * A dataset with stages that close near the end of a run needs it; the others
                 * ignore it, which is what this does.
                 * @pre No other thread is reading the dataset or calling this.
                 */
                virtual void begin_run(std::int64_t epochs) const noexcept
                {
                    (void)epochs;
                }
        };

        /**
         * @brief Calls EpochAware::begin_epoch() on a dataset that implements it.
         *
         * A dataset that does not implement EpochAware is left as it is.
         * @pre What EpochAware::begin_epoch() states.
         */
        void begin_epoch(const Dataset& dataset, std::int64_t epoch) noexcept;

        /**
         * @brief Calls EpochAware::begin_run() on a dataset that implements it.
         * @pre What EpochAware::begin_run() states.
         */
        void begin_run(const Dataset& dataset, std::int64_t epochs) noexcept;

    } // namespace Data
} // namespace SushiAI
