/**************************************************************************/
/* rate_schedule.hpp                                                      */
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
 * @file rate_schedule.hpp
 * @brief Declares the interface of the learning-rate schedule a run holds.
 * @author Mustafa Garip
 * @see docs/design/TRAINING_ENGINE/OPTIMIZERS_AND_SCHEDULES.md
 */

#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>

namespace SushiAI
{
    namespace Optim
    {
        /**
         * @class RateSchedule
         * @brief Gives the learning rate of every update of a run, whatever curve it follows.
         *
         * Updates are numbered from 1; iteration 0 is the state before any update.
         */
        class RateSchedule
        {
            public:
                virtual ~RateSchedule() = default;

                /**
                 * @brief Returns the learning rate of update @p iteration.
                 * @pre @p iteration is 0 or later; a negative one stops the process.
                 */
                [[nodiscard]] virtual double rate_at(std::int64_t iteration) const noexcept = 0;

                /** @brief Returns the rate the curve is scaled from, as its section states it. */
                [[nodiscard]] virtual double base_rate() const noexcept = 0;

                /** @brief Returns the "type" a schedule section states for this schedule. */
                [[nodiscard]] virtual std::string_view type_name() const noexcept = 0;

                /** @brief Returns the line a run prints for this schedule. */
                [[nodiscard]] virtual std::string describe() const noexcept = 0;

                /**
                 * @brief Writes this schedule as the schedule section of a training file.
                 * @return The "schedule" object with its "type" and every key.
                 */
                [[nodiscard]] virtual Result<Config::Value> to_config() const noexcept = 0;
        };

    } // namespace Optim
} // namespace SushiAI
