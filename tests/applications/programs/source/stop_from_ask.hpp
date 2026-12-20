/**************************************************************************/
/* stop_from_ask.hpp                                                      */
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
 * @file stop_from_ask.hpp
 * @brief Defines the stop request the program tests end a run with at a chosen update.
 * @author Mustafa Garip
 */

#pragma once

#include "stop_request.hpp"

namespace SushiAI::Apps::StopTest
{
    /** @brief Answers no until it has been asked a stated number of times, then yes. */
    class StopFromAsk final : public StopRequest
    {
        public:
            /** @brief Stores the ask, counted from 1, that is the first to be answered yes. */
            explicit StopFromAsk(int first_yes) noexcept : first_yes_(first_yes)
            {

            }

            /** @brief Counts the ask and answers yes from the stated one on. */
            [[nodiscard]] bool is_requested() const noexcept override
            {
                ++asked_;
                return asked_ >= first_yes_;
            }

            /** @brief Returns how often the request was asked. */
            [[nodiscard]] int asked() const noexcept
            {
                return asked_;
            }

        private:
            /** @brief Holds the first ask that is answered yes. */
            int first_yes_;

            /** @brief Holds the asks so far. */
            mutable int asked_ = 0;
    };
} // namespace SushiAI::Apps::StopTest
