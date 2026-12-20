/**************************************************************************/
/* rate_sweep.hpp                                                         */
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
 * @file rate_sweep.hpp
 * @brief Declares the rates of a learning-rate range test and when it ends.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>

#include <SushiAI/failure/status.hpp>

namespace SushiAI
{
    namespace Train
    {
        /** @brief States the rates a range test steps through and when it ends early. */
        struct RateSweepOptions
        {
            double min_rate = 1e-7;    /**< The rate of the first step. */
            double max_rate = 10.0;    /**< The rate of the last step. */
            std::int64_t steps = 100;  /**< The steps the sweep takes at most. */
            double smoothing = 0.98;   /**< The weight the smoothed loss keeps per step. */
            double stop_factor = 4.0;  /**< Times the lowest smoothed loss that ends the sweep. */
        };

        /**
         * @brief Checks the options of a range test.
         * @return Success, or InvalidDescription for a first rate that is not positive, a last
         *         rate not above it, fewer than two steps, a smoothing outside [0, 1) or a
         *         stop factor not above 1.
         */
        [[nodiscard]] Status check_rate_sweep(const RateSweepOptions& options) noexcept;

        /**
         * @brief Returns the rate of step @p step: the first rate times the ratio of the last
         *        to the first, raised to the share of the sweep behind the step.
         * @pre check_rate_sweep(options) is ok and @p step lies in [0, options.steps).
         * @return options.min_rate at step 0 and options.max_rate at the last step, exactly.
         */
        [[nodiscard]] double sweep_rate_at(const RateSweepOptions& options,
                                           std::int64_t step) noexcept;
    } // namespace Train
} // namespace SushiAI
