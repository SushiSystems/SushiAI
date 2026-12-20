/**************************************************************************/
/* loss_curve.hpp                                                         */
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
 * @file loss_curve.hpp
 * @brief Declares the points of a range test, the smoothing of its loss and the rate it
 *        suggests.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <optional>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/failure/result.hpp>

namespace SushiAI
{
    namespace Train
    {
        /** @brief Holds one step of a range test. */
        struct SweepPoint
        {
            double rate = 0.0;     /**< The learning rate of the step. */
            double loss = 0.0;     /**< The loss the step measured. */
            double smoothed = 0.0; /**< The smoothed loss after the step. */
        };

        /**
         * @class LossSmoother
         * @brief Keeps an exponential average of the losses it is given, corrected for the
         *        zero it starts from.
         */
        class LossSmoother final
        {
            public:
                /**
                 * @brief Builds a smoother that keeps @p decay of its average per loss.
                 * @pre @p decay lies in [0, 1).
                 */
                explicit LossSmoother(double decay) noexcept;

                /**
                 * @brief Takes @p loss into the average.
                 * @return The average divided by 1 - decay^n after n losses, which is
                 *         @p loss itself for the first one.
                 */
                double add(double loss) noexcept;

            private:
                double decay_;            /**< The weight the average keeps per loss. */
                double average_ = 0.0;    /**< The uncorrected average. */
                double remainder_ = 1.0;  /**< decay^n after n losses. */
        };

        /** @brief Holds the rates a range test points at. */
        struct RateSuggestion
        {
            double steepest_rate = 0.0; /**< Where the smoothed loss falls fastest. */
            double lowest_rate = 0.0;   /**< Where the smoothed loss is lowest. */
            double base_rate = 0.0;     /**< The rate suggested for a run. */
        };

        /**
         * @brief Returns the index of the lowest smoothed loss, the first of equals.
         * @pre @p points is not empty.
         */
        [[nodiscard]] std::size_t lowest_point(
            SushiRuntime::span<const SweepPoint> points) noexcept;

        /**
         * @brief Finds where the smoothed loss falls fastest per unit of the logarithm of the
         *        rate, among the steps up to the lowest point.
         * @return The index of the point the steepest fall starts at, or nothing when no step
         *         up to the lowest point falls.
         */
        [[nodiscard]] std::optional<std::size_t> steepest_point(
            SushiRuntime::span<const SweepPoint> points) noexcept;

        /**
         * @brief Suggests a rate from the points of a range test.
         * @return The steepest and the lowest rate, with base_rate the smaller of the
         *         steepest rate and a tenth of the lowest; InvalidDescription for fewer than
         *         three points and for a smoothed loss that never falls.
         */
        [[nodiscard]] Result<RateSuggestion> suggest_rate(
            SushiRuntime::span<const SweepPoint> points) noexcept;
    } // namespace Train
} // namespace SushiAI
