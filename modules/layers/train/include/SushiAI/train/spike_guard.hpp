/**************************************************************************/
/* spike_guard.hpp                                                        */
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
 * @file spike_guard.hpp
 * @brief Declares the detector that says when the loss of a run has left its recent range.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>

#include <SushiAI/failure/result.hpp>

namespace SushiAI
{
    namespace Train
    {
        /** @brief States when a SpikeGuard calls a loss a spike and when it ends a run. */
        struct SpikeGuardOptions
        {
            double sigma_threshold = 8.0;     /**< Deviations above the mean a spike exceeds. */
            double decay = 0.99;              /**< The weight the running moments keep per loss. */
            std::int64_t warmup_steps = 100;  /**< Healthy losses taken before one is judged. */
            std::int64_t max_consecutive = 5; /**< Spikes in a row that end the run. */
        };

        /** @brief Names what a SpikeGuard made of one loss. */
        enum class LossVerdict : std::uint8_t
        {
            Healthy, /**< Inside the recent range, or taken during the warmup. */
            Spike,   /**< Not finite, or above the mean by more than the threshold. */
        };

        /**
         * @class SpikeGuard
         * @brief Follows the mean and the deviation of the losses of a run and counts the
         *        spikes in a row; a spike leaves both moments as they were.
         */
        class SpikeGuard final
        {
            public:
                /**
                 * @brief Builds the detector.
                 * @return InvalidDescription for a threshold that is not positive and finite,
                 *         a decay outside (0, 1), a negative warmup or a limit below 1.
                 */
                [[nodiscard]] static Result<SpikeGuard> make(
                    const SpikeGuardOptions& options) noexcept;

                /** @brief Judges the loss of one step and counts it. */
                LossVerdict observe(double loss) noexcept;

                /** @brief Returns whether max_consecutive spikes have come in a row. */
                [[nodiscard]] bool should_stop() const noexcept;

                /** @brief Returns how many spikes have come in a row. */
                [[nodiscard]] std::int64_t consecutive() const noexcept;

                /** @brief Returns the running mean of the healthy losses; 0 before the first. */
                [[nodiscard]] double mean() const noexcept;

                /** @brief Returns the running deviation of the healthy losses. */
                [[nodiscard]] double deviation() const noexcept;

            private:
                /** @brief Keeps the options make() checked. */
                explicit SpikeGuard(const SpikeGuardOptions& options) noexcept;

                /** @brief Holds when a loss is a spike. */
                SpikeGuardOptions options_;

                /** @brief Holds the running mean of the healthy losses. */
                double mean_ = 0.0;

                /** @brief Holds the running variance of the healthy losses. */
                double variance_ = 0.0;

                /** @brief Counts the healthy losses taken. */
                std::int64_t healthy_ = 0;

                /** @brief Counts the spikes since the last healthy loss. */
                std::int64_t consecutive_ = 0;
        };
    } // namespace Train
} // namespace SushiAI
