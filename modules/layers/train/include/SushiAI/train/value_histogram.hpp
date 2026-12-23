/**************************************************************************/
/* value_histogram.hpp                                                    */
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
 * @file value_histogram.hpp
 * @brief Declares the statistics a calibration keeps of one activation.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <vector>

namespace SushiAI
{
    namespace Train
    {
        /** @brief Names how a calibration turns statistics into a range. */
        enum class RangeMethod : std::uint8_t
        {
            MinMax,     /**< @brief The smallest and largest value seen. */
            Percentile, /**< @brief The values a stated share of samples stays within. */
        };

        /** @brief The two ends of an activation's range. */
        struct ValueRange
        {
            double low = 0.0;  /**< @brief The lower end. */
            double high = 0.0; /**< @brief The upper end. */
        };

        /**
         * @class ValueHistogram
         * @brief Counts values in bins that widen to hold every value added.
         */
        class ValueHistogram final
        {
            public:
                /** @brief The number of bins. */
                static constexpr std::size_t K_BINS = 2048;

                /** @brief Counts @p values, widening the bins when one falls outside. */
                void add(const std::vector<double>& values) noexcept;

                /**
                 * @brief Returns the range of @p method; a percentile cuts 100 - @p percentile
                 *        percent at each end.
                 * @pre A value has been added.
                 */
                [[nodiscard]] ValueRange range(RangeMethod method,
                                               double percentile) const noexcept;

                /** @brief Returns how many values were added. */
                [[nodiscard]] std::int64_t count() const noexcept;

            private:
                /** @brief Returns the bin of @p value within the current ends. */
                [[nodiscard]] std::size_t bin_of(double value) const noexcept;

                /** @brief Moves every count into bins over @p low to @p high. */
                void widen(double low, double high) noexcept;

                /** @brief Returns the value below which @p share of the samples falls. */
                [[nodiscard]] double quantile(double share) const noexcept;

                std::vector<std::int64_t> bins_ = std::vector<std::int64_t>(K_BINS, 0);
                double low_ = 0.0;
                double high_ = 0.0;
                std::int64_t count_ = 0;
        };

    } // namespace Train
} // namespace SushiAI
