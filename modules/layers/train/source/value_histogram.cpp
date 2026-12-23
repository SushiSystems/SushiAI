/**************************************************************************/
/* value_histogram.cpp                                                    */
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
 * @file value_histogram.cpp
 * @brief Counts activation values and reads ranges from the counts.
 * @author Mustafa Garip
 */

#include <SushiAI/train/value_histogram.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace SushiAI
{
    namespace Train
    {
        void ValueHistogram::add(const std::vector<double>& values) noexcept
        {
            if (values.empty())
                return;

            const auto ends = std::minmax_element(values.begin(), values.end());
            if (count_ == 0)
            {
                low_ = *ends.first;
                high_ = *ends.second;
            }
            else if (*ends.first < low_ || *ends.second > high_)
                widen(std::min(low_, *ends.first), std::max(high_, *ends.second));

            for (const double value : values)
                ++bins_[bin_of(value)];
            count_ += static_cast<std::int64_t>(values.size());
        }

        std::size_t ValueHistogram::bin_of(double value) const noexcept
        {
            if (!(high_ > low_))
                return 0;

            const double position = (value - low_) / (high_ - low_) * K_BINS;
            return std::min(static_cast<std::size_t>(std::max(position, 0.0)), K_BINS - 1);
        }

        void ValueHistogram::widen(double low, double high) noexcept
        {
            std::vector<std::int64_t> old = std::move(bins_);
            const double old_low = low_;
            const double width = (high_ - low_) / K_BINS;
            bins_.assign(K_BINS, 0);
            low_ = low;
            high_ = high;
            // Each old bin's count moves to the bin of its centre.
            for (std::size_t i = 0; i < K_BINS; ++i)
                bins_[bin_of(old_low + (static_cast<double>(i) + 0.5) * width)] += old[i];
        }

        double ValueHistogram::quantile(double share) const noexcept
        {
            const double wanted = share * static_cast<double>(count_);
            const double width = (high_ - low_) / K_BINS;
            double below = 0.0;
            for (std::size_t i = 0; i < K_BINS; ++i)
            {
                const double here = static_cast<double>(bins_[i]);
                if (below + here >= wanted && here > 0.0)
                    return low_ + (static_cast<double>(i) + (wanted - below) / here) * width;
                below += here;
            }

            return high_;
        }

        ValueRange ValueHistogram::range(RangeMethod method, double percentile) const noexcept
        {
            if (method == RangeMethod::MinMax)
                return ValueRange{low_, high_};

            const double cut = 1.0 - percentile / 100.0;
            return ValueRange{quantile(cut), quantile(1.0 - cut)};
        }

        std::int64_t ValueHistogram::count() const noexcept
        {
            return count_;
        }

    } // namespace Train
} // namespace SushiAI
