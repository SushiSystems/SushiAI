/**************************************************************************/
/* metric_mean.cpp                                                        */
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
 * @file metric_mean.cpp
 * @brief Sums the loss and the metrics of the steps of an epoch and returns their means.
 * @author Mustafa Garip
 */

#include <SushiAI/train/metric_mean.hpp>

#include <SushiLog/text/text_format.hpp>

#include <SushiAI/failure/check.hpp>

namespace SushiAI
{
    namespace Train
    {
        MetricMean::Sum* MetricMean::find(std::string_view name) noexcept
        {
            for (std::size_t index = 0; index < names_; ++index)
            {
                if (sums_[index].first.name == name)
                    return &sums_[index];
            }

            return nullptr;
        }

        Status MetricMean::add(double loss, const Metrics& metrics) noexcept
        {
            std::size_t unseen = 0;
            for (const Metric& metric : metrics.all())
            {
                if (find(metric.name) == nullptr)
                    ++unseen;
            }

            SA_FAIL_IF(names_ + unseen > K_METRIC_CAPACITY, StatusCode::InvalidDescription,
                       "A step measured {} metrics the mean of the epoch does not hold yet, "
                       "but it holds {} of the {} it has room for",
                       unseen, names_, K_METRIC_CAPACITY);

            for (const Metric& metric : metrics.all())
            {
                Sum* sum = find(metric.name);
                if (sum == nullptr)
                {
                    sum = &sums_[names_++];
                    sum->first = metric;
                }

                sum->total += metric.value;
                ++sum->count;
            }

            loss_total_ += loss;
            ++steps_;
            return Status();
        }

        void MetricMean::reset() noexcept
        {
            sums_ = {};
            names_ = 0;
            loss_total_ = 0.0;
            steps_ = 0;
        }

        std::size_t MetricMean::count() const noexcept
        {
            return steps_;
        }

        double MetricMean::loss() const noexcept
        {
            if (steps_ == 0)
                return 0.0;

            return loss_total_ / static_cast<double>(steps_);
        }

        Metrics MetricMean::metrics() const noexcept
        {
            Metrics means;
            for (std::size_t index = 0; index < names_; ++index)
            {
                const Sum& sum = sums_[index];
                const Status added = means.add(
                    Metric{sum.first.name, sum.total / static_cast<double>(sum.count),
                           sum.first.is_fraction});
                SA_FATAL_IF(!added.is_ok(), "The mean of '{}' could not be listed: {}",
                            sum.first.name, added.message());
            }

            return means;
        }
    } // namespace Train
} // namespace SushiAI
