/**************************************************************************/
/* metric_mean.hpp                                                        */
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
 * @file metric_mean.hpp
 * @brief Declares the mean of the loss and of each metric over the steps of an epoch.
 * @author Mustafa Garip
 */

#pragma once

#include <array>
#include <cstddef>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/train/metrics.hpp>

namespace SushiAI
{
    namespace Train
    {
        /**
         * @class MetricMean
         * @brief Sums the loss and each named metric of the steps it is given and returns
         *        their means; a metric is averaged over the steps that measured it.
         */
        class MetricMean final
        {
            public:
                /**
                 * @brief Adds the loss and the metrics of one step.
                 * @return InvalidDescription, with the sums unchanged, when the step names a
                 *         metric the K_METRIC_CAPACITY names held leave no room for.
                 */
                [[nodiscard]] Status add(double loss, const Metrics& metrics) noexcept;

                /** @brief Forgets every step. */
                void reset() noexcept;

                /** @brief Returns how many steps were added. */
                [[nodiscard]] std::size_t count() const noexcept;

                /** @brief Returns the mean loss of the steps added; 0 when none was. */
                [[nodiscard]] double loss() const noexcept;

                /**
                 * @brief Returns the mean of each metric, in the order it was first added.
                 * @return The means, each with the name and the fraction mark of its metric.
                 */
                [[nodiscard]] Metrics metrics() const noexcept;

            private:
                /** @brief Holds the sum of one metric and how many steps measured it. */
                struct Sum
                {
                    Metric first{};        /**< The name and the fraction mark; value unread. */
                    double total = 0.0;    /**< The sum of the values. */
                    std::size_t count = 0; /**< The steps that measured it. */
                };

                /** @brief Returns the sum called @p name, or null when none is. */
                [[nodiscard]] Sum* find(std::string_view name) noexcept;

                /** @brief Holds the sums; the first @c names_ are set. */
                std::array<Sum, K_METRIC_CAPACITY> sums_{};

                /** @brief Counts the metrics held. */
                std::size_t names_ = 0;

                /** @brief Holds the sum of the losses. */
                double loss_total_ = 0.0;

                /** @brief Counts the steps added. */
                std::size_t steps_ = 0;
        };
    } // namespace Train
} // namespace SushiAI
