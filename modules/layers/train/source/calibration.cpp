/**************************************************************************/
/* calibration.cpp                                                        */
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
 * @file calibration.cpp
 * @brief Implements temperature fitting and the calibration metrics.
 * @author Mustafa Garip
 */

#include <SushiAI/train/calibration.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <string_view>

#include <SushiAI/failure/status.hpp>

#include "logit_rows.hpp"

namespace SushiAI
{
    namespace Train
    {
        namespace
        {
            /** @brief Names the loss in a message. */
            constexpr std::string_view K_LOSS = "mean_negative_log_likelihood";

            /** @brief Names the fit in a message. */
            constexpr std::string_view K_FIT = "fit_temperature";

            /** @brief Names the calibration error in a message. */
            constexpr std::string_view K_ERROR = "expected_calibration_error";

            /** @brief Names the Brier score in a message. */
            constexpr std::string_view K_BRIER = "brier_score";

            /** @brief Holds (sqrt(5) - 1) / 2, the share of a golden-section bracket kept. */
            constexpr double K_KEPT_SHARE = 0.6180339887498949;

            /** @brief Holds the bins as an index. */
            constexpr std::size_t K_BINS = static_cast<std::size_t>(K_CALIBRATION_BINS);

            /** @brief Holds what the rows of one confidence bin add up to. */
            struct BinTotals
            {
                /** @brief Counts the rows of the bin that the logits get right. */
                double correct = 0.0;

                /** @brief Sums the confidence of the rows of the bin. */
                double confidence = 0.0;
            };

            /** @brief Returns the loss of checked rows at an inverse temperature. */
            [[nodiscard]] double loss_of(SushiRuntime::span<const float> logits,
                                         SushiRuntime::span<const std::int32_t> labels,
                                         std::size_t classes, double inverse_temperature) noexcept
            {
                double total = 0.0;

                for (std::size_t row = 0; row < labels.size(); ++row)
                {
                    const float* const values = logits.data() + row * classes;
                    const std::size_t best = Detail::row_argmax(values, classes);
                    const double excess =
                        Detail::exponential_excess(values, classes, best, inverse_temperature);
                    const double gap = static_cast<double>(values[best])
                                       - static_cast<double>(values[labels[row]]);

                    // The row's loss is ln(1 + excess) + b * (best logit - label logit).
                    total += std::log1p(excess) + inverse_temperature * gap;
                }

                return total / static_cast<double>(labels.size());
            }

            /** @brief Returns the loss of checked rows at temperature exp(@p log_temperature). */
            [[nodiscard]] double loss_at_log(SushiRuntime::span<const float> logits,
                                             SushiRuntime::span<const std::int32_t> labels,
                                             std::size_t classes, double log_temperature) noexcept
            {
                return loss_of(logits, labels, classes, std::exp(-log_temperature));
            }

            /** @brief Returns the bin of a confidence in [0, 1]; 1 is in the last bin. */
            [[nodiscard]] std::size_t bin_of(double confidence) noexcept
            {
                const std::size_t bin =
                    static_cast<std::size_t>(confidence * K_CALIBRATION_BINS);
                return std::min(bin, K_BINS - 1);
            }
        } // namespace

        Result<double> mean_negative_log_likelihood(SushiRuntime::span<const float> logits,
                                                    SushiRuntime::span<const std::int32_t> labels,
                                                    std::int64_t classes,
                                                    double temperature) noexcept
        {
            SA_TRY(Detail::check_logit_rows(logits, labels, classes, temperature, K_LOSS));

            return loss_of(logits, labels, static_cast<std::size_t>(classes), 1.0 / temperature);
        }

        Result<double> fit_temperature(SushiRuntime::span<const float> logits,
                                       SushiRuntime::span<const std::int32_t> labels,
                                       std::int64_t classes) noexcept
        {
            SA_TRY(Detail::check_logit_rows(logits, labels, classes, 1.0, K_FIT));

            const std::size_t width = static_cast<std::size_t>(classes);
            double low = std::log(K_MIN_TEMPERATURE);
            double high = std::log(K_MAX_TEMPERATURE);

            double left = high - K_KEPT_SHARE * (high - low);
            double right = low + K_KEPT_SHARE * (high - low);
            double left_loss = loss_at_log(logits, labels, width, left);
            double right_loss = loss_at_log(logits, labels, width, right);

            while (high - low > K_TEMPERATURE_LOG_TOLERANCE)
            {
                if (left_loss < right_loss)
                {
                    // The minimum is in [low, right]; the old left point is the new right point.
                    high = right;
                    right = left;
                    right_loss = left_loss;
                    left = high - K_KEPT_SHARE * (high - low);
                    left_loss = loss_at_log(logits, labels, width, left);
                }
                else
                {
                    // The minimum is in [left, high]; the old right point is the new left point.
                    low = left;
                    left = right;
                    left_loss = right_loss;
                    right = low + K_KEPT_SHARE * (high - low);
                    right_loss = loss_at_log(logits, labels, width, right);
                }
            }

            return std::exp((low + high) / 2.0);
        }

        Result<double> expected_calibration_error(SushiRuntime::span<const float> logits,
                                                  SushiRuntime::span<const std::int32_t> labels,
                                                  std::int64_t classes,
                                                  double temperature) noexcept
        {
            SA_TRY(Detail::check_logit_rows(logits, labels, classes, temperature, K_ERROR));

            const std::size_t width = static_cast<std::size_t>(classes);
            std::array<BinTotals, K_BINS> bins{};

            for (std::size_t row = 0; row < labels.size(); ++row)
            {
                const float* const values = logits.data() + row * width;
                const std::size_t best = Detail::row_argmax(values, width);

                // The best class adds 1 to the normaliser, so its probability is 1 / (1 + excess).
                const double confidence = 1.0 / (1.0 + Detail::exponential_excess(
                                                           values, width, best, 1.0 / temperature));

                BinTotals& bin = bins[bin_of(confidence)];
                bin.confidence += confidence;
                if (best == static_cast<std::size_t>(labels[row]))
                    bin.correct += 1.0;
            }

            // Rows of a bin times its accuracy gap is |correct - confidence sum|.
            double gap = 0.0;
            for (const BinTotals& bin : bins)
                gap += std::fabs(bin.correct - bin.confidence);

            return gap / static_cast<double>(labels.size());
        }

        Result<double> brier_score(SushiRuntime::span<const float> logits,
                                   SushiRuntime::span<const std::int32_t> labels,
                                   std::int64_t classes, double temperature) noexcept
        {
            SA_TRY(Detail::check_logit_rows(logits, labels, classes, temperature, K_BRIER));

            const std::size_t width = static_cast<std::size_t>(classes);
            const double inverse = 1.0 / temperature;
            double total = 0.0;

            for (std::size_t row = 0; row < labels.size(); ++row)
            {
                const float* const values = logits.data() + row * width;
                const std::size_t best = Detail::row_argmax(values, width);
                const double normaliser =
                    1.0 + Detail::exponential_excess(values, width, best, inverse);
                const double top = static_cast<double>(values[best]);

                for (std::size_t j = 0; j < width; ++j)
                {
                    const double probability =
                        std::exp(inverse * (static_cast<double>(values[j]) - top)) / normaliser;
                    const double target = j == static_cast<std::size_t>(labels[row]) ? 1.0 : 0.0;
                    total += (probability - target) * (probability - target);
                }
            }

            return total / static_cast<double>(labels.size());
        }
    } // namespace Train
} // namespace SushiAI
