/**************************************************************************/
/* watched_metric.hpp                                                     */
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
 * @file watched_metric.hpp
 * @brief Declares the metric of an epoch a run watches, and what an epoch measured.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/train/metric_sink.hpp>
#include <SushiAI/train/metrics.hpp>

namespace SushiAI
{
    namespace Train
    {
        /** @brief Names the batches of an epoch a watched metric is read from. */
        enum class MetricSplit : std::uint8_t
        {
            Train,      /**< The batches the epoch trained on; holds the loss. */
            Validation, /**< The batches the epoch only evaluated; holds no loss. */
        };

        /** @brief Returns K_TRAIN_SPLIT or K_VALIDATION_SPLIT. */
        [[nodiscard]] std::string_view split_name(MetricSplit split) noexcept;

        /** @brief Names one value of an epoch. */
        struct WatchedMetric
        {
            std::string name = std::string(K_LOSS_COLUMN); /**< "loss" or a metric's name. */
            MetricSplit split = MetricSplit::Train;         /**< Where it is read from. */
        };

        /** @brief Holds what the splits of one epoch measured. */
        struct EpochMetrics
        {
            std::int64_t epoch = 0;   /**< The epoch of the training, from 1. */
            std::int64_t updates = 0; /**< The updates the run has finished. */
            double train_loss = 0.0;  /**< The mean loss of the batches trained on. */
            SushiRuntime::span<const Metric> train{}; /**< The mean of each training metric. */
            /** @brief Holds the mean of each validation metric; nothing for an epoch with none. */
            std::optional<SushiRuntime::span<const Metric>> validation;
        };

        /**
         * @brief Checks that a run can read @p watched at the end of an epoch.
         * @param metric_names The metrics the objective of the run measures.
         * @param has_validation Whether the run evaluates a validation split.
         * @return InvalidDescription for the validation split of a run without one, for the
         *         loss of the validation split, or for a name the objective does not measure.
         */
        [[nodiscard]] Status check_watched_metric(
            const WatchedMetric& watched, SushiRuntime::span<const std::string_view> metric_names,
            bool has_validation) noexcept;

        /**
         * @brief Returns the value of @p watched in @p epoch.
         * @return The value; nothing for the validation split of an epoch that ran none;
         *         InvalidDescription, listing what the split holds, for a name it lacks.
         */
        [[nodiscard]] Result<std::optional<double>> watched_value(
            const EpochMetrics& epoch, const WatchedMetric& watched) noexcept;
    } // namespace Train
} // namespace SushiAI
