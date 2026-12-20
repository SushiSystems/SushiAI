/**************************************************************************/
/* watched_metric.cpp                                                     */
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
 * @file watched_metric.cpp
 * @brief Checks a watched metric against a run and reads its value from an epoch.
 * @author Mustafa Garip
 */

#include <SushiAI/train/watched_metric.hpp>

#include <algorithm>
#include <vector>

#include <SushiLog/text/text_format.hpp>

#include <SushiAI/config/section_reader.hpp>
#include <SushiAI/seam/seam.hpp>

namespace SushiAI
{
    namespace Train
    {
        namespace
        {
            /** @brief Returns @p names, each in quotes, comma separated, or "none". */
            [[nodiscard]] std::string list_names(SushiRuntime::span<const std::string_view> names)
            {
                if (names.empty())
                    return "none";

                return Config::list_quoted(names);
            }

            /** @brief Returns the names of @p metrics as list_names() spells them. */
            [[nodiscard]] std::string list_names(SushiRuntime::span<const Metric> metrics)
            {
                std::vector<std::string_view> names;
                names.reserve(metrics.size());
                for (const Metric& metric : metrics)
                    names.push_back(metric.name);

                return list_names(
                    SushiRuntime::span<const std::string_view>(names.data(), names.size()));
            }

            /** @brief Returns the value @p metrics hold under @p name, or the refusal. */
            [[nodiscard]] Result<std::optional<double>> find_value(
                SushiRuntime::span<const Metric> metrics, const WatchedMetric& watched)
            {
                const auto held = std::find_if(metrics.begin(), metrics.end(),
                                               [&watched](const Metric& metric)
                {
                    return metric.name == watched.name;
                });

                SA_FAIL_IF(held == metrics.end(), StatusCode::InvalidDescription,
                           "the {} split of this epoch measured no '{}'; it holds: {}",
                           split_name(watched.split), watched.name, list_names(metrics));

                return std::optional<double>(held->value);
            }
        } // namespace

        std::string_view split_name(MetricSplit split) noexcept
        {
            return split == MetricSplit::Train ? K_TRAIN_SPLIT : K_VALIDATION_SPLIT;
        }

        Status check_watched_metric(const WatchedMetric& watched,
                                    SushiRuntime::span<const std::string_view> metric_names,
                                    bool has_validation) noexcept
        {
            return ::SushiAI::Detail::guard(::SushiAI::Detail::SeamPhase::Allocate,
                                            [&]() -> Status
            {
                const bool validated = watched.split == MetricSplit::Validation;
                SA_FAIL_IF(validated && !has_validation, StatusCode::InvalidDescription,
                           "'{}' is read from the validation split, but the training file "
                           "has no 'validation'; add one or set 'split' to 'train'",
                           watched.name);

                const bool is_loss = watched.name == K_LOSS_COLUMN;
                SA_FAIL_IF(validated && is_loss, StatusCode::InvalidDescription,
                           "the validation split measures no loss; watch one of {} there, or "
                           "set 'split' to 'train'",
                           list_names(metric_names));

                if (is_loss)
                    return Status();

                SA_FAIL_IF(std::find(metric_names.begin(), metric_names.end(), watched.name)
                               == metric_names.end(),
                           StatusCode::InvalidDescription,
                           "the objective of this run measures no '{}'; it measures: {}, and "
                           "the training split also holds 'loss'",
                           watched.name, list_names(metric_names));

                return Status();
            });
        }

        Result<std::optional<double>> watched_value(const EpochMetrics& epoch,
                                                    const WatchedMetric& watched) noexcept
        {
            return ::SushiAI::Detail::guard_value(
                ::SushiAI::Detail::SeamPhase::Allocate,
                [&]() -> Result<std::optional<double>>
            {
                if (watched.split == MetricSplit::Validation)
                {
                    if (!epoch.validation)
                        return std::optional<double>();

                    return find_value(*epoch.validation, watched);
                }

                if (watched.name == K_LOSS_COLUMN)
                    return std::optional<double>(epoch.train_loss);

                return find_value(epoch.train, watched);
            });
        }
    } // namespace Train
} // namespace SushiAI
