/**************************************************************************/
/* lifecycle_sections.cpp                                                 */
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
 * @file lifecycle_sections.cpp
 * @brief Reads the training-file keys that shape the life of a run.
 * @author Mustafa Garip
 */

#include <SushiAI/train/lifecycle_sections.hpp>

#include <cstddef>
#include <cstdint>
#include <iterator>
#include <utility>

#include <SushiLog/text/text_format.hpp>

#include <SushiAI/config/section_reader.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiAI/train/metric_goal.hpp>
#include <SushiAI/train/metric_sink.hpp>

namespace SushiAI
{
    namespace Train
    {
        namespace
        {
            /** @brief Lists the keys the 'early_stopping' object may carry. */
            constexpr std::string_view K_EARLY_STOPPING_KEYS[] = {
                "metric", "split", "mode", "patience", "min_delta",
            };

            /** @brief Lists the keys the 'checkpoint_policy' object may carry. */
            constexpr std::string_view K_CHECKPOINT_POLICY_KEYS[] = {
                "directory", "metric", "split", "mode", "save_last", "save_best", "keep_top_k",
            };

            /** @brief Lists the keys the 'spike_guard' object may carry. */
            constexpr std::string_view K_SPIKE_GUARD_KEYS[] = {
                "sigma_threshold", "decay", "warmup_steps", "max_consecutive",
            };

            /** @brief Lists the keys an entry of 'metric_sinks' may carry. */
            constexpr std::string_view K_METRIC_SINK_KEYS[] = {"type", "path"};

            /** @brief Returns @p text resolved against @p base unless it is absolute. */
            [[nodiscard]] std::filesystem::path resolve(const std::filesystem::path& base,
                                                        const std::string& text)
            {
                const std::filesystem::path spelled(text);
                if (spelled.is_absolute())
                    return spelled;

                return base / spelled;
            }

            /** @brief Reads the whole number @p key of the section into @p value, if stated. */
            [[nodiscard]] Status read_optional_whole(const Config::SectionReader& reader,
                                                     std::string_view key, std::int64_t& value)
            {
                if (!reader.has(key))
                    return Status();

                SA_TRY_ASSIGN(const Config::Value* const member, reader.find(key));
                SA_TRY_ASSIGN(value, Config::read_whole(*member, reader.member(key)));
                return Status();
            }

            /** @brief Reads the real number @p key of the section into @p value, if stated. */
            [[nodiscard]] Status read_optional_real(const Config::SectionReader& reader,
                                                    std::string_view key, double& value)
            {
                if (!reader.has(key))
                    return Status();

                SA_TRY_ASSIGN(const Config::Value* const member, reader.find(key));
                SA_TRY_ASSIGN(value, Config::read_real(*member, reader.member(key)));
                return Status();
            }

            /** @brief Reads the boolean @p key of the section into @p value, if stated. */
            [[nodiscard]] Status read_optional_bool(const Config::SectionReader& reader,
                                                    std::string_view key, bool& value)
            {
                if (!reader.has(key))
                    return Status();

                SA_TRY_ASSIGN(const Config::Value* const member, reader.find(key));
                SA_TRY_ASSIGN(value, member->as_bool(reader.member(key)));
                return Status();
            }

            /** @brief Returns the string the section states under @p key. */
            [[nodiscard]] Result<std::string> read_text(const Config::SectionReader& reader,
                                                        std::string_view key)
            {
                SA_TRY_ASSIGN(const Config::Value* const member, reader.find(key));
                SA_TRY_ASSIGN(const std::string* const text,
                              Config::read_string(*member, reader.member(key)));
                return *text;
            }

            /**
             * @brief Reads 'metric', 'split' and 'mode' of the section.
             * @param goal Receives the direction: 'mode', or Minimise for an unstated one.
             * @return InvalidDescription for a 'split' that is no split, or for a metric
             *         other than the loss whose 'mode' is absent.
             */
            [[nodiscard]] Result<WatchedMetric> read_watched(const Config::SectionReader& reader,
                                                             bool has_validation,
                                                             MetricGoal& goal)
            {
                WatchedMetric watched;
                watched.split = has_validation ? MetricSplit::Validation : MetricSplit::Train;

                if (reader.has("split"))
                {
                    SA_TRY_ASSIGN(const std::string split, read_text(reader, "split"));
                    SA_FAIL_IF(split != K_TRAIN_SPLIT && split != K_VALIDATION_SPLIT,
                               StatusCode::InvalidDescription,
                               "{} is '{}', which is no split; write '{}' or '{}'",
                               reader.member("split"), split, K_TRAIN_SPLIT,
                               K_VALIDATION_SPLIT);
                    watched.split = split == K_TRAIN_SPLIT ? MetricSplit::Train
                                                           : MetricSplit::Validation;
                }

                if (reader.has("metric"))
                {
                    SA_TRY_ASSIGN(watched.name, read_text(reader, "metric"));
                }

                if (reader.has("mode"))
                {
                    SA_TRY_ASSIGN(const std::string mode, read_text(reader, "mode"));
                    const Result<MetricGoal> parsed = parse_metric_goal(mode);
                    SA_TRY(SA_ANNOTATE(parsed.status(), "{}", reader.member("mode")));
                    goal = parsed.value();
                    return watched;
                }

                SA_FAIL_IF(watched.name != K_LOSS_COLUMN, StatusCode::InvalidDescription,
                           "{} is '{}', and only the loss is known to get better as it "
                           "falls; state 'mode' as 'min' or 'max'",
                           reader.member("metric"), watched.name);

                goal = MetricGoal::Minimise;
                return watched;
            }

            /** @brief Reads a stated 'early_stopping'; an allocation throw escapes. */
            [[nodiscard]] Result<std::optional<EarlyStoppingSection>> read_stopping(
                const Config::Value& section, bool has_validation)
            {
                const Config::SectionReader reader(section, K_EARLY_STOPPING_KEY);
                SA_TRY(reader.check_object());
                SA_TRY(reader.check_keys(Config::KeySpan(K_EARLY_STOPPING_KEYS,
                                                         std::size(K_EARLY_STOPPING_KEYS))));

                EarlyStoppingSection read;
                SA_TRY_ASSIGN(read.watched,
                              read_watched(reader, has_validation, read.options.goal));
                SA_TRY(read_optional_whole(reader, "patience", read.options.patience));
                SA_TRY(read_optional_real(reader, "min_delta", read.options.min_delta));

                return std::optional<EarlyStoppingSection>(std::move(read));
            }

            /** @brief Reads a stated 'checkpoint_policy'; an allocation throw escapes. */
            [[nodiscard]] Result<std::optional<CheckpointPolicySection>> read_policy(
                const Config::Value& section, const std::filesystem::path& base,
                bool has_validation)
            {
                const Config::SectionReader reader(section, K_CHECKPOINT_POLICY_KEY);
                SA_TRY(reader.check_object());
                SA_TRY(reader.check_keys(Config::KeySpan(K_CHECKPOINT_POLICY_KEYS,
                                                         std::size(K_CHECKPOINT_POLICY_KEYS))));

                CheckpointPolicySection read;
                SA_TRY_ASSIGN(const std::string directory, read_text(reader, "directory"));
                read.options.directory = resolve(base, directory);
                SA_TRY_ASSIGN(read.watched,
                              read_watched(reader, has_validation, read.options.goal));
                SA_TRY(read_optional_bool(reader, "save_last", read.options.save_last));
                SA_TRY(read_optional_bool(reader, "save_best", read.options.save_best));
                SA_TRY(read_optional_whole(reader, "keep_top_k", read.options.keep_top_k));

                return std::optional<CheckpointPolicySection>(std::move(read));
            }

            /** @brief Reads a stated 'spike_guard'; an allocation throw escapes. */
            [[nodiscard]] Result<std::optional<SpikeGuardOptions>> read_guard(
                const Config::Value& section)
            {
                const Config::SectionReader reader(section, K_SPIKE_GUARD_KEY);
                SA_TRY(reader.check_object());
                SA_TRY(reader.check_keys(Config::KeySpan(K_SPIKE_GUARD_KEYS,
                                                         std::size(K_SPIKE_GUARD_KEYS))));

                SpikeGuardOptions options;
                SA_TRY(read_optional_real(reader, "sigma_threshold", options.sigma_threshold));
                SA_TRY(read_optional_real(reader, "decay", options.decay));
                SA_TRY(read_optional_whole(reader, "warmup_steps", options.warmup_steps));
                SA_TRY(read_optional_whole(reader, "max_consecutive", options.max_consecutive));

                return std::optional<SpikeGuardOptions>(options);
            }

            /** @brief Reads a stated 'metric_sinks'; an allocation throw escapes. */
            [[nodiscard]] Result<std::vector<MetricSinkSection>> read_sinks(
                const Config::Value& section, const std::filesystem::path& base)
            {
                SA_TRY_ASSIGN(const std::vector<Config::Value>* const entries,
                              Config::read_array(section, K_METRIC_SINKS_KEY));

                std::vector<MetricSinkSection> sinks;
                sinks.reserve(entries->size());
                for (std::size_t index = 0; index < entries->size(); ++index)
                {
                    const std::string where = Config::entry_of(K_METRIC_SINKS_KEY, index);
                    const Config::SectionReader reader((*entries)[index], where);
                    SA_TRY(reader.check_object());
                    SA_TRY(reader.check_keys(Config::KeySpan(K_METRIC_SINK_KEYS,
                                                             std::size(K_METRIC_SINK_KEYS))));

                    MetricSinkSection sink;
                    SA_TRY_ASSIGN(sink.type, read_text(reader, "type"));
                    SA_TRY_ASSIGN(const std::string path, read_text(reader, "path"));
                    sink.path = resolve(base, path);

                    for (const MetricSinkSection& earlier : sinks)
                    {
                        SA_FAIL_IF(earlier.path == sink.path, StatusCode::InvalidDescription,
                                   "{} writes '{}', which an earlier entry writes as well",
                                   reader.member("path"), sink.path.generic_string());
                    }

                    sinks.push_back(std::move(sink));
                }

                return sinks;
            }
        } // namespace

        Result<std::optional<EarlyStoppingSection>> read_early_stopping_section(
            const Config::Value& section, bool has_validation) noexcept
        {
            if (section.is_null())
                return std::optional<EarlyStoppingSection>();

            return ::SushiAI::Detail::guard_value(::SushiAI::Detail::SeamPhase::Allocate, [&]()
            {
                return read_stopping(section, has_validation);
            });
        }

        Result<std::optional<CheckpointPolicySection>> read_checkpoint_policy_section(
            const Config::Value& section, const std::filesystem::path& base,
            bool has_validation) noexcept
        {
            if (section.is_null())
                return std::optional<CheckpointPolicySection>();

            return ::SushiAI::Detail::guard_value(::SushiAI::Detail::SeamPhase::Allocate, [&]()
            {
                return read_policy(section, base, has_validation);
            });
        }

        Result<std::optional<SpikeGuardOptions>> read_spike_guard_section(
            const Config::Value& section) noexcept
        {
            if (section.is_null())
                return std::optional<SpikeGuardOptions>();

            return ::SushiAI::Detail::guard_value(::SushiAI::Detail::SeamPhase::Allocate,
                                                  [&section]() { return read_guard(section); });
        }

        Result<std::vector<MetricSinkSection>> read_metric_sinks_section(
            const Config::Value& section, const std::filesystem::path& base) noexcept
        {
            if (section.is_null())
                return std::vector<MetricSinkSection>();

            return ::SushiAI::Detail::guard_value(::SushiAI::Detail::SeamPhase::Allocate, [&]()
            {
                return read_sinks(section, base);
            });
        }
    } // namespace Train
} // namespace SushiAI
