/**************************************************************************/
/* lifecycle_sections.hpp                                                 */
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
 * @file lifecycle_sections.hpp
 * @brief Declares the readers of the training-file keys that shape the life of a run.
 * @author Mustafa Garip
 */

#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/train/checkpoint_policy.hpp>
#include <SushiAI/train/early_stopping.hpp>
#include <SushiAI/train/spike_guard.hpp>
#include <SushiAI/train/watched_metric.hpp>

namespace SushiAI
{
    namespace Train
    {
        /** @brief Names the training-file key that asks for a SpikeGuard. */
        inline constexpr std::string_view K_SPIKE_GUARD_KEY = "spike_guard";

        /** @brief Names the training-file key that lists the metric sinks of a run. */
        inline constexpr std::string_view K_METRIC_SINKS_KEY = "metric_sinks";

        /** @brief Holds what the 'early_stopping' object of a training file states. */
        struct EarlyStoppingSection
        {
            WatchedMetric watched;        /**< The value the counter is given. */
            EarlyStoppingOptions options; /**< When the counter ends the run. */
        };

        /** @brief Holds what the 'checkpoint_policy' object of a training file states. */
        struct CheckpointPolicySection
        {
            WatchedMetric watched;           /**< The value the policy is given. */
            CheckpointPolicyOptions options; /**< Which files the policy writes. */
        };

        /** @brief Holds one entry of the 'metric_sinks' array of a training file. */
        struct MetricSinkSection
        {
            std::string type;           /**< A type of K_METRIC_SINK_REGISTRY. */
            std::filesystem::path path; /**< The file the sink writes. */
        };

        /**
         * @brief Reads the 'early_stopping' object: metric, split, mode, patience, min_delta.
         * @param has_validation Whether the file has 'validation', the default split then.
         * @return Nothing for a null value; InvalidDescription for a key it does not know, a
         *         value of the wrong kind, or a metric other than "loss" without a 'mode'.
         */
        [[nodiscard]] Result<std::optional<EarlyStoppingSection>> read_early_stopping_section(
            const Config::Value& section, bool has_validation) noexcept;

        /**
         * @brief Reads the 'checkpoint_policy' object: directory, metric, split, mode,
         *        save_last, save_best, keep_top_k.
         * @param base The directory a relative 'directory' resolves against.
         * @return Nothing for a null value; InvalidDescription as for 'early_stopping', or
         *         for an absent 'directory'.
         */
        [[nodiscard]] Result<std::optional<CheckpointPolicySection>>
        read_checkpoint_policy_section(const Config::Value& section,
                                       const std::filesystem::path& base,
                                       bool has_validation) noexcept;

        /**
         * @brief Reads the 'spike_guard' object: sigma_threshold, decay, warmup_steps,
         *        max_consecutive.
         * @return Nothing for a null value; InvalidDescription for a key it does not know or
         *         a value of the wrong kind.
         */
        [[nodiscard]] Result<std::optional<SpikeGuardOptions>> read_spike_guard_section(
            const Config::Value& section) noexcept;

        /**
         * @brief Reads the 'metric_sinks' array of objects, each with a type and a path.
         * @param base The directory a relative 'path' resolves against.
         * @return The entries, none for a null value; InvalidDescription for another kind of
         *         value, an entry without both keys, or a path two entries share.
         */
        [[nodiscard]] Result<std::vector<MetricSinkSection>> read_metric_sinks_section(
            const Config::Value& section, const std::filesystem::path& base) noexcept;
    } // namespace Train
} // namespace SushiAI
