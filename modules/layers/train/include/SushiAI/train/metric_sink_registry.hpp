/**************************************************************************/
/* metric_sink_registry.hpp                                               */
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
 * @file metric_sink_registry.hpp
 * @brief Declares the table of the metric sinks a training file may name, by type.
 * @author Mustafa Garip
 */

#pragma once

#include <array>
#include <iosfwd>
#include <memory>
#include <string_view>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/train/csv_metric_sink.hpp>
#include <SushiAI/train/jsonl_metric_sink.hpp>
#include <SushiAI/train/metric_sink.hpp>

namespace SushiAI
{
    namespace Train
    {
        /**
         * @brief Builds one sink over a stream.
         * @param out Outlives the sink.
         * @param metric_names Every metric a record may carry, in order.
         * @return The sink, never null, or the failure that refused it.
         */
        using MetricSinkFactory = Result<std::unique_ptr<MetricSink>> (*)(
            std::ostream& out, SushiRuntime::span<const std::string_view> metric_names,
            SinkStart start) noexcept;

        /** @brief One row of @ref K_METRIC_SINK_REGISTRY. */
        struct MetricSinkEntry
        {
            /** @brief The "type" an entry of 'metric_sinks' spells. */
            std::string_view type;

            /** @brief What builds it. */
            MetricSinkFactory make;
        };

        /** @brief Lists the sinks an entry of 'metric_sinks' may name, by type. */
        inline constexpr std::array<MetricSinkEntry, 2> K_METRIC_SINK_REGISTRY = {{
            {K_JSONL_SINK_TYPE, &make_jsonl_metric_sink},
            {K_CSV_SINK_TYPE, &make_csv_metric_sink},
        }};

        /**
         * @brief Returns the row of @p type.
         * @return The row, never null, or InvalidDescription naming @p type and every type
         *         the table holds.
         */
        [[nodiscard]] Result<const MetricSinkEntry*> find_metric_sink(
            std::string_view type) noexcept;
    } // namespace Train
} // namespace SushiAI
