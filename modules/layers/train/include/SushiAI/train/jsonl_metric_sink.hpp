/**************************************************************************/
/* jsonl_metric_sink.hpp                                                  */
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
 * @file jsonl_metric_sink.hpp
 * @brief Declares the sink that writes each record of an epoch as one line of JSON.
 * @author Mustafa Garip
 */

#pragma once

#include <iosfwd>
#include <memory>
#include <string_view>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/train/metric_sink.hpp>

namespace SushiAI
{
    namespace Train
    {
        /** @brief Names the sink type a training file spells for one JSON object a line. */
        inline constexpr std::string_view K_JSONL_SINK_TYPE = "jsonl";

        /**
         * @class JSONLMetricSink
         * @brief Writes a record as one JSON object on one line: split, epoch, updates, the
         *        loss when the record has one, then each metric under its name.
         */
        class JSONLMetricSink final : public MetricSink
        {
            public:
                /** @brief Binds the stream every line goes to, which outlives the sink. */
                explicit JSONLMetricSink(std::ostream& out) noexcept;

                /**
                 * @brief Writes @p record as one line and flushes it.
                 * @return InvalidDescription for a metric named as a fixed member is or named
                 *         twice; InvalidFile when the stream refuses the line. A value that
                 *         is not finite is written as null.
                 */
                [[nodiscard]] Status write(const MetricRecord& record) noexcept override;

            private:
                /** @brief Holds the stream every line goes to; not owned. */
                std::ostream* out_;
        };

        /**
         * @brief Builds a JSONLMetricSink over @p out.
         * @param metric_names Unread: a line carries the names its record has.
         * @return The sink, never null, or OutOfMemory.
         */
        [[nodiscard]] Result<std::unique_ptr<MetricSink>> make_jsonl_metric_sink(
            std::ostream& out, SushiRuntime::span<const std::string_view> metric_names,
            SinkStart start) noexcept;
    } // namespace Train
} // namespace SushiAI
