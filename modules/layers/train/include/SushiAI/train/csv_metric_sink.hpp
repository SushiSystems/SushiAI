/**************************************************************************/
/* csv_metric_sink.hpp                                                    */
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
 * @file csv_metric_sink.hpp
 * @brief Declares the sink that writes each record of an epoch as one row of a CSV table.
 * @author Mustafa Garip
 */

#pragma once

#include <iosfwd>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/train/metric_sink.hpp>

namespace SushiAI
{
    namespace Train
    {
        /** @brief Names the sink type a training file spells for a CSV table. */
        inline constexpr std::string_view K_CSV_SINK_TYPE = "csv";

        /**
         * @class CSVMetricSink
         * @brief Writes a record as one row under the columns split, epoch, updates, loss and
         *        one per metric name it was built with; a value a record lacks, and one that is
         *        not finite, is left empty.
         */
        class CSVMetricSink final : public MetricSink
        {
            public:
                /**
                 * @brief Builds the sink and, for a fresh start, writes the heading row.
                 * @param out Outlives the sink.
                 * @param metric_names The columns behind the loss, in order.
                 * @return InvalidDescription for a name that is empty, repeated, a fixed
                 *         column or holds a comma, a quote or a line break; InvalidFile when
                 *         the stream refuses the heading.
                 */
                [[nodiscard]] static Result<std::unique_ptr<CSVMetricSink>> make(
                    std::ostream& out, SushiRuntime::span<const std::string_view> metric_names,
                    SinkStart start) noexcept;

                /**
                 * @brief Writes @p record as one row and flushes it.
                 * @return InvalidDescription for a metric that has no column; InvalidFile
                 *         when the stream refuses the row.
                 */
                [[nodiscard]] Status write(const MetricRecord& record) noexcept override;

            private:
                /** @brief Keeps the stream and the columns make() checked. */
                CSVMetricSink(std::ostream& out, std::vector<std::string> columns) noexcept;

                /** @brief Holds the stream every row goes to; not owned. */
                std::ostream* out_;

                /** @brief Holds the metric columns, in order. */
                std::vector<std::string> columns_;
        };

        /**
         * @brief Builds a CSVMetricSink over @p out.
         * @return What CSVMetricSink::make() returns, as the interface.
         */
        [[nodiscard]] Result<std::unique_ptr<MetricSink>> make_csv_metric_sink(
            std::ostream& out, SushiRuntime::span<const std::string_view> metric_names,
            SinkStart start) noexcept;
    } // namespace Train
} // namespace SushiAI
