/**************************************************************************/
/* csv_metric_sink.cpp                                                    */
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
 * @file csv_metric_sink.cpp
 * @brief Writes each record of an epoch as one row of a CSV table.
 * @author Mustafa Garip
 */

#include <SushiAI/train/csv_metric_sink.hpp>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <ostream>
#include <utility>

#include <SushiLog/text/text_format.hpp>

#include <SushiAI/seam/seam.hpp>

namespace SushiAI
{
    namespace Train
    {
        namespace
        {
            /** @brief Lists the columns every table starts with. */
            constexpr std::string_view K_FIXED_COLUMNS[] = {"split", "epoch", "updates",
                                                            K_LOSS_COLUMN};

            /** @brief Holds the characters a double takes at most in its shortest spelling. */
            constexpr std::size_t K_NUMBER_CAPACITY = 32;

            /**
             * @brief Appends the shortest decimal spelling that parses back to @p value, and
             *        nothing for a value that is not finite.
             */
            void append_real(std::string& row, double value)
            {
                if (!std::isfinite(value))
                    return;

                char digits[K_NUMBER_CAPACITY];
                const std::to_chars_result end =
                    std::to_chars(digits, digits + K_NUMBER_CAPACITY, value);
                row.append(digits, static_cast<std::size_t>(end.ptr - digits));
            }

            /** @brief Returns whether @p name is one of the fixed columns. */
            [[nodiscard]] bool is_fixed_column(std::string_view name) noexcept
            {
                return std::find(std::begin(K_FIXED_COLUMNS), std::end(K_FIXED_COLUMNS), name)
                    != std::end(K_FIXED_COLUMNS);
            }

            /**
             * @brief Checks that @p name can head a column behind @p columns.
             * @return InvalidDescription, naming it, for an empty name, a repeated one, a
             *         fixed column or one with a comma, a quote or a line break.
             */
            [[nodiscard]] Status check_column(std::string_view name,
                                              const std::vector<std::string>& columns)
            {
                SA_FAIL_IF(name.empty(), StatusCode::InvalidDescription,
                           "a metric with an empty name cannot head a column of a CSV table");
                SA_FAIL_IF(name.find_first_of(",\"\r\n") != std::string_view::npos,
                           StatusCode::InvalidDescription,
                           "the metric '{}' cannot head a column of a CSV table: its name "
                           "holds a comma, a quote or a line break",
                           name);
                SA_FAIL_IF(is_fixed_column(name), StatusCode::InvalidDescription,
                           "the metric '{}' takes the name of a fixed column of a CSV table",
                           name);
                SA_FAIL_IF(std::find(columns.begin(), columns.end(), name) != columns.end(),
                           StatusCode::InvalidDescription,
                           "the metric '{}' is listed twice among the columns of a CSV table",
                           name);

                return Status();
            }
        } // namespace

        CSVMetricSink::CSVMetricSink(std::ostream& out, std::vector<std::string> columns) noexcept
            : out_(&out), columns_(std::move(columns))
        {

        }

        Result<std::unique_ptr<CSVMetricSink>> CSVMetricSink::make(
            std::ostream& out, SushiRuntime::span<const std::string_view> metric_names,
            SinkStart start) noexcept
        {
            return ::SushiAI::Detail::guard_value(
                ::SushiAI::Detail::SeamPhase::Allocate,
                [&]() -> Result<std::unique_ptr<CSVMetricSink>>
            {
                std::vector<std::string> columns;
                columns.reserve(metric_names.size());
                for (const std::string_view name : metric_names)
                {
                    SA_TRY(check_column(name, columns));
                    columns.emplace_back(name);
                }

                if (start == SinkStart::Fresh)
                {
                    std::string heading;
                    for (const std::string_view fixed : K_FIXED_COLUMNS)
                    {
                        if (!heading.empty())
                            heading += ',';

                        heading += fixed;
                    }

                    for (const std::string& column : columns)
                    {
                        heading += ',';
                        heading += column;
                    }

                    heading += '\n';
                    out << heading;
                    out.flush();
                    SA_FAIL_IF(!out.good(), StatusCode::InvalidFile,
                               "the heading row of the metric table could not be written");
                }

                return std::unique_ptr<CSVMetricSink>(
                    new CSVMetricSink(out, std::move(columns)));
            });
        }

        Status CSVMetricSink::write(const MetricRecord& record) noexcept
        {
            return ::SushiAI::Detail::guard(::SushiAI::Detail::SeamPhase::Allocate,
                                            [&]() -> Status
            {
                for (const Metric& metric : record.metrics)
                {
                    SA_FAIL_IF(std::find(columns_.begin(), columns_.end(), metric.name)
                                   == columns_.end(),
                               StatusCode::InvalidDescription,
                               "the metric '{}' of the {} record has no column in the CSV "
                               "table, whose columns were fixed when it was opened",
                               metric.name, record.split);
                }

                std::string row = SushiLog::format_text("{},{},{},", record.split, record.epoch,
                                                        record.updates);
                if (record.loss)
                    append_real(row, *record.loss);

                for (const std::string& column : columns_)
                {
                    row += ',';
                    const auto held = std::find_if(record.metrics.begin(), record.metrics.end(),
                                                   [&column](const Metric& metric)
                    {
                        return metric.name == column;
                    });

                    if (held != record.metrics.end())
                        append_real(row, held->value);
                }

                row += '\n';
                *out_ << row;
                out_->flush();
                SA_FAIL_IF(!out_->good(), StatusCode::InvalidFile,
                           "the metric row of epoch {} could not be written", record.epoch);

                return Status();
            });
        }

        Result<std::unique_ptr<MetricSink>> make_csv_metric_sink(
            std::ostream& out, SushiRuntime::span<const std::string_view> metric_names,
            SinkStart start) noexcept
        {
            SA_TRY_ASSIGN(std::unique_ptr<CSVMetricSink> sink,
                          CSVMetricSink::make(out, metric_names, start));

            return std::unique_ptr<MetricSink>(std::move(sink));
        }
    } // namespace Train
} // namespace SushiAI
