/**************************************************************************/
/* jsonl_metric_sink.cpp                                                  */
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
 * @file jsonl_metric_sink.cpp
 * @brief Writes each record of an epoch as one line of JSON.
 * @author Mustafa Garip
 */

#include <SushiAI/train/jsonl_metric_sink.hpp>

#include <cmath>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

#include <SushiLog/text/text_format.hpp>

#include <SushiAI/config/json_writer.hpp>
#include <SushiAI/config/value.hpp>
#include <SushiAI/seam/seam.hpp>

namespace SushiAI
{
    namespace Train
    {
        namespace
        {
            /** @brief Returns @p value as a JSON number, or null when it is not finite. */
            [[nodiscard]] Config::Value number_or_null(double value)
            {
                if (!std::isfinite(value))
                    return Config::Value();

                return Config::Value::real(value);
            }

            /** @brief Returns the JSON object of @p record; an allocation throw escapes. */
            [[nodiscard]] Config::Value object_of(const MetricRecord& record)
            {
                std::vector<std::string> keys = {"split", "epoch", "updates"};
                std::vector<Config::Value> values = {
                    Config::Value::string(std::string(record.split)),
                    Config::Value::integer(record.epoch),
                    Config::Value::integer(record.updates),
                };

                if (record.loss)
                {
                    keys.emplace_back(K_LOSS_COLUMN);
                    values.push_back(number_or_null(*record.loss));
                }

                for (const Metric& metric : record.metrics)
                {
                    keys.emplace_back(metric.name);
                    values.push_back(number_or_null(metric.value));
                }

                return Config::Value::object(std::move(keys), std::move(values));
            }
        } // namespace

        JSONLMetricSink::JSONLMetricSink(std::ostream& out) noexcept : out_(&out)
        {

        }

        Status JSONLMetricSink::write(const MetricRecord& record) noexcept
        {
            return ::SushiAI::Detail::guard(::SushiAI::Detail::SeamPhase::Allocate,
                                            [&]() -> Status
            {
                // A depth of 0 puts the whole object on one line, which the writer ends.
                SA_TRY_ASSIGN(const std::string line,
                              Config::write_json(object_of(record), 0));

                *out_ << line;
                out_->flush();
                SA_FAIL_IF(!out_->good(), StatusCode::InvalidFile,
                           "the metric line of epoch {} could not be written", record.epoch);

                return Status();
            });
        }

        Result<std::unique_ptr<MetricSink>> make_jsonl_metric_sink(
            std::ostream& out, SushiRuntime::span<const std::string_view> metric_names,
            SinkStart start) noexcept
        {
            (void)metric_names;
            (void)start;

            return ::SushiAI::Detail::guard_value(::SushiAI::Detail::SeamPhase::Allocate,
                                                  [&out]()
            {
                return std::unique_ptr<MetricSink>(new JSONLMetricSink(out));
            });
        }
    } // namespace Train
} // namespace SushiAI
