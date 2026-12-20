/**************************************************************************/
/* test_jsonl_metric_sink.cpp                                             */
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
 * @file test_jsonl_metric_sink.cpp
 * @brief Tests JSONLMetricSink: the line it writes for a record of an epoch.
 * @author Mustafa Garip
 * @see tests/layers/train/test_jsonl_metric_sink.md
 */

#include <array>
#include <ios>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <string_view>

#include <gtest/gtest.h>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/train/jsonl_metric_sink.hpp>
#include <SushiAI/train/metric_sink.hpp>
#include <SushiAI/train/metrics.hpp>

using namespace SushiAI;
using Train::Metric;
using Train::MetricRecord;
using Train::MetricSink;

namespace
{
    /** @brief Holds the metric every record of this file carries. */
    constexpr std::array<Metric, 1> K_MEASURED = {Metric{"accuracy", 0.75, true}};

    /** @brief Returns the train record of epoch 3 behind 12 updates, with @p loss. */
    MetricRecord train_record(std::optional<double> loss)
    {
        MetricRecord record;
        record.split = Train::K_TRAIN_SPLIT;
        record.epoch = 3;
        record.updates = 12;
        record.loss = loss;
        record.metrics = SushiRuntime::span<const Metric>(K_MEASURED.data(), K_MEASURED.size());
        return record;
    }

    /** @brief Returns a JSONL sink over @p out, started as @p start says. */
    std::unique_ptr<MetricSink> sink_over(std::ostream& out,
                                          Train::SinkStart start = Train::SinkStart::Fresh)
    {
        return Test::require_value(Train::make_jsonl_metric_sink(out, {}, start));
    }
} // namespace

/** @brief Tests that building the sink writes nothing, for a fresh and a continued start. */
TEST(Small_JSONLMetricSink, BuildingTheSinkWritesNothing)
{
    std::ostringstream fresh;
    std::ostringstream continued;

    const std::unique_ptr<MetricSink> first = sink_over(fresh, Train::SinkStart::Fresh);
    const std::unique_ptr<MetricSink> second =
        sink_over(continued, Train::SinkStart::Continued);

    EXPECT_EQ(fresh.str(), "");
    EXPECT_EQ(continued.str(), "");
}

/** @brief Tests that a record is one JSON object on one line, in the order of its fields. */
TEST(Small_JSONLMetricSink, ARecordIsOneJSONObjectOnOneLine)
{
    std::ostringstream out;
    const std::unique_ptr<MetricSink> sink = sink_over(out);

    SA_EXPECT_OK(sink->write(train_record(0.5)));

    EXPECT_EQ(out.str(), "{ \"split\": \"train\", \"epoch\": 3, \"updates\": 12, "
                         "\"loss\": 0.5, \"accuracy\": 0.75 }\n");
}

/** @brief Tests that a record with no loss has no loss key. */
TEST(Small_JSONLMetricSink, ARecordWithoutALossHasNoLossKey)
{
    std::ostringstream out;
    const std::unique_ptr<MetricSink> sink = sink_over(out);
    MetricRecord record = train_record(std::nullopt);
    record.split = Train::K_VALIDATION_SPLIT;

    SA_EXPECT_OK(sink->write(record));

    EXPECT_EQ(out.str(), "{ \"split\": \"validation\", \"epoch\": 3, \"updates\": 12, "
                         "\"accuracy\": 0.75 }\n");
}

/** @brief Tests that a value that is no number is written as null. */
TEST(Small_JSONLMetricSink, AValueThatIsNotFiniteIsWrittenAsNull)
{
    std::ostringstream out;
    const std::unique_ptr<MetricSink> sink = sink_over(out);

    SA_EXPECT_OK(sink->write(train_record(std::numeric_limits<double>::quiet_NaN())));

    EXPECT_EQ(out.str(), "{ \"split\": \"train\", \"epoch\": 3, \"updates\": 12, "
                         "\"loss\": null, \"accuracy\": 0.75 }\n");
}

/** @brief Tests that each record goes on a line of its own behind the one before. */
TEST(Small_JSONLMetricSink, EachRecordIsALineOfItsOwn)
{
    std::ostringstream out;
    const std::unique_ptr<MetricSink> sink = sink_over(out);

    SA_EXPECT_OK(sink->write(train_record(0.5)));
    SA_EXPECT_OK(sink->write(train_record(0.25)));

    EXPECT_EQ(out.str(), "{ \"split\": \"train\", \"epoch\": 3, \"updates\": 12, "
                         "\"loss\": 0.5, \"accuracy\": 0.75 }\n"
                         "{ \"split\": \"train\", \"epoch\": 3, \"updates\": 12, "
                         "\"loss\": 0.25, \"accuracy\": 0.75 }\n");
}

/** @brief Tests that a stream that refuses the line is reported with the epoch. */
TEST(Small_JSONLMetricSink, AStreamThatFailsIsReported)
{
    std::ostringstream out;
    const std::unique_ptr<MetricSink> sink = sink_over(out);
    out.setstate(std::ios::failbit);

    SA_EXPECT_FAILURE(sink->write(train_record(0.5)), StatusCode::InvalidFile, "epoch 3");
}
