/**************************************************************************/
/* test_csv_metric_sink.cpp                                               */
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
 * @file test_csv_metric_sink.cpp
 * @brief Tests CSVMetricSink: its heading row, its rows and the columns it refuses.
 * @author Mustafa Garip
 * @see tests/layers/train/test_csv_metric_sink.md
 */

#include <array>
#include <ios>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/train/csv_metric_sink.hpp>
#include <SushiAI/train/metric_sink.hpp>
#include <SushiAI/train/metrics.hpp>

using namespace SushiAI;
using Train::CSVMetricSink;
using Train::Metric;
using Train::MetricRecord;
using Train::SinkStart;

namespace
{
    /** @brief Lists the metric columns the sinks of this file are built with. */
    constexpr std::array<std::string_view, 2> K_COLUMNS = {"accuracy", "f1"};

    /** @brief Views @p names as the span make() takes. */
    template<std::size_t Count>
    SushiRuntime::span<const std::string_view> names_of(
        const std::array<std::string_view, Count>& names)
    {
        return SushiRuntime::span<const std::string_view>(names.data(), names.size());
    }

    /** @brief Returns a sink over @p out with the columns K_COLUMNS, started as @p start says. */
    std::unique_ptr<CSVMetricSink> sink_over(std::ostream& out, SinkStart start)
    {
        return Test::require_value(CSVMetricSink::make(out, names_of(K_COLUMNS), start));
    }

    /** @brief Returns the record of @p split at epoch 3 behind 12 updates. */
    MetricRecord record_of(std::string_view split, std::optional<double> loss,
                           const std::vector<Metric>& metrics)
    {
        MetricRecord record;
        record.split = split;
        record.epoch = 3;
        record.updates = 12;
        record.loss = loss;
        record.metrics = SushiRuntime::span<const Metric>(metrics.data(), metrics.size());
        return record;
    }
} // namespace

/** @brief Tests that a fresh sink writes the fixed columns and then its metric columns. */
TEST(Small_CSVMetricSink, AFreshSinkWritesTheHeadingRow)
{
    std::ostringstream out;

    const std::unique_ptr<CSVMetricSink> sink = sink_over(out, SinkStart::Fresh);

    EXPECT_EQ(out.str(), "split,epoch,updates,loss,accuracy,f1\n");
}

/** @brief Tests that a continued sink writes no heading row. */
TEST(Small_CSVMetricSink, AContinuedSinkWritesNoHeadingRow)
{
    std::ostringstream out;

    const std::unique_ptr<CSVMetricSink> sink = sink_over(out, SinkStart::Continued);

    EXPECT_EQ(out.str(), "");
}

/** @brief Tests that a record is one row with each value under its column. */
TEST(Small_CSVMetricSink, ARecordIsOneRowUnderTheColumns)
{
    std::ostringstream out;
    const std::unique_ptr<CSVMetricSink> sink = sink_over(out, SinkStart::Continued);
    const std::vector<Metric> metrics = {Metric{"f1", 0.25, true},
                                         Metric{"accuracy", 0.75, true}};

    SA_EXPECT_OK(sink->write(record_of(Train::K_TRAIN_SPLIT, 0.5, metrics)));

    EXPECT_EQ(out.str(), "train,3,12,0.5,0.75,0.25\n");
}

/** @brief Tests that a value a record lacks leaves its cell empty. */
TEST(Small_CSVMetricSink, AValueARecordLacksIsLeftEmpty)
{
    std::ostringstream out;
    const std::unique_ptr<CSVMetricSink> sink = sink_over(out, SinkStart::Continued);
    const std::vector<Metric> metrics = {Metric{"f1", 0.25, true}};

    SA_EXPECT_OK(sink->write(record_of(Train::K_VALIDATION_SPLIT, std::nullopt, metrics)));

    EXPECT_EQ(out.str(), "validation,3,12,,,0.25\n");
}

/** @brief Tests that a value that is no number leaves its cell empty. */
TEST(Small_CSVMetricSink, AValueThatIsNotFiniteIsLeftEmpty)
{
    std::ostringstream out;
    const std::unique_ptr<CSVMetricSink> sink = sink_over(out, SinkStart::Continued);
    const std::vector<Metric> metrics = {
        Metric{"accuracy", std::numeric_limits<double>::infinity(), true},
        Metric{"f1", 0.25, true}};

    SA_EXPECT_OK(sink->write(
        record_of(Train::K_TRAIN_SPLIT, std::numeric_limits<double>::quiet_NaN(), metrics)));

    EXPECT_EQ(out.str(), "train,3,12,,,0.25\n");
}

/** @brief Tests that a record with a metric no column was opened for is refused. */
TEST(Small_CSVMetricSink, AMetricWithNoColumnIsRefused)
{
    std::ostringstream out;
    const std::unique_ptr<CSVMetricSink> sink = sink_over(out, SinkStart::Continued);
    const std::vector<Metric> metrics = {Metric{"recall", 0.5, true}};

    SA_EXPECT_FAILURE(sink->write(record_of(Train::K_TRAIN_SPLIT, 0.5, metrics)),
                      StatusCode::InvalidDescription, "'recall'", "train");
    EXPECT_EQ(out.str(), "");
}

/** @brief Tests that a stream that refuses the row is reported with the epoch. */
TEST(Small_CSVMetricSink, AStreamThatFailsIsReported)
{
    std::ostringstream out;
    const std::unique_ptr<CSVMetricSink> sink = sink_over(out, SinkStart::Continued);
    out.setstate(std::ios::failbit);

    SA_EXPECT_FAILURE(sink->write(record_of(Train::K_TRAIN_SPLIT, 0.5, {})),
                      StatusCode::InvalidFile, "epoch 3");
}

/** @brief Tests that a metric named like a fixed column is refused. */
TEST(Small_CSVMetricSink, AMetricNamedLikeAFixedColumnIsRefused)
{
    std::ostringstream out;
    constexpr std::array<std::string_view, 2> names = {"accuracy", "epoch"};

    SA_EXPECT_FAILURE(CSVMetricSink::make(out, names_of(names), SinkStart::Fresh),
                      StatusCode::InvalidDescription, "'epoch'", "fixed column");
    EXPECT_EQ(out.str(), "");
}

/** @brief Tests that a metric listed twice is refused. */
TEST(Small_CSVMetricSink, AMetricListedTwiceIsRefused)
{
    std::ostringstream out;
    constexpr std::array<std::string_view, 2> names = {"accuracy", "accuracy"};

    SA_EXPECT_FAILURE(CSVMetricSink::make(out, names_of(names), SinkStart::Fresh),
                      StatusCode::InvalidDescription, "'accuracy'", "twice");
}

/** @brief Tests that a metric name with a comma, which would split its column, is refused. */
TEST(Small_CSVMetricSink, AMetricNameWithACommaIsRefused)
{
    std::ostringstream out;
    constexpr std::array<std::string_view, 1> names = {"top,5"};

    SA_EXPECT_FAILURE(CSVMetricSink::make(out, names_of(names), SinkStart::Fresh),
                      StatusCode::InvalidDescription, "'top,5'", "comma");
}

/** @brief Tests that a metric with an empty name is refused. */
TEST(Small_CSVMetricSink, AMetricWithAnEmptyNameIsRefused)
{
    std::ostringstream out;
    constexpr std::array<std::string_view, 1> names = {""};

    SA_EXPECT_FAILURE(CSVMetricSink::make(out, names_of(names), SinkStart::Fresh),
                      StatusCode::InvalidDescription, "empty name");
}
