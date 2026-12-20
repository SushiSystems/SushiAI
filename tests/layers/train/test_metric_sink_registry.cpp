/**************************************************************************/
/* test_metric_sink_registry.cpp                                          */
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
 * @file test_metric_sink_registry.cpp
 * @brief Tests the table of metric sinks: its rows, its finder and what each row builds.
 * @author Mustafa Garip
 * @see tests/layers/train/test_metric_sink_registry.md
 */

#include <array>
#include <memory>
#include <sstream>
#include <string_view>

#include <gtest/gtest.h>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/train/metric_sink.hpp>
#include <SushiAI/train/metric_sink_registry.hpp>

using namespace SushiAI;
using Train::MetricSinkEntry;

namespace
{
    /** @brief Lists the one metric column the built sinks are given. */
    constexpr std::array<std::string_view, 1> K_NAMES = {"accuracy"};

    /** @brief Returns what the row of @p type writes into a fresh stream when it is built. */
    std::string written_on_building(std::string_view type)
    {
        std::ostringstream out;
        const MetricSinkEntry* const row = Test::require_value(Train::find_metric_sink(type));
        const std::unique_ptr<Train::MetricSink> sink = Test::require_value(row->make(
            out, SushiRuntime::span<const std::string_view>(K_NAMES.data(), K_NAMES.size()),
            Train::SinkStart::Fresh));
        return out.str();
    }
} // namespace

/** @brief Tests that the finder returns the row whose type was asked for. */
TEST(Small_MetricSinkRegistry, TheFinderReturnsTheRowOfAType)
{
    SA_ASSERT_OK_AND_ASSIGN(const MetricSinkEntry* const row, Train::find_metric_sink("csv"));

    ASSERT_NE(row, nullptr);
    EXPECT_EQ(row->type, "csv");
}

/** @brief Tests that a type no row holds is refused with every type the table has. */
TEST(Small_MetricSinkRegistry, AnUnknownTypeListsEveryTypeTheTableHas)
{
    SA_EXPECT_FAILURE(Train::find_metric_sink("tensorboard"), StatusCode::InvalidDescription,
                      "'tensorboard'", "'jsonl'", "'csv'");
}

/** @brief Tests that the jsonl row builds a sink that writes no heading. */
TEST(Small_MetricSinkRegistry, TheJSONLRowBuildsASinkWithNoHeading)
{
    EXPECT_EQ(written_on_building("jsonl"), "");
}

/** @brief Tests that the csv row builds a sink that writes the heading of its columns. */
TEST(Small_MetricSinkRegistry, TheCSVRowBuildsASinkThatWritesItsHeading)
{
    EXPECT_EQ(written_on_building("csv"), "split,epoch,updates,loss,accuracy\n");
}
