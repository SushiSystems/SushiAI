/**************************************************************************/
/* test_structured_pruner.cpp                                             */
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
 * @file test_structured_pruner.cpp
 * @brief Tests which channels a pruning keeps and the model file it makes.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/model_text/model_text.hpp>
#include <SushiAI/train/structured_pruner.hpp>

using namespace SushiAI;
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief Returns one group of four channels between the rows 0 and 1. */
    std::vector<Train::ChannelGroup> one_group()
    {
        Train::ChannelGroup group;
        group.consumer = 1;
        group.channels = 4;
        return {group};
    }
} // namespace

/** @brief Tests that the highest scoring channels stay, in ascending order. */
TEST(Small_StructuredPruner, KeepsTheHighestScoringChannels)
{
    SA_ASSERT_OK_AND_ASSIGN(const Train::KeptChannels kept,
                            Train::keep_channels(one_group(), {{0.1, 0.9, 0.5, 0.2}}, 0.5));

    EXPECT_EQ(kept[0], (std::vector<std::int64_t>{1, 2}));
}

/** @brief Tests that a group keeps at least one channel. */
TEST(Small_StructuredPruner, KeepsAtLeastOneChannel)
{
    SA_ASSERT_OK_AND_ASSIGN(const Train::KeptChannels kept,
                            Train::keep_channels(one_group(), {{0.1, 0.9, 0.5, 0.2}}, 0.99));

    EXPECT_EQ(kept[0], (std::vector<std::int64_t>{1}));
}

/** @brief Tests that a share outside [0, 1) and unmatched scores are refused. */
TEST(Small_StructuredPruner, RefusesAShareOrScoresItCannotUse)
{
    SA_EXPECT_FAILURE(Train::keep_channels(one_group(), {{1, 2, 3, 4}}, 1.0),
                      StatusCode::InvalidDescription, "[0, 1)");
    SA_EXPECT_FAILURE(Train::keep_channels(one_group(), {{1, 2}}, 0.5),
                      StatusCode::InvalidDescription, "scores 2 of its 4");
}

/** @brief Tests that the producer's width is set to what it keeps and the rest stays. */
TEST(Small_StructuredPruner, NarrowsTheProducerAlone)
{
    const Config::ModelSpec spec = SaTest::model_from(
        R"({"format_version": 2, "input": {"shape": [3]},
            "layers": [{"type": "linear", "units": 4}, {"type": "linear", "units": 2}]})");

    SA_ASSERT_OK_AND_ASSIGN(const Config::ModelSpec narrowed,
                            Train::narrow_model(spec, one_group(), {{1, 2}}));

    SA_ASSERT_OK_AND_ASSIGN(const Config::Value& units,
                            narrowed.layers[0].attributes.at("units", "row 0"));
    SA_ASSERT_OK_AND_ASSIGN(const std::int64_t width, units.as_int("units"));
    EXPECT_EQ(width, 2);
    SA_ASSERT_OK_AND_ASSIGN(const Config::Value& last,
                            narrowed.layers[1].attributes.at("units", "row 1"));
    SA_ASSERT_OK_AND_ASSIGN(const std::int64_t classes, last.as_int("units"));
    EXPECT_EQ(classes, 2);
}
