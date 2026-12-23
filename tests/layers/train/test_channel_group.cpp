/**************************************************************************/
/* test_channel_group.cpp                                                 */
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
 * @file test_channel_group.cpp
 * @brief Tests which rows of a model can drop channels and which keep their width.
 * @author Mustafa Garip
 */

#include <string_view>
#include <vector>

#include <gtest/gtest.h>

#include <SushiAI/execution/host_execution_backend.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/model_text/model_text.hpp>
#include <SushiAI/train/channel_group.hpp>

#include "spec_model.hpp"

using namespace SushiAI;
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief Returns the groups of the model file @p text. */
    std::vector<Train::ChannelGroup> groups_of(std::string_view text)
    {
        HostExecutionBackend backend;
        const SaTest::SpecModel model =
            SaTest::make_spec_model(SaTest::model_from(text), backend.engine());
        return SaTest::require_value(Train::find_channel_groups(model.spec, *model.state));
    }
} // namespace

/** @brief Tests that each hidden linear row of a chain is a group and the last is not. */
TEST(Small_ChannelGroup, ALinearChainGroupsEachHiddenRow)
{
    const std::vector<Train::ChannelGroup> groups = groups_of(
        R"({"format_version": 2, "input": {"shape": [3]},
            "layers": [{"type": "linear", "units": 6}, {"type": "relu"},
                       {"type": "linear", "units": 4}, {"type": "linear", "units": 2}]})");

    ASSERT_EQ(groups.size(), 2u);
    EXPECT_EQ(groups[0].producer, 0u);
    EXPECT_EQ(groups[0].consumer, 2u);
    EXPECT_EQ(groups[0].channels, 6);
    EXPECT_EQ(groups[1].consumer, 3u);
    EXPECT_EQ(groups[1].channels, 4);
}

/** @brief Tests that a linear row after a flattened map reads each channel once per position. */
TEST(Small_ChannelGroup, AFlattenedMapRepeatsEachChannel)
{
    const std::vector<Train::ChannelGroup> groups = groups_of(
        R"({"format_version": 2, "input": {"shape": [4, 4, 1]},
            "layers": [{"type": "conv2d", "filters": 4, "kernel": 3, "padding": 1},
                       {"type": "batchnorm2d"}, {"type": "relu"},
                       {"type": "maxpool2d", "kernel": 2, "stride": 2},
                       {"type": "flatten"}, {"type": "linear", "units": 3}]})");

    ASSERT_EQ(groups.size(), 1u);
    EXPECT_EQ(groups[0].consumer, 5u);
    EXPECT_EQ(groups[0].norms, (std::vector<std::size_t>{1}));
    EXPECT_EQ(groups[0].channels, 4);
    EXPECT_EQ(groups[0].positions, 4);
}

/** @brief Tests that a row two rows read and a grouped convolution keep their width. */
TEST(Small_ChannelGroup, ARowReadTwiceAndAGroupedConvolutionKeepTheirWidth)
{
    const std::vector<Train::ChannelGroup> twice = groups_of(
        R"({"format_version": 2, "input": {"shape": [3]},
            "layers": [{"type": "linear", "units": 6},
                       {"type": "linear", "units": 2, "from": 0},
                       {"type": "linear", "units": 3, "from": 0}],
            "outputs": [{"node": 1, "port": "output", "name": "a"},
                        {"node": 2, "port": "output", "name": "b"}]})");
    const std::vector<Train::ChannelGroup> grouped = groups_of(
        R"({"format_version": 2, "input": {"shape": [4, 4, 2]},
            "layers": [{"type": "conv2d", "filters": 4, "kernel": 3, "groups": 2},
                       {"type": "conv2d", "filters": 2, "kernel": 1}]})");

    EXPECT_TRUE(twice.empty());
    EXPECT_TRUE(grouped.empty());
}
