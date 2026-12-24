/**************************************************************************/
/* test_free_host_assignment.cpp                                          */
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
 * @file test_free_host_assignment.cpp
 * @brief Tests the ports, leaves and refusals of the anchor-free host assignment.
 * @author Mustafa Garip
 */

#include <algorithm>
#include <cstddef>
#include <limits>
#include <memory>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/vision/detect/free/head_contract.hpp>
#include <SushiAI/vision/detect/ground_truth.hpp>
#include <SushiAI/vision/training/free_host_assignment.hpp>
#include <SushiAI/vision/training/free_objective.hpp>
#include <SushiAI/vision/training/free_objective_factory.hpp>

#include "free_objective_ports.hpp"

using namespace SushiAI;
using namespace SushiAI::FreeObjectiveTest;
using Vision::Detect::GroundTruthBatch;
using Vision::Training::FreeHostAssignment;
using Vision::Training::HostValue;

namespace
{
    /** @brief Returns the assignment of the two-level model of free_objective_ports.hpp. */
    Result<std::unique_ptr<FreeHostAssignment>> make_assignment()
    {
        SA_TRY_ASSIGN(const Config::Value section,
                      Config::parse_json(R"({"type": "anchor_free"})", "<test>"));
        SA_TRY_ASSIGN(const Vision::Training::FreeObjective objective,
                      Vision::Training::build_free_objective(make_context(), section));
        return FreeHostAssignment::make(objective);
    }

    /** @brief Returns one box per image in pixel corners. */
    GroundTruthBatch make_truth()
    {
        GroundTruthBatch truth;
        truth.batch = K_BATCH;
        truth.max_boxes = 1;
        truth.labels = {0, 1};
        truth.valid = {1, 1};
        truth.boxes = {2.0f, 2.0f, 20.0f, 20.0f, 4.0f, 4.0f, 28.0f, 28.0f};
        return truth;
    }
} // namespace

/** @brief Tests that the ports are the boxes then the scores of each level, sized. */
TEST(Small_FreeHostAssignment, ListsBoxesThenScoresOfEachLevel)
{
    using namespace Vision::Detect::Free;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<FreeHostAssignment> host, make_assignment());

    const std::vector<HostValue>& ports = host->ports();

    ASSERT_EQ(ports.size(), 4u);
    EXPECT_EQ(ports[0].name, detect_port_name(K_DETECT_ONE_TO_MANY, 0, K_DETECT_BOXES));
    EXPECT_EQ(ports[1].name, detect_port_name(K_DETECT_ONE_TO_MANY, 0, K_DETECT_SCORES));
    EXPECT_EQ(ports[0].elements, 256);
    EXPECT_EQ(ports[1].elements, 64);
    EXPECT_EQ(ports[2].elements, 64);
    EXPECT_EQ(ports[3].elements, 16);
}

/** @brief Tests that check() refuses a NaN box before any pass runs. */
TEST(Small_FreeHostAssignment, CheckRefusesANonFiniteBox)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<FreeHostAssignment> host, make_assignment());
    GroundTruthBatch truth = make_truth();

    SA_EXPECT_OK(host->check(truth));
    truth.boxes[5] = std::numeric_limits<float>::quiet_NaN();

    SA_EXPECT_FAILURE(host->check(truth), StatusCode::InvalidDescription, "truth slot 1");
}

/** @brief Tests that assign() refuses a port list of another length. */
TEST(Small_FreeHostAssignment, AssignRefusesAnotherPortCount)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<FreeHostAssignment> host, make_assignment());

    SA_EXPECT_FAILURE(host->assign({}, make_truth()), StatusCode::InvalidDescription, "4 ports");
}

/** @brief Tests that the projection leaf holds the bin values and refuses another size. */
TEST(Small_FreeHostAssignment, WritesTheProjectionLeafAtItsSizeOnly)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<FreeHostAssignment> host, make_assignment());
    const std::vector<HostValue>& leaves = host->leaves();
    const auto found = std::find_if(leaves.begin(), leaves.end(), [](const HostValue& leaf)
    {
        return std::string_view(leaf.name) == Vision::Training::K_FREE_PROJECTION_ROLE;
    });
    ASSERT_NE(found, leaves.end());
    const std::size_t index = static_cast<std::size_t>(found - leaves.begin());

    std::vector<float> values(static_cast<std::size_t>(K_REG_MAX), -1.0f);
    SA_EXPECT_OK(host->write_leaf(index, values));
    EXPECT_EQ(values, (std::vector<float>{0.0f, 1.0f}));

    std::vector<float> longer(static_cast<std::size_t>(K_REG_MAX) + 1);
    SA_EXPECT_FAILURE(host->write_leaf(index, longer), StatusCode::InvalidDescription, "leaf");
}
