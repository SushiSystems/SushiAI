/**************************************************************************/
/* test_yolox_host_assignment.cpp                                         */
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
 * @file test_yolox_host_assignment.cpp
 * @brief Tests the leaves YoloxHostAssignment fills from hand-made ports and one truth.
 * @author Mustafa Garip
 */

#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/vision/training/yolox_host_assignment.hpp>
#include <tolerance.hpp>

#include "yolox_one_level_case.hpp"
#include "yolox_reference_case.hpp"

namespace
{
    using SushiAI::StatusCode;
    using SushiAI::Vision::Detect::GroundTruthBatch;
    using SushiAI::Vision::Training::YoloxHostAssignment;
    using SushiAI::Vision::Training::YoloxObjective;
    using SushiAI::YoloxOneLevelTest::make_objective;

    /** @brief Holds one image, one truth of class 0 with corners [8, 0, 16, 8]. */
    GroundTruthBatch one_truth()
    {
        GroundTruthBatch truth;
        truth.batch = 1;
        truth.max_boxes = 1;
        truth.labels = {0};
        truth.valid = {1};
        truth.boxes = {8.0f, 0.0f, 16.0f, 8.0f};
        return truth;
    }

    /**
     * @brief Holds the ports of the case: cell 1 predicts the truth box exactly.
     *
     * A zero box logit at cell g decodes to a centre (8g, 0) and a side of 8; offsets of 0.5 in
     * cell 1 move it to (12, 4).
     */
    struct Ports
    {
        std::vector<float> classes = std::vector<float>(4, 0.0f);    /**< `[1, 1, 4, 1]`. */
        std::vector<float> boxes = std::vector<float>(16, 0.0f);     /**< `[1, 1, 4, 4]`. */
        std::vector<float> objectness = std::vector<float>(4, 0.0f); /**< `[1, 1, 4, 1]`. */

        /** @brief Sets cell 1's offsets. */
        Ports()
        {
            boxes[4] = 0.5f;
            boxes[5] = 0.5f;
        }

        /** @brief Runs one assignment of @p truth over the three ports. */
        SushiAI::Status assign(YoloxHostAssignment& host, const GroundTruthBatch& truth) const
        {
            const SushiRuntime::span<const float> views[] = {
                {classes.data(), classes.size()},
                {boxes.data(), boxes.size()},
                {objectness.data(), objectness.size()}};
            return host.assign({views, 3}, truth);
        }
    };

    /** @brief Returns the values of the leaf of @p host named @p role. */
    std::vector<float> leaf_values(const YoloxHostAssignment& host, std::string_view role)
    {
        for (std::size_t leaf = 0; leaf < host.leaves().size(); ++leaf)
        {
            if (host.leaves()[leaf].name != role)
                continue;

            std::vector<float> values(static_cast<std::size_t>(host.leaves()[leaf].elements));
            EXPECT_TRUE(host.write_leaf(leaf, {values.data(), values.size()}).is_ok());
            return values;
        }

        ADD_FAILURE() << "no leaf " << role;
        return {};
    }
} // namespace

/** @brief Tests that the ports are the three of the level with their element counts. */
TEST(Small_YoloxHostAssignment, ListsThePortsOfEachLevel)
{
    SA_ASSERT_OK_AND_ASSIGN(const YoloxObjective objective, make_objective());
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<YoloxHostAssignment> host,
                            YoloxHostAssignment::make(objective));

    ASSERT_EQ(host->ports().size(), 3u);
    EXPECT_EQ(host->ports()[1].name, "level0.boxes");
    EXPECT_EQ(host->ports()[1].elements, 16);
    EXPECT_EQ(host->leaves().size(), 12u);
}

/** @brief Tests that the matched cell's target is in cells and one cell is counted. */
TEST(Small_YoloxHostAssignment, MatchesTheCellThatPredictsTheTruth)
{
    SA_ASSERT_OK_AND_ASSIGN(const YoloxObjective objective, make_objective());
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<YoloxHostAssignment> host,
                            YoloxHostAssignment::make(objective));

    ASSERT_TRUE(Ports().assign(*host, one_truth()).is_ok());

    EXPECT_EQ(leaf_values(*host, "yolox.box_weights.level0"),
              (std::vector<float>{0, 1, 0, 0}));
    const std::vector<float> targets = leaf_values(*host, "yolox.box_targets.level0");
    EXPECT_EQ((std::vector<float>(targets.begin() + 4, targets.begin() + 8)),
              (std::vector<float>{1, 0, 2, 1}));
    EXPECT_EQ(leaf_values(*host, "yolox.foreground_count"), (std::vector<float>{1}));
}

/** @brief Tests that the L1 switch follows set_l1(). */
TEST(Small_YoloxHostAssignment, TheL1SwitchFollowsSetL1)
{
    SA_ASSERT_OK_AND_ASSIGN(const YoloxObjective objective, make_objective());
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<YoloxHostAssignment> host,
                            YoloxHostAssignment::make(objective));
    ASSERT_TRUE(Ports().assign(*host, one_truth()).is_ok());

    EXPECT_EQ(leaf_values(*host, "yolox.l1_switch"), (std::vector<float>{0}));
    host->set_l1(true);

    EXPECT_EQ(leaf_values(*host, "yolox.l1_switch"), (std::vector<float>{1}));
}

/** @brief Tests that a NaN output is refused, naming its port. */
TEST(Small_YoloxHostAssignment, RefusesANonFiniteOutput)
{
    SA_ASSERT_OK_AND_ASSIGN(const YoloxObjective objective, make_objective());
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<YoloxHostAssignment> host,
                            YoloxHostAssignment::make(objective));
    Ports ports;
    ports.objectness[2] = std::numeric_limits<float>::quiet_NaN();

    SA_EXPECT_FAILURE(ports.assign(*host, one_truth()), StatusCode::InvalidDescription,
                      "level0.objectness");
}

/** @brief Tests that a truth label past the model's classes is refused by check(). */
TEST(Small_YoloxHostAssignment, RefusesALabelPastTheClasses)
{
    SA_ASSERT_OK_AND_ASSIGN(const YoloxObjective objective, make_objective());
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<YoloxHostAssignment> host,
                            YoloxHostAssignment::make(objective));
    GroundTruthBatch truth = one_truth();
    truth.labels = {1};

    EXPECT_FALSE(host->check(truth).is_ok());
}

namespace
{
    namespace Reference = SushiAI::YoloxReferenceTest;

    /**
     * @brief Holds the absolute bound of a target, none above 8: 256 float32 unit roundoffs.
     */
    constexpr float K_TARGET_TOLERANCE =
        static_cast<float>(256.0 * TestSupport::unit_roundoff<float>());

    /** @brief Compares the box weights of every level of @p host with the dump's, cell for cell. */
    ::testing::AssertionResult matched_cells_match(const YoloxHostAssignment& host,
                                                   SushiAI::Test::ReferenceFile& reference)
    {
        for (std::size_t level = 0; level < Reference::K_LEVELS; ++level)
        {
            const std::string at = "level" + std::to_string(level);
            const std::vector<float> actual = leaf_values(host, "yolox.box_weights." + at);
            const std::vector<float> expected =
                Reference::floats_of(reference, "targets." + at + ".box_weights");
            const ::testing::AssertionResult near = SushiAI::Test::near_reference(
                {actual.data(), actual.size()}, {expected.data(), expected.size()}, 0.0f);
            if (!near)
                return ::testing::AssertionFailure() << at << ": " << near.message();
        }
        return ::testing::AssertionSuccess();
    }

    /**
     * @brief Compares the leaf `yolox.<name>` of every level of @p host with the dump's targets,
     *        the host's kept on the cells the dump matches.
     */
    ::testing::AssertionResult targets_match(const YoloxHostAssignment& host,
                                             SushiAI::Test::ReferenceFile& reference,
                                             const std::string& name, float tolerance)
    {
        for (std::size_t level = 0; level < Reference::K_LEVELS; ++level)
        {
            const std::string at = "level" + std::to_string(level);
            const std::vector<float> matched =
                Reference::floats_of(reference, "targets." + at + ".box_weights");
            std::vector<float> actual = leaf_values(host, "yolox." + name + "." + at);
            const std::vector<float> expected =
                Reference::floats_of(reference, "targets." + at + "." + name);
            if (matched.empty() || actual.size() % matched.size() != 0)
                return ::testing::AssertionFailure() << at << " holds " << actual.size()
                                                     << " values";

            const std::size_t width = actual.size() / matched.size();
            for (std::size_t i = 0; i < actual.size(); ++i)
                actual[i] *= matched[i / width];
            const ::testing::AssertionResult near = SushiAI::Test::near_reference(
                {actual.data(), actual.size()}, {expected.data(), expected.size()}, tolerance);
            if (!near)
                return ::testing::AssertionFailure() << at << ": " << near.message();
        }
        return ::testing::AssertionSuccess();
    }
} // namespace

/** @brief Tests that SimOTA matches the cells YOLOX matches, on every level. */
TEST(Medium_YoloxHostAssignmentReference, MatchesTheCellsTheReferenceMatches)
{
    SA_OPEN_REFERENCE_OR_SKIP(reference, Reference::K_FILE);
    SA_ASSERT_OK_AND_ASSIGN(const YoloxObjective objective, Reference::make_objective());
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<YoloxHostAssignment> host,
                            YoloxHostAssignment::make(objective));

    SA_EXPECT_OK(Reference::assign(*host, reference));

    EXPECT_TRUE(matched_cells_match(*host, reference));
}

/** @brief Tests that the box and class targets of the matched cells equal YOLOX's. */
TEST(Medium_YoloxHostAssignmentReference, FillsTheTargetsTheReferenceComputes)
{
    SA_OPEN_REFERENCE_OR_SKIP(reference, Reference::K_FILE);
    SA_ASSERT_OK_AND_ASSIGN(const YoloxObjective objective, Reference::make_objective());
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<YoloxHostAssignment> host,
                            YoloxHostAssignment::make(objective));

    SA_EXPECT_OK(Reference::assign(*host, reference));

    EXPECT_TRUE(targets_match(*host, reference, "box_targets", K_TARGET_TOLERANCE));
    EXPECT_TRUE(targets_match(*host, reference, "class_targets", K_TARGET_TOLERANCE));
}
