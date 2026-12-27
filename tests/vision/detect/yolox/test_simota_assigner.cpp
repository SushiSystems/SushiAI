/**************************************************************************/
/* test_simota_assigner.cpp                                               */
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
 * @file test_simota_assigner.cpp
 * @brief Tests SimOTAAssigner on a row of cells whose candidates and costs are worked by hand.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/vision/detect/assignment.hpp>
#include <SushiAI/vision/detect/yolox/simota_assigner.hpp>

namespace
{
    using SushiAI::StatusCode;
    using SushiAI::Vision::Detect::Assignment;
    using SushiAI::Vision::Detect::Yolox::SimOTAAssigner;
    using SushiAI::Vision::Detect::Yolox::SimOTAConfig;
    using SushiAI::Vision::Detect::Yolox::SimOTAInputs;

    /** @brief Holds the cells of the row, one stride of 10 apart. */
    constexpr std::size_t K_CELLS = 4;

    /**
     * @brief Holds one image of a 1 by 4 grid of stride 10 and its truths.
     *
     * Every box starts far from every truth, so its IoU is 0, and every score starts at 0.25.
     */
    struct Row
    {
        /** @brief Builds the row of @p classes classes. */
        explicit Row(std::int64_t classes = 1)
            : classes_count(classes),
              scores(K_CELLS * static_cast<std::size_t>(classes), 0.25f)
        {
            for (std::size_t cell = 0; cell < K_CELLS; ++cell)
            {
                centres.push_back(5.0f + 10.0f * static_cast<float>(cell));
                centres.push_back(5.0f);
                strides.push_back(10.0f);
                predict(cell, 1000.0f, 1000.0f, 1.0f, 1.0f);
            }
        }

        /** @brief Sets the box cell @p cell predicts: centre, width and height. */
        void predict(std::size_t cell, float x, float y, float width, float height)
        {
            boxes.resize(K_CELLS * 4);
            boxes[cell * 4] = x;
            boxes[cell * 4 + 1] = y;
            boxes[cell * 4 + 2] = width;
            boxes[cell * 4 + 3] = height;
        }

        /** @brief Appends a truth of class @p label with corners @p x1 to @p y2. */
        void add_truth(std::int64_t label, float x1, float y1, float x2, float y2,
                       bool valid = true)
        {
            labels.push_back(label);
            truths.insert(truths.end(), {x1, y1, x2, y2});
            flags.push_back(valid ? 1 : 0);
        }

        /** @brief Returns the view the assigner reads. */
        SimOTAInputs inputs() const
        {
            SimOTAInputs view;
            view.batch = 1;
            view.anchors = static_cast<std::int64_t>(K_CELLS);
            view.classes = classes_count;
            view.max_boxes = static_cast<std::int64_t>(labels.size());
            view.scores = {scores.data(), scores.size()};
            view.boxes = {boxes.data(), boxes.size()};
            view.centres = {centres.data(), centres.size()};
            view.strides = {strides.data(), strides.size()};
            view.gt_labels = {labels.data(), labels.size()};
            view.gt_boxes = {truths.data(), truths.size()};
            view.gt_valid = {flags.data(), flags.size()};
            return view;
        }

        std::int64_t classes_count;      /**< Classes. */
        std::vector<float> scores;       /**< `[A, C]`. */
        std::vector<float> boxes;        /**< `[A, 4]`. */
        std::vector<float> centres;      /**< `[A, 2]`. */
        std::vector<float> strides;      /**< `[A]`. */
        std::vector<std::int64_t> labels; /**< `[M]`. */
        std::vector<float> truths;       /**< `[M, 4]`. */
        std::vector<std::uint8_t> flags; /**< `[M]`. */
    };

    /** @brief Returns the row of @p first followed by @p second, the arrays of two images. */
    Row join(const Row& first, const Row& second)
    {
        Row joined = first;
        const auto append = [](auto& to, const auto& from)
        {
            to.insert(to.end(), from.begin(), from.end());
        };
        append(joined.scores, second.scores);
        append(joined.boxes, second.boxes);
        append(joined.labels, second.labels);
        append(joined.truths, second.truths);
        append(joined.flags, second.flags);
        return joined;
    }

    /** @brief Assigns @p row with @p config and returns the assignment. */
    Assignment assign(const Row& row, const SimOTAConfig& config = SimOTAConfig{})
    {
        Assignment assignment;
        auto assigner = SimOTAAssigner::make(config);
        EXPECT_TRUE(assigner.has_value());
        if (assigner.has_value())
            EXPECT_TRUE(assigner.value().assign(row.inputs(), assignment).is_ok());
        return assignment;
    }
} // namespace

/** @brief Tests that a truth whose best IoUs sum to 1.5 takes its one cheapest cell. */
TEST(Small_SimOTAAssigner, ATruthTakesAsManyCellsAsItsIouSumRoundedDown)
{
    Row row;
    row.add_truth(0, 0.0f, 0.0f, 20.0f, 10.0f);
    row.predict(0, 10.0f, 5.0f, 20.0f, 10.0f);
    row.predict(1, 10.0f, 5.0f, 10.0f, 10.0f);

    const Assignment assignment = assign(row);

    EXPECT_EQ(assignment.foreground_mask, (std::vector<std::uint8_t>{1, 0, 0, 0}));
    EXPECT_EQ(assignment.target_scores[0], 1.0f);
    EXPECT_EQ(assignment.target_boxes[2], 20.0f);
}

/** @brief Tests that two exact cells give a truth an IoU sum of 2 and both cells. */
TEST(Small_SimOTAAssigner, ATruthWithTwoExactCellsTakesBoth)
{
    Row row;
    row.add_truth(0, 0.0f, 0.0f, 20.0f, 10.0f);
    row.predict(0, 10.0f, 5.0f, 20.0f, 10.0f);
    row.predict(1, 10.0f, 5.0f, 20.0f, 10.0f);

    const Assignment assignment = assign(row);

    EXPECT_EQ(assignment.foreground_mask, (std::vector<std::uint8_t>{1, 1, 0, 0}));
}

/** @brief Tests that of two cells of one IoU the one scoring the class higher is taken. */
TEST(Small_SimOTAAssigner, TheClassScoreDecidesBetweenCellsOfOneIou)
{
    Row row;
    row.add_truth(0, 0.0f, 0.0f, 20.0f, 10.0f);
    row.predict(0, 10.0f, 5.0f, 10.0f, 10.0f);
    row.predict(1, 10.0f, 5.0f, 10.0f, 10.0f);
    row.scores[0] = 0.25f;
    row.scores[1] = 0.81f;

    const Assignment assignment = assign(row);

    EXPECT_EQ(assignment.foreground_mask, (std::vector<std::uint8_t>{0, 1, 0, 0}));
    EXPECT_EQ(assignment.target_scores[1], 0.5f);
}

/** @brief Tests that a cell two truths take goes to the truth it costs less. */
TEST(Small_SimOTAAssigner, AContestedCellGoesToTheCheaperTruth)
{
    Row row(2);
    row.add_truth(0, 0.0f, 0.0f, 20.0f, 10.0f);
    row.add_truth(1, 0.0f, 0.0f, 10.0f, 10.0f);
    row.predict(0, 5.0f, 5.0f, 10.0f, 10.0f);

    const Assignment assignment = assign(row);

    EXPECT_EQ(assignment.foreground_mask, (std::vector<std::uint8_t>{1, 0, 0, 0}));
    EXPECT_EQ(assignment.target_labels[0], 1);
    EXPECT_EQ(assignment.target_indices[0], 1);
    EXPECT_EQ(assignment.target_scores[1], 1.0f);
    EXPECT_EQ(assignment.target_scores[0], 0.0f);
}

/** @brief Tests that the IoU weight decides between a better box and a better class score. */
TEST(Small_SimOTAAssigner, TheIouWeightSetsWhatAnOverlapIsWorth)
{
    Row row;
    row.add_truth(0, 0.0f, 0.0f, 20.0f, 10.0f);
    row.predict(0, 10.0f, 5.0f, 10.0f, 10.0f);
    row.scores[0] = 0.81f;
    row.predict(1, 10.0f, 5.0f, 20.0f, 10.0f);
    SimOTAConfig light;
    light.iou_weight = 0.5f;

    // Cell 0 costs -log 0.9 + w log 2 and cell 1 costs log 2: they cross at w = 0.85.
    EXPECT_EQ(assign(row).foreground_mask, (std::vector<std::uint8_t>{0, 1, 0, 0}));
    EXPECT_EQ(assign(row, light).foreground_mask, (std::vector<std::uint8_t>{1, 0, 0, 0}));
}

/** @brief Tests that a cell inside the box and near its centre comes before a cheaper one. */
TEST(Small_SimOTAAssigner, ACentralCellComesBeforeACheaperOne)
{
    Row row;
    row.add_truth(0, 0.0f, 0.0f, 40.0f, 10.0f);
    row.predict(0, 20.0f, 5.0f, 40.0f, 10.0f);
    SimOTAConfig config;
    config.center_radius = 0.6f;

    const Assignment assignment = assign(row, config);

    // Within 6 pixels of the centre (20, 5) lie the cells 1 and 2, at 15 and 25.
    EXPECT_EQ(assignment.foreground_mask, (std::vector<std::uint8_t>{0, 1, 0, 0}));
    EXPECT_EQ(assignment.target_scores[1], 0.0f);
}

/** @brief Tests that a truth no box overlaps takes one cell, the lowest of those that tie. */
TEST(Small_SimOTAAssigner, ATruthWithoutOverlapTakesTheLowestCellOfATie)
{
    Row row;
    row.add_truth(0, 0.0f, 0.0f, 40.0f, 10.0f);

    EXPECT_EQ(assign(row).foreground_mask, (std::vector<std::uint8_t>{1, 0, 0, 0}));
}

/** @brief Tests that two equal truths leave their contested cell with the lower row. */
TEST(Small_SimOTAAssigner, AContestedCellOfEqualTruthsGoesToTheLowerRow)
{
    Row row;
    row.add_truth(0, 0.0f, 0.0f, 10.0f, 10.0f);
    row.add_truth(0, 0.0f, 0.0f, 10.0f, 10.0f);
    row.predict(0, 5.0f, 5.0f, 10.0f, 10.0f);

    const Assignment assignment = assign(row);

    EXPECT_EQ(assignment.foreground_mask, (std::vector<std::uint8_t>{1, 0, 0, 0}));
    EXPECT_EQ(assignment.target_indices[0], 0);
}

/** @brief Tests that the candidate count limits the IoUs a truth sums. */
TEST(Small_SimOTAAssigner, TheCandidateCountLimitsTheIouSum)
{
    Row row;
    row.add_truth(0, 0.0f, 0.0f, 20.0f, 10.0f);
    row.predict(0, 10.0f, 5.0f, 20.0f, 10.0f);
    row.predict(1, 10.0f, 5.0f, 20.0f, 10.0f);
    SimOTAConfig config;
    config.candidate_topk = 1;

    EXPECT_EQ(assign(row, config).foreground_mask, (std::vector<std::uint8_t>{1, 0, 0, 0}));
}

/** @brief Tests that a centre on the border of a box and far from its middle is no candidate. */
TEST(Small_SimOTAAssigner, ACentreOnTheBorderOfABoxIsOutside)
{
    Row row;
    row.add_truth(0, 5.0f, 0.0f, 15.0f, 10.0f);
    SimOTAConfig config;
    config.center_radius = 0.25f;

    EXPECT_EQ(assign(row, config).foreground_mask, (std::vector<std::uint8_t>{0, 0, 0, 0}));
}

/** @brief Tests that a centre on the border of the central square is no candidate. */
TEST(Small_SimOTAAssigner, ACentreOnTheBorderOfTheCentralSquareIsOutside)
{
    Row row;
    row.add_truth(0, 7.0f, 0.0f, 13.0f, 10.0f);
    SimOTAConfig config;
    config.center_radius = 0.5f;

    EXPECT_EQ(assign(row, config).foreground_mask, (std::vector<std::uint8_t>{0, 0, 0, 0}));
}

/** @brief Tests that a centre near a box it lies outside of is a candidate. */
TEST(Small_SimOTAAssigner, ACentreNearASmallBoxIsACandidate)
{
    Row row;
    row.add_truth(0, 9.0f, 4.0f, 11.0f, 6.0f);

    EXPECT_EQ(assign(row).foreground_mask, (std::vector<std::uint8_t>{1, 0, 0, 0}));
}

/** @brief Tests that each image of a batch reads its own predictions and truths. */
TEST(Small_SimOTAAssigner, EachImageReadsItsOwnRows)
{
    Row first;
    first.add_truth(0, 0.0f, 0.0f, 20.0f, 10.0f);
    first.predict(0, 10.0f, 5.0f, 20.0f, 10.0f);
    Row second;
    second.add_truth(0, 20.0f, 0.0f, 40.0f, 10.0f);
    second.predict(3, 30.0f, 5.0f, 20.0f, 10.0f);
    const Row both = join(first, second);
    SimOTAInputs inputs = both.inputs();
    inputs.batch = 2;
    inputs.max_boxes = 1;
    auto assigner = SimOTAAssigner::make(SimOTAConfig{});
    ASSERT_TRUE(assigner.has_value());

    Assignment assignment;
    SA_EXPECT_OK(assigner.value().assign(inputs, assignment));

    EXPECT_EQ(assignment.foreground_mask, (std::vector<std::uint8_t>{1, 0, 0, 0, 0, 0, 0, 1}));
    EXPECT_EQ(assignment.target_boxes[0 * 4 + 2], 20.0f);
    EXPECT_EQ(assignment.target_boxes[7 * 4 + 2], 40.0f);
}

/** @brief Tests that an image without a truth row leaves every cell off. */
TEST(Small_SimOTAAssigner, AnImageWithoutTruthHasNoForeground)
{
    EXPECT_EQ(assign(Row()).foreground_mask, (std::vector<std::uint8_t>{0, 0, 0, 0}));
}

/** @brief Tests that a padding row leaves every cell off. */
TEST(Small_SimOTAAssigner, APaddingRowTakesNoCell)
{
    Row row;
    row.add_truth(0, 0.0f, 0.0f, 20.0f, 10.0f, false);
    row.predict(0, 10.0f, 5.0f, 20.0f, 10.0f);

    const Assignment assignment = assign(row);

    EXPECT_EQ(assignment.foreground_mask, (std::vector<std::uint8_t>{0, 0, 0, 0}));
}

/** @brief Tests that a centre radius of 0 is refused. */
TEST(Small_SimOTAAssigner, RefusesACentreRadiusOfZero)
{
    SimOTAConfig config;
    config.center_radius = 0.0f;

    SA_EXPECT_FAILURE(SimOTAAssigner::make(config), StatusCode::InvalidDescription,
                      "'center_radius'");
}

/** @brief Tests that a valid truth of a class the head has not is refused. */
TEST(Small_SimOTAAssigner, RefusesALabelOutsideTheClasses)
{
    Row row;
    row.add_truth(1, 0.0f, 0.0f, 20.0f, 10.0f);
    auto assigner = SimOTAAssigner::make(SimOTAConfig{});
    ASSERT_TRUE(assigner.has_value());

    Assignment assignment;
    SA_EXPECT_FAILURE(assigner.value().assign(row.inputs(), assignment),
                      StatusCode::InvalidDescription, "class 1 of 1");
}

/** @brief Tests that an array that does not fit the extents is refused. */
TEST(Small_SimOTAAssigner, RefusesArraysThatDoNotFitTheExtents)
{
    Row row;
    row.strides.pop_back();
    auto assigner = SimOTAAssigner::make(SimOTAConfig{});
    ASSERT_TRUE(assigner.has_value());

    Assignment assignment;
    SA_EXPECT_FAILURE(assigner.value().assign(row.inputs(), assignment),
                      StatusCode::InvalidDescription, "3 strides");
}
