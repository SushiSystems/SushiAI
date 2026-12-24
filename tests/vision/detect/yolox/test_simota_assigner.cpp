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

/** @brief Tests that a padding row and a batch without truth leave every cell off. */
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
