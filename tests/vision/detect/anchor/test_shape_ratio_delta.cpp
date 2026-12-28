/**************************************************************************/
/* test_shape_ratio_delta.cpp                                             */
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
 * @file test_shape_ratio_delta.cpp
 * @brief Tests the loss, the objectness targets, the factors and the delta of one anchor head
 *        under the shape-ratio assignment.
 * @author Mustafa Garip
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/vision/detect/float_order.hpp>
#include <SushiAI/vision/detect/iou_gradient.hpp>
#include <SushiAI/vision/detect/anchor/anchor_layout.hpp>
#include <SushiAI/vision/detect/anchor/head_delta.hpp>
#include <SushiAI/vision/detect/anchor/head_options.hpp>
#include <SushiAI/vision/detect/anchor/head_training_options.hpp>
#include <SushiAI/vision/detect/anchor/shape_ratio_delta.hpp>
#include <SushiAI/vision/detect/anchor/target_assignment.hpp>
#include <tolerance.hpp>

namespace
{
    using SushiAI::StatusCode;
    using SushiAI::Vision::Detect::Anchor::AnchorLayout;
    using SushiAI::Vision::Detect::Anchor::build_objectness_targets;
    using SushiAI::Vision::Detect::Anchor::compute_shape_ratio_delta;
    using SushiAI::Vision::Detect::Anchor::derive_shape_ratio_factors;
    using SushiAI::Vision::Detect::Anchor::HeadCoding;
    using SushiAI::Vision::Detect::Anchor::HeadDelta;
    using SushiAI::Vision::Detect::Anchor::HeadOptions;
    using SushiAI::Vision::Detect::Anchor::HeadShape;
    using SushiAI::Vision::Detect::Anchor::HeadTrainingOptions;
    using SushiAI::Vision::Detect::Anchor::measure_shape_ratio_loss;
    using SushiAI::Vision::Detect::Anchor::NetworkSize;
    using SushiAI::Vision::Detect::Anchor::objectness_balance;
    using SushiAI::Vision::Detect::Anchor::ShapeRatioDeltaInput;
    using SushiAI::Vision::Detect::Anchor::ShapeRatioFactors;
    using SushiAI::Vision::Detect::Anchor::ShapeRatioLoss;
    using SushiAI::Vision::Detect::Anchor::SizeForm;
    using SushiAI::Vision::Detect::Anchor::TargetAssignment;

    /** @brief Holds the step of a logit in the central difference. */
    constexpr float K_STEP = 1e-3f;

    /**
     * @brief Holds the absolute tolerance of a delta against its central difference: 2048 times
     *        the float unit roundoff, the smallest power of two not tighter than the earlier 1e-4.
     *
     * The complete IoU is measured in float, about 1e-7 of a loss near 1, which a step of
     * 2e-3 turns into 5e-5 before the box factor of 0.075; the curvature adds about 1e-6.
     */
    constexpr double K_DIFFERENCE_TOLERANCE = 2048.0 * TestSupport::unit_roundoff<float>();

    /**
     * @brief Holds the absolute tolerance of a value worked by hand; each is near exact in
     *        float: 256 times the float unit roundoff, the smallest power of two not tighter than
     *        the earlier 1e-5.
     */
    constexpr double K_HAND_TOLERANCE = 256.0 * TestSupport::unit_roundoff<float>();

    /** @brief Holds the class count of the two-level fixture. */
    constexpr std::int64_t K_CLASSES = 3;

    /** @brief Returns the two-level layout: grid units 1 by 1, 2 by 1.5; 1.5 by 1.5, 2 by 1. */
    AnchorLayout make_two_level_layout()
    {
        AnchorLayout layout;
        layout.anchors = {{0.25f, 0.25f}, {0.5f, 0.375f}, {0.75f, 0.75f}, {1.0f, 0.5f}};
        layout.head_anchors = {{0, 1}, {2, 3}};
        return layout;
    }

    /** @brief Returns @p count head values of a fixed sequence in (-0.8, 0.8). */
    std::vector<float> make_head(std::size_t count)
    {
        std::vector<float> head(count);
        for (std::size_t index = 0; index < count; ++index)
            head[index] = 0.8f * std::sin(0.37f * static_cast<float>(index) + 0.1f);
        return head;
    }

    /** @brief Returns an input over @p head for level @p level of a one-image batch. */
    ShapeRatioDeltaInput make_input(const AnchorLayout& layout, const HeadTrainingOptions& training,
                                    std::int64_t level, std::int64_t side,
                                    const std::vector<float>& head,
                                    const std::vector<TargetAssignment>& assignments)
    {
        ShapeRatioDeltaInput input;
        input.head = SushiRuntime::span<const float>(head.data(), head.size());
        input.shape = HeadShape{1, side, side};
        input.options.num_classes = K_CLASSES;
        input.options.coding = HeadCoding::Logit;
        input.options.size = SizeForm::SquaredSigmoid;
        input.options.scale_xy = 2.0f;
        input.layout = &layout;
        input.head_index = level;
        input.training = &training;
        input.network = NetworkSize{64, 64};
        input.assignments =
            SushiRuntime::span<const TargetAssignment>(assignments.data(), assignments.size());
        return input;
    }

    /** @brief Holds pi in double. */
    constexpr double K_PI = 3.141592653589793;

    /** @brief Holds the anchor slots of each level of the two-level fixture. */
    constexpr std::size_t K_SLOTS = 2;

    /** @brief Holds one box as centre and size in grid units, in double. */
    using Quad = std::array<double, 4>;

    /** @brief Returns the logistic of @p value in double. */
    double logistic(double value)
    {
        return 1.0 / (1.0 + std::exp(-value));
    }

    /** @brief Decodes the slot @p record names, as the shape-ratio delta decodes it. */
    Quad decode_slot(const ShapeRatioDeltaInput& input, const TargetAssignment& record)
    {
        const std::size_t side = static_cast<std::size_t>(input.shape.width);
        const std::size_t cell =
            static_cast<std::size_t>(record.row) * side + static_cast<std::size_t>(record.col);
        const std::size_t slot = cell * K_SLOTS + static_cast<std::size_t>(record.slot);
        const float* entries =
            input.head.data() + slot * static_cast<std::size_t>(5 + K_CLASSES);
        const std::int64_t anchor =
            input.layout->head_anchors[static_cast<std::size_t>(input.head_index)]
                                      [static_cast<std::size_t>(record.slot)];
        const SushiAI::Vision::Detect::Anchor::AnchorSize size =
            input.layout->anchors[static_cast<std::size_t>(anchor)];
        const double scale = static_cast<double>(input.options.scale_xy);
        const double shift = (scale - 1.0) / 2.0;
        const double width = 2.0 * logistic(entries[2]);
        const double height = 2.0 * logistic(entries[3]);
        return {logistic(entries[0]) * scale - shift, logistic(entries[1]) * scale - shift,
                width * width * static_cast<double>(size.width) * static_cast<double>(side),
                height * height * static_cast<double>(size.height) * static_cast<double>(side)};
    }

    /** @brief Returns the IoU, the distance term and the aspect term of a pair, in double. */
    std::array<double, 3> measure_terms(const Quad& box, const Quad& truth)
    {
        const double left = std::max(box[0] - box[2] / 2.0, truth[0] - truth[2] / 2.0);
        const double right = std::min(box[0] + box[2] / 2.0, truth[0] + truth[2] / 2.0);
        const double top = std::max(box[1] - box[3] / 2.0, truth[1] - truth[3] / 2.0);
        const double bottom = std::min(box[1] + box[3] / 2.0, truth[1] + truth[3] / 2.0);
        const double shared = std::max(right - left, 0.0) * std::max(bottom - top, 0.0);
        const double iou = shared / (box[2] * box[3] + truth[2] * truth[3] - shared);

        const double hull_width = std::max(box[0] + box[2] / 2.0, truth[0] + truth[2] / 2.0) -
                                  std::min(box[0] - box[2] / 2.0, truth[0] - truth[2] / 2.0);
        const double hull_height = std::max(box[1] + box[3] / 2.0, truth[1] + truth[3] / 2.0) -
                                   std::min(box[1] - box[3] / 2.0, truth[1] - truth[3] / 2.0);
        const double shift_x = box[0] - truth[0];
        const double shift_y = box[1] - truth[1];
        const double distance = (shift_x * shift_x + shift_y * shift_y) /
                                (hull_width * hull_width + hull_height * hull_height);

        const double gap = std::atan(truth[2] / truth[3]) - std::atan(box[2] / box[3]);
        return {iou, distance, 4.0 * gap * gap / (K_PI * K_PI)};
    }

    /** @brief Returns the trade-off of the aspect term of a pair at its current boxes. */
    double measure_trade_off(const Quad& box, const Quad& truth)
    {
        const std::array<double, 3> terms = measure_terms(box, truth);
        return terms[2] /
               (1.0 - terms[0] + terms[2] + SushiAI::Vision::Detect::K_ASPECT_TRADE_OFF_EPS);
    }

    /** @brief Returns the truth of @p record as centre and size, in double. */
    Quad truth_of(const TargetAssignment& record)
    {
        return {static_cast<double>(record.box_x), static_cast<double>(record.box_y),
                static_cast<double>(record.box_width), static_cast<double>(record.box_height)};
    }

    /**
     * @brief Returns the mean of 1 - complete IoU over the level's assignments, the trade-off
     *        of assignment k taken from @p frozen[k] instead of its own boxes.
     */
    double measure_frozen_box(const ShapeRatioDeltaInput& input,
                              const std::vector<double>& frozen)
    {
        if (input.assignments.empty())
            return 0.0;

        double sum = 0.0;
        for (std::size_t index = 0; index < input.assignments.size(); ++index)
        {
            const TargetAssignment& record = input.assignments[index];
            const std::array<double, 3> terms =
                measure_terms(decode_slot(input, record), truth_of(record));
            sum += 1.0 - (terms[0] - terms[1] - frozen[index] * terms[2]);
        }
        return sum / static_cast<double>(input.assignments.size());
    }

    /**
     * @brief Returns the level's total loss with its box mean replaced by measure_frozen_box.
     * @param measured What measure_shape_ratio_loss returned for @p input.
     */
    double replace_box_term(const ShapeRatioDeltaInput& input, const ShapeRatioLoss& measured,
                            const std::vector<double>& frozen)
    {
        const double box_factor =
            derive_shape_ratio_factors(input).box * static_cast<double>(input.shape.batch);
        return measured.total - box_factor * measured.box +
               box_factor * measure_frozen_box(input, frozen);
    }

    /**
     * @brief Expects every delta of @p input's level to equal -B times the central
     *        difference of the loss by that logit, with the objectness targets and the
     *        trade-off of each complete IoU held at their values on the unshifted head.
     */
    void expect_delta_matches_difference(const AnchorLayout& layout,
                                         const HeadTrainingOptions& training, std::int64_t level,
                                         std::int64_t side,
                                         const std::vector<TargetAssignment>& assignments)
    {
        const std::size_t values = static_cast<std::size_t>(side * side * 2 * (5 + K_CLASSES));
        std::vector<float> head = make_head(values);
        const ShapeRatioDeltaInput base =
            make_input(layout, training, level, side, head, assignments);

        HeadDelta delta;
        SA_EXPECT_OK(compute_shape_ratio_delta(base, delta));
        ASSERT_EQ(delta.delta.size(), values);
        std::vector<float> targets;
        SA_EXPECT_OK(build_objectness_targets(base, targets));
        std::vector<double> frozen;
        for (const TargetAssignment& record : assignments)
            frozen.push_back(measure_trade_off(decode_slot(base, record), truth_of(record)));

        for (std::size_t index = 0; index < values; ++index)
        {
            const float held = head[index];
            head[index] = held + K_STEP;
            const float raised = head[index];
            const ShapeRatioDeltaInput up =
                make_input(layout, training, level, side, head, assignments);
            SA_ASSERT_OK_AND_ASSIGN(
                const ShapeRatioLoss above,
                measure_shape_ratio_loss(
                    up, SushiRuntime::span<const float>(targets.data(), targets.size())));
            const double above_total = replace_box_term(up, above, frozen);
            head[index] = held - K_STEP;
            const float lowered = head[index];
            const ShapeRatioDeltaInput down =
                make_input(layout, training, level, side, head, assignments);
            SA_ASSERT_OK_AND_ASSIGN(
                const ShapeRatioLoss below,
                measure_shape_ratio_loss(
                    down, SushiRuntime::span<const float>(targets.data(), targets.size())));
            const double below_total = replace_box_term(down, below, frozen);
            head[index] = held;

            const double slope = (above_total - below_total) /
                                 (static_cast<double>(raised) - static_cast<double>(lowered));
            EXPECT_NEAR(static_cast<double>(delta.delta[index]), -slope, K_DIFFERENCE_TOLERANCE)
                << "level " << level << ", entry " << index;
        }
    }
} // namespace

/** @brief Tests that the delta of either level is -B times the central difference of its loss. */
TEST(Small_DetectAnchorShapeRatioDelta, TheDeltaIsTheCentralDifferenceOfTheLoss)
{
    const AnchorLayout layout = make_two_level_layout();
    const HeadTrainingOptions training;

    // Truth 0 takes two cells of slot 0; truth 1 slot 1 of level 0 and slot 0 of level 1.
    const std::vector<TargetAssignment> fine = {
        {0, 0, 1, 1, 0.3f, 0.6f, 1.2f, 0.9f, 0, 0},
        {0, 0, 1, 2, -0.7f, 0.6f, 1.2f, 0.9f, 0, 0},
        {0, 1, 2, 3, 0.4f, 0.2f, 2.1f, 1.4f, 2, 1},
    };
    const std::vector<TargetAssignment> coarse = {
        {0, 0, 0, 1, 0.6f, 0.8f, 1.3f, 1.5f, 2, 1},
    };

    expect_delta_matches_difference(layout, training, 0, 4, fine);
    expect_delta_matches_difference(layout, training, 1, 2, coarse);
}

namespace
{
    /**
     * @brief Holds the fixture of the hand cases: level 2 of three, on 2 by 2 cells with one
     *        anchor of one cell and one assignment at cell (1, 0).
     *
     * Zero logits decode to offset 0.5 and side (2 * 0.5)^2 * 1 = 1, which the truth equals.
     */
    struct HandLevel
    {
        AnchorLayout layout;                       /**< Three levels of one anchor each. */
        HeadTrainingOptions training;              /**< The default training options. */
        std::vector<float> head;                   /**< Zero logits of 2 by 2 cells, one class. */
        std::vector<TargetAssignment> assignments; /**< The one assignment. */

        /** @brief Builds the fixture. */
        HandLevel()
        {
            layout.anchors = {{0.125f, 0.125f}, {0.25f, 0.25f}, {0.5f, 0.5f}};
            layout.head_anchors = {{0}, {1}, {2}};
            head.assign(static_cast<std::size_t>(2 * 2 * (5 + 1)), 0.0f);
            assignments = {{0, 0, 1, 0, 0.5f, 0.5f, 1.0f, 1.0f, 0, 0}};
        }

        /** @brief Returns the input of level 2 over the fixture; it points into this object. */
        ShapeRatioDeltaInput input() const
        {
            ShapeRatioDeltaInput input;
            input.head = SushiRuntime::span<const float>(head.data(), head.size());
            input.shape = HeadShape{1, 2, 2};
            input.options.num_classes = 1;
            input.options.scale_xy = 2.0f;
            input.options.size = SizeForm::SquaredSigmoid;
            input.layout = &layout;
            input.head_index = 2;
            input.training = &training;
            input.network = NetworkSize{640, 640};
            input.assignments =
                SushiRuntime::span<const TargetAssignment>(assignments.data(), assignments.size());
            return input;
        }
    };
} // namespace

/** @brief Tests that the objectness target is 1 at the assigned slot and 0 at the others. */
TEST(Small_DetectAnchorShapeRatioDelta, TheObjectnessTargetIsOneAtTheAssignedSlotAndZeroElsewhere)
{
    const HandLevel level;

    std::vector<float> targets;
    SA_EXPECT_OK(build_objectness_targets(level.input(), targets));

    ASSERT_EQ(targets.size(), 4u);
    EXPECT_NEAR(targets[2], 1.0, K_HAND_TOLERANCE);
    EXPECT_EQ(targets[0], 0.0f);
    EXPECT_EQ(targets[1], 0.0f);
    EXPECT_EQ(targets[3], 0.0f);
}

/**
 * @brief Tests the objectness delta of level 2 of three on the hand case.
 *
 * Factor 1 * 1 * 3 / 3 * 0.4 over 4 slots; the gap is 0.5 - 1 at the assigned slot, 0.5 elsewhere.
 */
TEST(Small_DetectAnchorShapeRatioDelta, TheObjectnessDeltaIsTheBalancedGapToTheTarget)
{
    const HandLevel level;

    HeadDelta delta;
    SA_EXPECT_OK(compute_shape_ratio_delta(level.input(), delta));

    EXPECT_NEAR(delta.delta[2 * 6 + 4], 0.05, K_HAND_TOLERANCE);
    EXPECT_NEAR(delta.delta[0 * 6 + 4], -0.05, K_HAND_TOLERANCE);
    EXPECT_NEAR(delta.delta[3 * 6 + 4], -0.05, K_HAND_TOLERANCE);
}

/** @brief Tests that the delta comes with the loss measured against the level's own targets. */
TEST(Small_DetectAnchorShapeRatioDelta, TheDeltaReturnsTheLossItIsTheDerivativeOf)
{
    const HandLevel level;
    std::vector<float> targets;
    SA_EXPECT_OK(build_objectness_targets(level.input(), targets));
    SA_ASSERT_OK_AND_ASSIGN(
        const ShapeRatioLoss measured,
        measure_shape_ratio_loss(level.input(), SushiRuntime::span<const float>(
                                                    targets.data(), targets.size())));

    HeadDelta delta;
    SA_ASSERT_OK_AND_ASSIGN(const ShapeRatioLoss returned,
                            compute_shape_ratio_delta(level.input(), delta));

    EXPECT_DOUBLE_EQ(returned.box, measured.box);
    EXPECT_DOUBLE_EQ(returned.objectness, measured.objectness);
    EXPECT_DOUBLE_EQ(returned.classes, measured.classes);
    EXPECT_DOUBLE_EQ(returned.total, measured.total);
}

/** @brief Tests that the delta counts its one assignment and names the truth row it came from. */
TEST(Small_DetectAnchorShapeRatioDelta, TheDeltaCountsTheAssignmentAndNamesItsTruthRow)
{
    const HandLevel level;

    HeadDelta delta;
    SA_EXPECT_OK(compute_shape_ratio_delta(level.input(), delta));

    EXPECT_EQ(delta.assignments, 1);
    EXPECT_EQ(delta.assigned_row[2], 0);
}

/** @brief Tests the balance lists for three levels and for any other count. */
TEST(Small_DetectAnchorShapeRatioDelta, TheBalanceFollowsTheLevelCount)
{
    EXPECT_DOUBLE_EQ(objectness_balance(3, 0), 4.0);
    EXPECT_DOUBLE_EQ(objectness_balance(3, 1), 1.0);
    EXPECT_DOUBLE_EQ(objectness_balance(3, 2), 0.4);
    EXPECT_DOUBLE_EQ(objectness_balance(4, 2), 0.25);
    EXPECT_DOUBLE_EQ(objectness_balance(5, 3), 0.06);
    EXPECT_DOUBLE_EQ(objectness_balance(5, 4), 0.02);
    EXPECT_DOUBLE_EQ(objectness_balance(2, 1), 1.0);
}

/** @brief Tests that the factors follow the level count, the class count and the input size. */
TEST(Small_DetectAnchorShapeRatioDelta, TheFactorsDeriveFromLevelsClassesAndInputSize)
{
    const AnchorLayout layout = make_two_level_layout();
    const HeadTrainingOptions training;
    const std::vector<float> head;
    const std::vector<TargetAssignment> none;

    ShapeRatioDeltaInput input = make_input(layout, training, 1, 2, head, none);
    input.options.num_classes = 40;
    input.network = NetworkSize{320, 320};

    // Two levels give 3 / 2; 40 classes give 40 / 80; 320 pixels give (320 / 640)^2.
    const ShapeRatioFactors factors = derive_shape_ratio_factors(input);
    EXPECT_NEAR(factors.box, 0.05 * 1.5, K_HAND_TOLERANCE);
    EXPECT_NEAR(factors.classes, 0.5 * 0.5 * 1.5, K_HAND_TOLERANCE);
    EXPECT_NEAR(factors.objectness, 1.0 * 0.25 * 1.5 * 1.0, K_HAND_TOLERANCE);
}

/** @brief Tests that an activated head, exponential sides and an outside assignment are refused. */
TEST(Small_DetectAnchorShapeRatioDelta, RefusesAHeadOrAnAssignmentItCannotRead)
{
    const AnchorLayout layout = make_two_level_layout();
    const HeadTrainingOptions training;
    const std::vector<float> head = make_head(2 * 2 * 2 * (5 + K_CLASSES));
    const std::vector<TargetAssignment> outside = {{0, 0, 2, 0, 0.5f, 0.5f, 1.0f, 1.0f, 0, 0}};
    const std::vector<TargetAssignment> none;
    HeadDelta delta;

    ShapeRatioDeltaInput activated = make_input(layout, training, 1, 2, head, none);
    activated.options.coding = HeadCoding::Activated;
    activated.options.size = SizeForm::Exponential;
    SA_EXPECT_FAILURE(compute_shape_ratio_delta(activated, delta),
                      StatusCode::InvalidDescription, "logits");

    ShapeRatioDeltaInput exponential = make_input(layout, training, 1, 2, head, none);
    exponential.options.size = SizeForm::Exponential;
    SA_EXPECT_FAILURE(compute_shape_ratio_delta(exponential, delta),
                      StatusCode::InvalidDescription, "squared_sigmoid");

    SA_EXPECT_FAILURE(
        compute_shape_ratio_delta(make_input(layout, training, 1, 2, head, outside), delta),
        StatusCode::InvalidDescription, "outside head 1");
}

/**
 * @brief Tests that two records for one slot of one cell are refused, whichever order they sit in.
 */
TEST(Small_DetectAnchorShapeRatioDelta, RefusesTwoAssignmentsToOneSlot)
{
    const AnchorLayout layout = make_two_level_layout();
    const HeadTrainingOptions training;
    const std::vector<float> head = make_head(2 * 2 * 2 * (5 + K_CLASSES));
    const TargetAssignment first = {0, 1, 1, 0, 0.5f, 0.5f, 1.0f, 1.0f, 0, 0};
    const TargetAssignment other = {0, 0, 0, 0, 0.5f, 0.5f, 1.0f, 1.0f, 1, 1};
    TargetAssignment second = first;
    second.label = 2;
    second.truth_row = 1;
    const std::vector<TargetAssignment> adjacent = {first, second, other};
    const std::vector<TargetAssignment> apart = {first, other, second};
    HeadDelta delta;

    SA_EXPECT_FAILURE(
        compute_shape_ratio_delta(make_input(layout, training, 1, 2, head, adjacent), delta),
        StatusCode::InvalidDescription, "two assignments", "image 0, slot 1, cell (1, 0)");
    SA_EXPECT_FAILURE(
        compute_shape_ratio_delta(make_input(layout, training, 1, 2, head, apart), delta),
        StatusCode::InvalidDescription, "two assignments", "image 0, slot 1, cell (1, 0)");
}

/** @brief Tests that a NaN or infinite head value is refused with its index. */
TEST(Small_DetectAnchorShapeRatioDelta, RefusesANonFiniteHeadValue)
{
    const AnchorLayout layout = make_two_level_layout();
    const HeadTrainingOptions training;
    std::vector<float> head = make_head(2 * 2 * 2 * (5 + K_CLASSES));
    head[11] = std::numeric_limits<float>::infinity();
    const std::vector<TargetAssignment> none;
    HeadDelta delta;

    SA_EXPECT_FAILURE(
        compute_shape_ratio_delta(make_input(layout, training, 1, 2, head, none), delta),
        StatusCode::InvalidDescription, "head 1", "at value 11", "finite");
}

/** @brief Tests that an image weight of a half halves the loss and every delta. */
TEST(Small_DetectAnchorShapeRatioDelta, AnImageWeightScalesTheLossAndTheDeltaOfItsImage)
{
    const HandLevel level;
    const std::array<float, 1> weight = {0.5f};
    ShapeRatioDeltaInput weighed = level.input();
    weighed.weights = SushiRuntime::span<const float>(weight.data(), weight.size());
    std::vector<float> targets;
    SA_EXPECT_OK(build_objectness_targets(level.input(), targets));
    const SushiRuntime::span<const float> wanted(targets.data(), targets.size());

    HeadDelta plain_delta;
    HeadDelta weighed_delta;
    SA_EXPECT_OK(compute_shape_ratio_delta(level.input(), plain_delta));
    SA_EXPECT_OK(compute_shape_ratio_delta(weighed, weighed_delta));
    SA_ASSERT_OK_AND_ASSIGN(const ShapeRatioLoss plain,
                            measure_shape_ratio_loss(level.input(), wanted));
    SA_ASSERT_OK_AND_ASSIGN(const ShapeRatioLoss halved,
                            measure_shape_ratio_loss(weighed, wanted));

    ASSERT_EQ(weighed_delta.delta.size(), plain_delta.delta.size());
    for (std::size_t index = 0; index < plain_delta.delta.size(); ++index)
        EXPECT_NEAR(weighed_delta.delta[index], 0.5f * plain_delta.delta[index],
                    K_HAND_TOLERANCE)
            << index;
    EXPECT_NEAR(halved.total, 0.5 * plain.total, K_HAND_TOLERANCE);
}

/** @brief Tests that the objectness target of a slot far from its truth is 0. */
TEST(Small_DetectAnchorShapeRatioDelta, ANegativeCompleteIoUGivesATargetOfZero)
{
    HandLevel level;
    level.assignments[0].box_x = 5.0f;

    std::vector<float> targets;
    SA_EXPECT_OK(build_objectness_targets(level.input(), targets));

    ASSERT_EQ(targets.size(), 4u);
    EXPECT_EQ(targets[2], 0.0f);
}

/**
 * @brief Tests the loss and the objectness delta of a batch of two hand levels.
 *
 * The balance factor is 0.4 and the mean runs over 8 slots, each of cross-entropy ln 2. The loss is
 * 2 * 0.4 * ln 2, and the delta 2 * 2 * 0.4 / 8 times the gap of 0.5.
 */
TEST(Small_DetectAnchorShapeRatioDelta, TheBatchSizeScalesTheLossAndAgainTheDelta)
{
    HandLevel level;
    level.head.assign(static_cast<std::size_t>(2 * 2 * 2 * (5 + 1)), 0.0f);
    ShapeRatioDeltaInput input = level.input();
    input.shape.batch = 2;

    HeadDelta delta;
    SA_EXPECT_OK(compute_shape_ratio_delta(input, delta));
    const std::vector<float> targets(8, 0.0f);
    SA_ASSERT_OK_AND_ASSIGN(
        const ShapeRatioLoss loss,
        measure_shape_ratio_loss(
            input, SushiRuntime::span<const float>(targets.data(), targets.size())));

    EXPECT_NEAR(loss.objectness, std::log(2.0), K_HAND_TOLERANCE);
    EXPECT_NEAR(loss.total, 0.8 * std::log(2.0), K_HAND_TOLERANCE);
    EXPECT_NEAR(delta.delta[2 * 6 + 4], 0.1, K_HAND_TOLERANCE);
    EXPECT_NEAR(delta.delta[6 * 6 + 4], -0.1, K_HAND_TOLERANCE);
}

/** @brief Tests that the weight of one image leaves the deltas of the other as they are. */
TEST(Small_DetectAnchorShapeRatioDelta, AnImageWeightLeavesTheOtherImagesAlone)
{
    HandLevel level;
    level.head.assign(static_cast<std::size_t>(2 * 2 * 2 * (5 + 1)), 0.0f);
    const std::array<float, 2> weights = {1.0f, 0.5f};
    ShapeRatioDeltaInput input = level.input();
    input.shape.batch = 2;
    input.weights = SushiRuntime::span<const float>(weights.data(), weights.size());

    HeadDelta delta;
    SA_EXPECT_OK(compute_shape_ratio_delta(input, delta));

    EXPECT_NEAR(delta.delta[0 * 6 + 4], -0.1, K_HAND_TOLERANCE);
    EXPECT_NEAR(delta.delta[4 * 6 + 4], -0.05, K_HAND_TOLERANCE);
}

/**
 * @brief Tests the class loss and delta of the hand level under two classes.
 *
 * The factor is 0.5 * 2 / 80 * 3 / 3 over one assignment and two classes, the gap a half.
 */
TEST(Small_DetectAnchorShapeRatioDelta, TheClassDeltaIsTheGapToTheOneHotClass)
{
    HandLevel level;
    level.head.assign(static_cast<std::size_t>(2 * 2 * (5 + 2)), 0.0f);
    level.assignments[0].label = 1;
    ShapeRatioDeltaInput input = level.input();
    input.options.num_classes = 2;

    HeadDelta delta;
    SA_EXPECT_OK(compute_shape_ratio_delta(input, delta));
    const std::vector<float> targets(4, 0.0f);
    SA_ASSERT_OK_AND_ASSIGN(
        const ShapeRatioLoss loss,
        measure_shape_ratio_loss(
            input, SushiRuntime::span<const float>(targets.data(), targets.size())));

    EXPECT_NEAR(loss.classes, std::log(2.0), K_HAND_TOLERANCE);
    EXPECT_FLOAT_EQ(delta.delta[2 * 7 + 5], -0.003125f);
    EXPECT_FLOAT_EQ(delta.delta[2 * 7 + 6], 0.003125f);
    EXPECT_EQ(delta.delta[0 * 7 + 5], 0.0f);
    EXPECT_EQ(delta.assigned_class[2], 1);
}

/** @brief Tests that a head of one class has neither a class loss nor a class delta. */
TEST(Small_DetectAnchorShapeRatioDelta, OneClassHasNoClassTerm)
{
    const HandLevel level;

    HeadDelta delta;
    SA_EXPECT_OK(compute_shape_ratio_delta(level.input(), delta));
    const std::vector<float> targets(4, 0.0f);
    SA_ASSERT_OK_AND_ASSIGN(
        const ShapeRatioLoss loss,
        measure_shape_ratio_loss(
            level.input(), SushiRuntime::span<const float>(targets.data(), targets.size())));

    EXPECT_EQ(loss.classes, 0.0);
    EXPECT_EQ(delta.delta[2 * 6 + 5], 0.0f);
}

/** @brief Tests that a level without assignments has an objectness term alone. */
TEST(Small_DetectAnchorShapeRatioDelta, ALevelWithoutAssignmentsTrainsItsObjectnessAlone)
{
    HandLevel level;
    level.assignments.clear();

    HeadDelta delta;
    SA_EXPECT_OK(compute_shape_ratio_delta(level.input(), delta));
    const std::vector<float> targets(4, 0.0f);
    SA_ASSERT_OK_AND_ASSIGN(
        const ShapeRatioLoss loss,
        measure_shape_ratio_loss(
            level.input(), SushiRuntime::span<const float>(targets.data(), targets.size())));

    EXPECT_EQ(loss.box, 0.0);
    EXPECT_NEAR(loss.total, 0.4 * std::log(2.0), K_HAND_TOLERANCE);
    EXPECT_NEAR(delta.delta[2 * 6 + 4], -0.05, K_HAND_TOLERANCE);
    EXPECT_EQ(delta.delta[2 * 6 + 0], 0.0f);
    EXPECT_EQ(delta.assignments, 0);
    EXPECT_EQ(delta.assigned_row[2], -1);
}

/** @brief Tests that a slot whose decoded sides vanish gets finite box deltas. */
TEST(Small_DetectAnchorShapeRatioDelta, ABoxWithoutAreaKeepsItsDeltasFinite)
{
    HandLevel level;
    level.head[2 * 6 + 2] = -200.0f;
    level.head[2 * 6 + 3] = -200.0f;

    HeadDelta delta;
    SA_EXPECT_OK(compute_shape_ratio_delta(level.input(), delta));

    EXPECT_EQ(SushiAI::Vision::Detect::first_non_finite(SushiRuntime::span<const float>(
                  delta.delta.data(), delta.delta.size())),
              -1);
}

/** @brief Tests that an assignment to a class the head has not is refused. */
TEST(Small_DetectAnchorShapeRatioDelta, RefusesAnAssignmentToAClassOutsideTheHead)
{
    HandLevel level;
    level.assignments[0].label = 1;
    HeadDelta delta;

    SA_EXPECT_FAILURE(compute_shape_ratio_delta(level.input(), delta),
                      StatusCode::InvalidDescription, "outside head 2", "class 1");
}

/** @brief Tests that objectness targets of another size than the slots are refused. */
TEST(Small_DetectAnchorShapeRatioDelta, RefusesTargetsThatDoNotCoverTheSlots)
{
    const HandLevel level;
    const std::vector<float> targets(3, 0.0f);

    SA_EXPECT_FAILURE(measure_shape_ratio_loss(level.input(), SushiRuntime::span<const float>(
                                                                  targets.data(), targets.size())),
                      StatusCode::InvalidDescription, "4 slots", "got 3");
}

/** @brief Tests that a missing layout, too many levels or a short head span is refused. */
TEST(Small_DetectAnchorShapeRatioDelta, RefusesALevelItCannotWeigh)
{
    HandLevel level;
    HeadDelta delta;

    ShapeRatioDeltaInput bare = level.input();
    bare.layout = nullptr;
    SA_EXPECT_FAILURE(compute_shape_ratio_delta(bare, delta), StatusCode::InvalidDescription,
                      "needs a layout");

    ShapeRatioDeltaInput brief = level.input();
    brief.head = SushiRuntime::span<const float>(level.head.data(), level.head.size() - 1);
    SA_EXPECT_FAILURE(compute_shape_ratio_delta(brief, delta), StatusCode::InvalidDescription,
                      "24 values", "got 23");

    level.layout.head_anchors.resize(6, {0});
    SA_EXPECT_FAILURE(compute_shape_ratio_delta(level.input(), delta),
                      StatusCode::InvalidDescription, "at most 5 levels", "has 6");
}

/** @brief Tests that a refused level leaves the delta and the targets as they were. */
TEST(Small_DetectAnchorShapeRatioDelta, ARefusedLevelLeavesItsResultsUntouched)
{
    HandLevel level;
    level.assignments[0].row = 2;
    HeadDelta delta;
    delta.delta = {7.0f};
    std::vector<float> targets = {3.0f};

    SA_EXPECT_FAILURE(compute_shape_ratio_delta(level.input(), delta),
                      StatusCode::InvalidDescription, "outside head 2");
    SA_EXPECT_FAILURE(build_objectness_targets(level.input(), targets),
                      StatusCode::InvalidDescription, "outside head 2");

    EXPECT_EQ(delta.delta, std::vector<float>{7.0f});
    EXPECT_EQ(targets, std::vector<float>{3.0f});
}

/** @brief Tests that a level outside its count and a count above five stop the process. */
TEST(Medium_DetectAnchorShapeRatioDeltaFatal, TheBalanceStopsOnALevelItHasNoWeightFor)
{
    SA_EXPECT_FATAL((void)objectness_balance(3, 3), "level 3 of 3");
    SA_EXPECT_FATAL((void)objectness_balance(6, 0), "level 0 of 6");
}

/** @brief Tests that a weight count other than the batch is refused. */
TEST(Small_DetectAnchorShapeRatioDelta, AWeightCountThatIsNotTheBatchIsRefused)
{
    const HandLevel level;
    const std::array<float, 2> weights = {1.0f, 1.0f};
    ShapeRatioDeltaInput input = level.input();
    input.weights = SushiRuntime::span<const float>(weights.data(), weights.size());
    HeadDelta delta;

    SA_EXPECT_FAILURE(compute_shape_ratio_delta(input, delta), StatusCode::InvalidDescription,
                      "image weights");
}
