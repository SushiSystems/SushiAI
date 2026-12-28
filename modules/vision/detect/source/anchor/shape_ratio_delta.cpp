/**************************************************************************/
/* shape_ratio_delta.cpp                                                  */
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
 * @file shape_ratio_delta.cpp
 * @brief Implements the loss and delta of one anchor head under the shape-ratio assignment.
 * @author Mustafa Garip
 * @see modules/vision/detect/README.md
 */

#include <SushiAI/vision/detect/anchor/shape_ratio_delta.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <SushiAI/failure/check.hpp>
#include <SushiAI/vision/detect/box_format.hpp>
#include <SushiAI/vision/detect/float_order.hpp>
#include <SushiAI/vision/detect/iou.hpp>
#include <SushiAI/vision/detect/iou_gradient.hpp>

#include "logistic.hpp"
#include "slot_decode.hpp"

namespace SushiAI
{
    namespace Vision::Detect::Anchor
    {
        namespace
        {
            using Detail::SlotBox;
            using Detail::SlotFrame;
            using Detail::SquaredSigmoidRule;

            /** @brief Holds the level count the base gains were chosen for. */
            constexpr double K_BASE_LEVELS = 3.0;

            /** @brief Holds the class count the class gain was chosen for. */
            constexpr double K_BASE_CLASSES = 80.0;

            /** @brief Holds the side in pixels of the input the objectness gain was chosen for. */
            constexpr double K_BASE_SIDE = 640.0;

            /** @brief Holds the objectness balance of three levels, the finest first. */
            constexpr std::array<double, 3> K_THREE_LEVEL_BALANCE = {4.0, 1.0, 0.4};

            /** @brief Holds the objectness balance of any other level count, the finest first. */
            constexpr std::array<double, static_cast<std::size_t>(K_MAX_BALANCED_LEVELS)>
                K_LEVEL_BALANCE = {4.0, 1.0, 0.25, 0.06, 0.02};

            /** @brief Holds the row and the class of a slot no truth was assigned to. */
            constexpr std::int64_t K_UNASSIGNED = -1;

            /** @brief Holds a box as x centre, y centre, width and height, or as its corners. */
            using Box = std::array<float, K_BOX_VALUES>;

            /** @brief Holds a decoded slot and its truth, in grid units from the slot's cell. */
            struct BoxPair
            {
                Box predicted; /**< Centre and size the slot decodes to. */
                Box truth;     /**< Centre and size of the assigned truth. */
            };

            /** @brief Reads one validated level: its extents, its slots and their boxes. */
            class LevelView final
            {
                public:
                    /**
                     * @brief Builds the view of @p input, which it refers to.
                     * @pre The layout holds the head and every extent is positive.
                     */
                    explicit LevelView(const ShapeRatioDeltaInput& input) noexcept
                        : input_(input),
                          anchors_(input.layout->head_anchors[
                              static_cast<std::size_t>(input.head_index)]),
                          height_(static_cast<std::size_t>(input.shape.height)),
                          width_(static_cast<std::size_t>(input.shape.width)),
                          images_(static_cast<std::size_t>(input.shape.batch)),
                          classes_(static_cast<std::size_t>(input.options.num_classes)),
                          frame_(Detail::make_slot_frame(height_, width_, input.options.scale_xy))
                    {

                    }

                    /** @brief Returns the slots of one image, `H * W * A`. */
                    [[nodiscard]] std::size_t image_slots() const noexcept
                    {
                        return height_ * width_ * anchors_.size();
                    }

                    /** @brief Returns the slots of the batch, `B * H * W * A`. */
                    [[nodiscard]] std::size_t slots() const noexcept
                    {
                        return images_ * image_slots();
                    }

                    /** @brief Returns the class count C. */
                    [[nodiscard]] std::size_t classes() const noexcept
                    {
                        return classes_;
                    }

                    /** @brief Returns the entries of one slot, `5 + C`. */
                    [[nodiscard]] std::size_t entries() const noexcept
                    {
                        return static_cast<std::size_t>(K_FIRST_CLASS_ENTRY) + classes_;
                    }

                    /** @brief Returns the entries of the slot at @p position of the batch. */
                    [[nodiscard]] const float* logits(std::size_t position) const noexcept
                    {
                        return input_.head.data() + position * entries();
                    }

                    /** @brief Returns the loss weight of image @p image; 1 without weights. */
                    [[nodiscard]] double weight(std::size_t image) const noexcept
                    {
                        return input_.weights.empty()
                                   ? 1.0
                                   : static_cast<double>(input_.weights[image]);
                    }

                    /** @brief Returns the place in `[B, H, W, A]` of the slot of @p record. */
                    [[nodiscard]] std::size_t locate(const TargetAssignment& record) const noexcept
                    {
                        const std::size_t cell = static_cast<std::size_t>(record.row) * width_ +
                                                 static_cast<std::size_t>(record.col);
                        return static_cast<std::size_t>(record.image) * image_slots() +
                               cell * anchors_.size() + static_cast<std::size_t>(record.slot);
                    }

                    /** @brief Decodes the slot of @p record and lays it beside its truth. */
                    [[nodiscard]] BoxPair pair(const TargetAssignment& record) const noexcept
                    {
                        const std::int64_t anchor =
                            anchors_[static_cast<std::size_t>(record.slot)];
                        const SlotBox decoded = Detail::decode_slot<SquaredSigmoidRule>(
                            logits(locate(record)), frame_, static_cast<std::size_t>(record.row),
                            static_cast<std::size_t>(record.col),
                            input_.layout->anchors[static_cast<std::size_t>(anchor)]);

                        BoxPair boxes;
                        boxes.predicted = {decoded.offset_x, decoded.offset_y,
                                           decoded.width * frame_.grid_width,
                                           decoded.height * frame_.grid_height};
                        boxes.truth = {record.box_x, record.box_y, record.box_width,
                                       record.box_height};
                        return boxes;
                    }

                private:
                    const ShapeRatioDeltaInput& input_;        /**< The level's description. */
                    const std::vector<std::int64_t>& anchors_; /**< Anchor of every slot A. */
                    std::size_t height_;                       /**< Grid rows H. */
                    std::size_t width_;                        /**< Grid columns W. */
                    std::size_t images_;                       /**< Images B. */
                    std::size_t classes_;                      /**< Class entries C. */
                    SlotFrame frame_;                          /**< Grid and offset stretch. */
            };

            /** @brief Returns the corners of @p box, given as centre and size. */
            Box corners_of(const Box& box) noexcept
            {
                Box corners{};
                xywh_to_xyxy(SushiRuntime::span<const float>(box.data(), box.size()),
                             SushiRuntime::span<float>(corners.data(), corners.size()));
                return corners;
            }

            /** @brief Names an overlap of two boxes given by their corners. */
            using OverlapFunction = float (*)(SushiRuntime::span<const float>,
                                              SushiRuntime::span<const float>) noexcept;

            /** @brief Returns @p overlap of the two boxes of @p boxes. */
            float measure_overlap(const BoxPair& boxes, OverlapFunction overlap) noexcept
            {
                const Box predicted = corners_of(boxes.predicted);
                const Box truth = corners_of(boxes.truth);
                return overlap(SushiRuntime::span<const float>(predicted.data(), predicted.size()),
                               SushiRuntime::span<const float>(truth.data(), truth.size()));
            }

            /** @brief Returns the cross-entropy of the logistic of @p logit against @p target. */
            double measure_cross_entropy(float logit, double target) noexcept
            {
                const double value = static_cast<double>(logit);
                return std::max(value, 0.0) - value * target +
                       std::log1p(std::exp(-std::abs(value)));
            }

            /** @brief Returns @p target minus the logistic of @p logit. */
            double measure_gap(float logit, double target) noexcept
            {
                return target - Detect::Detail::logistic(static_cast<double>(logit));
            }

            /** @brief Returns 1 for the class of @p record and 0 for any other. */
            double one_hot(const TargetAssignment& record, std::size_t index) noexcept
            {
                return static_cast<std::size_t>(record.label) == index ? 1.0 : 0.0;
            }

            /** @brief Reports whether @p value lies in [0, @p extent). */
            bool is_index(std::int64_t value, std::int64_t extent) noexcept
            {
                return value >= 0 && value < extent;
            }

            /** @brief Checks that the head codes logits with squared sigmoid sides. */
            Status validate_coding(const HeadOptions& options)
            {
                SA_FAIL_IF(options.coding != HeadCoding::Logit, StatusCode::InvalidDescription,
                           "the shape-ratio loss reads heads of logits; the head has another "
                           "coding");
                SA_FAIL_IF(options.size != SizeForm::SquaredSigmoid,
                           StatusCode::InvalidDescription,
                           "the shape-ratio loss decodes sides as squared sigmoids; the head "
                           "needs 'size': 'squared_sigmoid'");
                return Status();
            }

            /** @brief Checks the extents, the head values and the image weights of a level. */
            Status validate_values(const ShapeRatioDeltaInput& input)
            {
                const HeadShape& shape = input.shape;
                SA_FAIL_IF(shape.batch < 1 || shape.height < 1 || shape.width < 1,
                           StatusCode::InvalidDescription,
                           "head {} needs positive extents; got [{}, {}, {}]", input.head_index,
                           shape.batch, shape.height, shape.width);
                SA_FAIL_IF(input.network.height < 1 || input.network.width < 1,
                           StatusCode::InvalidDescription,
                           "the loss of head {} needs a positive network size; got {} by {}",
                           input.head_index, input.network.height, input.network.width);

                const LevelView view(input);
                const std::size_t values = view.slots() * view.entries();
                SA_FAIL_IF(input.head.size() != values, StatusCode::InvalidDescription,
                           "head {} holds {} slots of {} entries, {} values; got {}",
                           input.head_index, view.slots(), view.entries(), values,
                           input.head.size());
                const std::int64_t broken = first_non_finite(input.head);
                SA_FAIL_IF(broken >= 0, StatusCode::InvalidDescription,
                           "head {} holds {} at value {}; every value must be finite",
                           input.head_index, input.head[static_cast<std::size_t>(broken)], broken);

                SA_FAIL_IF(!input.weights.empty() &&
                               input.weights.size() != static_cast<std::size_t>(shape.batch),
                           StatusCode::InvalidDescription,
                           "a batch of {} images takes as many image weights; got {}",
                           shape.batch, input.weights.size());
                return Status();
            }

            /** @brief Checks that every record names a slot and a class, and no slot twice. */
            Status validate_assignments(const ShapeRatioDeltaInput& input)
            {
                const LevelView view(input);
                const std::int64_t anchors = static_cast<std::int64_t>(
                    input.layout->head_anchors[static_cast<std::size_t>(input.head_index)].size());
                std::vector<bool> taken(view.slots(), false);

                for (std::size_t index = 0; index < input.assignments.size(); ++index)
                {
                    const TargetAssignment& record = input.assignments[index];
                    SA_FAIL_IF(!is_index(record.image, input.shape.batch) ||
                                   !is_index(record.slot, anchors) ||
                                   !is_index(record.row, input.shape.height) ||
                                   !is_index(record.col, input.shape.width) ||
                                   !is_index(record.label, input.options.num_classes),
                               StatusCode::InvalidDescription,
                               "assignment {} is outside head {}: image {}, slot {}, cell "
                               "({}, {}), class {}",
                               index, input.head_index, record.image, record.slot, record.row,
                               record.col, record.label);

                    const std::size_t position = view.locate(record);
                    SA_FAIL_IF(taken[position], StatusCode::InvalidDescription,
                               "head {} has two assignments to image {}, slot {}, cell ({}, {})",
                               input.head_index, record.image, record.slot, record.row,
                               record.col);
                    taken[position] = true;
                }
                return Status();
            }

            /** @brief Returns the objectness target of every slot of a validated level. */
            std::vector<float> make_objectness_targets(const LevelView& view,
                                                       const ShapeRatioDeltaInput& input)
            {
                std::vector<float> targets(view.slots(), 0.0f);
                for (const TargetAssignment& record : input.assignments)
                {
                    targets[view.locate(record)] =
                        std::max(measure_overlap(view.pair(record), &complete_iou), 0.0f);
                }
                return targets;
            }

            /** @brief Returns the weighted mean of 1 - complete IoU over the assigned slots. */
            double measure_box_loss(const LevelView& view, const ShapeRatioDeltaInput& input)
            {
                if (input.assignments.empty())
                    return 0.0;

                double sum = 0.0;
                for (const TargetAssignment& record : input.assignments)
                {
                    const double overlap =
                        static_cast<double>(measure_overlap(view.pair(record), &complete_iou));
                    sum += view.weight(static_cast<std::size_t>(record.image)) * (1.0 - overlap);
                }
                return sum / static_cast<double>(input.assignments.size());
            }

            /** @brief Returns the weighted mean objectness cross-entropy over every slot. */
            double measure_objectness_loss(const LevelView& view,
                                           SushiRuntime::span<const float> targets) noexcept
            {
                double sum = 0.0;
                for (std::size_t position = 0; position < view.slots(); ++position)
                {
                    sum += view.weight(position / view.image_slots()) *
                           measure_cross_entropy(view.logits(position)[K_OBJECTNESS_ENTRY],
                                                 static_cast<double>(targets[position]));
                }
                return sum / static_cast<double>(view.slots());
            }

            /** @brief Returns the weighted mean class cross-entropy; 0 for one class. */
            double measure_class_loss(const LevelView& view, const ShapeRatioDeltaInput& input)
            {
                if (input.assignments.empty() || view.classes() < 2)
                    return 0.0;

                double sum = 0.0;
                for (const TargetAssignment& record : input.assignments)
                {
                    const float* logits = view.logits(view.locate(record)) + K_FIRST_CLASS_ENTRY;
                    const double weight = view.weight(static_cast<std::size_t>(record.image));
                    for (std::size_t index = 0; index < view.classes(); ++index)
                        sum += weight * measure_cross_entropy(logits[index],
                                                              one_hot(record, index));
                }
                return sum / static_cast<double>(input.assignments.size() * view.classes());
            }

            /** @brief Returns the slope of a stretched offset whose logit is @p logit. */
            float slope_of_offset(float logit, float stretch) noexcept
            {
                const float share = SquaredSigmoidRule::activate(logit);
                return stretch * share * (1.0f - share);
            }

            /** @brief Returns the slope of a side of length @p side whose logit is @p logit. */
            float slope_of_side(float logit, float side) noexcept
            {
                return 2.0f * side * (1.0f - SquaredSigmoidRule::activate(logit));
            }

            /**
             * @brief Writes the four box deltas of an assigned slot.
             * @param factor Factor of the complete IoU's derivative.
             * @param delta The slot's entries; a component that is not finite, as a box without
             *        area gives, is written as 0.
             */
            void write_box_delta(const float* logits, const BoxPair& boxes, float stretch,
                                 double factor, float* delta) noexcept
            {
                Box gradient{};
                complete_iou_gradient(
                    SushiRuntime::span<const float>(boxes.predicted.data(), K_BOX_VALUES),
                    SushiRuntime::span<const float>(boxes.truth.data(), K_BOX_VALUES),
                    BoxGradient::FixedTradeOff,
                    SushiRuntime::span<float>(gradient.data(), K_BOX_VALUES));

                const Box slopes = {
                    slope_of_offset(logits[K_X_ENTRY], stretch),
                    slope_of_offset(logits[K_Y_ENTRY], stretch),
                    slope_of_side(logits[K_WIDTH_ENTRY], boxes.predicted[K_WIDTH_ENTRY]),
                    slope_of_side(logits[K_HEIGHT_ENTRY], boxes.predicted[K_HEIGHT_ENTRY])};
                for (std::size_t entry = 0; entry < K_BOX_VALUES; ++entry)
                {
                    const double value = factor * static_cast<double>(gradient[entry]) *
                                         static_cast<double>(slopes[entry]);
                    delta[entry] = std::isfinite(value) ? static_cast<float>(value) : 0.0f;
                }
            }

            /** @brief Writes the objectness delta of every slot, @p factor times its gap. */
            void write_objectness_deltas(const LevelView& view, const std::vector<float>& targets,
                                         double factor, std::vector<float>& delta) noexcept
            {
                for (std::size_t position = 0; position < view.slots(); ++position)
                {
                    const double gap =
                        measure_gap(view.logits(position)[K_OBJECTNESS_ENTRY],
                                    static_cast<double>(targets[position]));
                    delta[position * view.entries() + K_OBJECTNESS_ENTRY] =
                        static_cast<float>(factor * gap);
                }
            }

            /** @brief Writes the class deltas of the slot of @p record; none for one class. */
            void write_class_deltas(const LevelView& view, const TargetAssignment& record,
                                    double factor, float* delta) noexcept
            {
                if (view.classes() < 2)
                    return;

                const float* logits = view.logits(view.locate(record)) + K_FIRST_CLASS_ENTRY;
                for (std::size_t index = 0; index < view.classes(); ++index)
                {
                    delta[static_cast<std::size_t>(K_FIRST_CLASS_ENTRY) + index] =
                        static_cast<float>(factor *
                                           measure_gap(logits[index], one_hot(record, index)));
                }
            }

            /** @brief Returns the three means of a checked level and what they add to the loss. */
            ShapeRatioLoss measure_level(const LevelView& view, const ShapeRatioDeltaInput& input,
                                         SushiRuntime::span<const float> targets,
                                         const ShapeRatioFactors& factors)
            {
                ShapeRatioLoss loss;
                loss.box = measure_box_loss(view, input);
                loss.objectness = measure_objectness_loss(view, targets);
                loss.classes = measure_class_loss(view, input);
                loss.total = static_cast<double>(input.shape.batch) *
                             (loss.box * factors.box + loss.objectness * factors.objectness +
                              loss.classes * factors.classes);
                return loss;
            }
        } // namespace

        double objectness_balance(std::int64_t levels, std::int64_t level) noexcept
        {
            SA_FATAL_IF(level < 0 || level >= levels || levels > K_MAX_BALANCED_LEVELS,
                        "objectness_balance has no weight for level {} of {}", level, levels);

            const std::size_t index = static_cast<std::size_t>(level);
            if (levels == static_cast<std::int64_t>(K_THREE_LEVEL_BALANCE.size()))
                return K_THREE_LEVEL_BALANCE[index];
            return K_LEVEL_BALANCE[index];
        }

        ShapeRatioFactors derive_shape_ratio_factors(const ShapeRatioDeltaInput& input) noexcept
        {
            SA_FATAL_IF(input.layout == nullptr || input.training == nullptr,
                        "derive_shape_ratio_factors needs a layout and training options");

            const std::int64_t levels =
                static_cast<std::int64_t>(input.layout->head_anchors.size());
            const double balance = objectness_balance(levels, input.head_index);
            const double level_share = K_BASE_LEVELS / static_cast<double>(levels);
            const double class_share =
                static_cast<double>(input.options.num_classes) / K_BASE_CLASSES;
            const double area_share = static_cast<double>(input.network.width) / K_BASE_SIDE *
                                      (static_cast<double>(input.network.height) / K_BASE_SIDE);

            ShapeRatioFactors factors;
            factors.box = static_cast<double>(input.training->box_gain) * level_share;
            factors.objectness = static_cast<double>(input.training->objectness_gain) *
                                 area_share * level_share * balance;
            factors.classes =
                static_cast<double>(input.training->class_gain) * class_share * level_share;
            return factors;
        }

        Status validate_shape_ratio_delta(const ShapeRatioDeltaInput& input) noexcept
        {
            SA_FAIL_IF(input.layout == nullptr || input.training == nullptr,
                       StatusCode::InvalidDescription,
                       "the shape-ratio loss needs a layout and training options");
            SA_TRY(validate_head(input.options, *input.layout, input.head_index));
            SA_TRY(validate_head_training(*input.training));
            SA_TRY(validate_coding(input.options));

            const std::int64_t levels =
                static_cast<std::int64_t>(input.layout->head_anchors.size());
            SA_FAIL_IF(levels > K_MAX_BALANCED_LEVELS, StatusCode::InvalidDescription,
                       "the shape-ratio loss weighs at most {} levels; the layout has {}",
                       K_MAX_BALANCED_LEVELS, levels);

            SA_TRY(validate_values(input));
            return validate_assignments(input);
        }

        Status build_objectness_targets(const ShapeRatioDeltaInput& input,
                                        std::vector<float>& targets) noexcept
        {
            SA_TRY(validate_shape_ratio_delta(input));

            targets = make_objectness_targets(LevelView(input), input);
            return Status();
        }

        Result<ShapeRatioLoss> measure_shape_ratio_loss(
            const ShapeRatioDeltaInput& input, SushiRuntime::span<const float> targets) noexcept
        {
            SA_TRY(validate_shape_ratio_delta(input));
            const LevelView view(input);
            SA_FAIL_IF(targets.size() != view.slots(), StatusCode::InvalidDescription,
                       "head {} has {} slots and needs as many objectness targets; got {}",
                       input.head_index, view.slots(), targets.size());

            return measure_level(view, input, targets, derive_shape_ratio_factors(input));
        }

        Result<ShapeRatioLoss> compute_shape_ratio_delta(const ShapeRatioDeltaInput& input,
                                                         HeadDelta& result) noexcept
        {
            SA_TRY(validate_shape_ratio_delta(input));
            const LevelView view(input);
            const std::vector<float> targets = make_objectness_targets(view, input);

            result.delta.assign(view.slots() * view.entries(), 0.0f);
            result.assigned_row.assign(view.slots(), K_UNASSIGNED);
            result.assigned_class.assign(view.slots(), K_UNASSIGNED);
            result.assignments = static_cast<std::int64_t>(input.assignments.size());
            result.iou_sum = 0.0;

            // The loss holds one batch size and the delta multiplies its derivative by another.
            const double batch = static_cast<double>(input.shape.batch);
            const double scale = batch * batch;
            const ShapeRatioFactors factors = derive_shape_ratio_factors(input);
            write_objectness_deltas(view, targets,
                                    scale * factors.objectness /
                                        static_cast<double>(view.slots()),
                                    result.delta);

            const double assigned = static_cast<double>(input.assignments.size());
            for (const TargetAssignment& record : input.assignments)
            {
                const std::size_t position = view.locate(record);
                const BoxPair boxes = view.pair(record);
                float* delta = result.delta.data() + position * view.entries();
                write_box_delta(view.logits(position), boxes, input.options.scale_xy,
                                scale * factors.box / assigned, delta);
                write_class_deltas(view, record,
                                   scale * factors.classes /
                                       (assigned * static_cast<double>(view.classes())),
                                   delta);

                result.assigned_row[position] = record.truth_row;
                result.assigned_class[position] = record.label;
                result.iou_sum +=
                    static_cast<double>(measure_overlap(boxes, &intersection_over_union));
            }

            weigh_head_delta(result, input.weights);
            return measure_level(view, input,
                                 SushiRuntime::span<const float>(targets.data(), targets.size()),
                                 factors);
        }

    } // namespace Vision::Detect::Anchor
} // namespace SushiAI
