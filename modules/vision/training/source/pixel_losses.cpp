/**************************************************************************/
/* pixel_losses.cpp                                                       */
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
 * @file pixel_losses.cpp
 * @brief Implements the loss graphs that compare [R, C] scores with one class per row.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/training/pixel_losses.hpp>

#include <cstdint>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/shape/shape.hpp>

#include "loss_operands.hpp"

namespace SushiAI::Vision::Training
{
    namespace
    {
        /** @brief Names the rank of the [R, C] scores the losses read. */
        constexpr std::int32_t K_ROWS_RANK = 2;

        /** @brief Keeps the base of a fractional power above 0, so its gradient stays finite. */
        constexpr double K_SMALLEST_MISS = 1e-7;

        /** @brief Holds the [C] sums both region losses read. */
        struct RegionStatistics
        {
            Graph::ValueID hits = Graph::K_NO_VALUE; /**< I, the probability of the true class. */
            Graph::ValueID mass = Graph::K_NO_VALUE; /**< P, the probability over kept rows. */
        };

        /** @brief Stops the process unless every operand fits @p shape, [R, C]. */
        void require_region_operands(const Detail::LossOperands& checked,
                                     const DiceOperands& operands, const Shape& shape)
        {
            checked.require(operands.kept, Shape{shape[0], 1}, "kept rows");
            checked.require(operands.class_pixels, Shape{shape[1]}, "class pixels");
            checked.require(operands.class_weights, Shape{shape[1]}, "class weights");
        }

        /** @brief Emits the per-class sums of softmax(logits) over the rows of @p shape. */
        [[nodiscard]] Result<RegionStatistics> emit_region_statistics(
            const Graph::GraphBuilder& builder, Graph::ValueID logits,
            const DiceOperands& operands, const Shape& shape) noexcept
        {
            const std::int64_t rows = shape[0];
            const std::int64_t classes = shape[1];
            SA_TRY_ASSIGN(const Graph::ValueID probabilities, builder.softmax(logits));

            // An ignored label is outside [0, classes): the pixel adds nothing to any class.
            SA_TRY_ASSIGN(const Graph::ValueID picked,
                          builder.take_along(probabilities, operands.labels));
            SA_TRY_ASSIGN(const Graph::ValueID column, builder.reshape(picked, Shape{rows, 1}));

            RegionStatistics region;
            SA_TRY_ASSIGN(region.hits,
                          builder.reshape(
                              builder.scatter_add_rows(column, operands.labels, classes),
                              Shape{classes}));
            // kept transposed times the probabilities sums each class over the kept rows alone.
            SA_TRY_ASSIGN(region.mass,
                          builder.reshape(
                              builder.matmul(operands.kept, probabilities, true, false),
                              Shape{classes}));
            return region;
        }

        /** @brief Emits the sum of @p misses times @p class_weights. */
        [[nodiscard]] Graph::Traced emit_class_mean(const Graph::GraphBuilder& builder,
                                                    Graph::ValueID misses,
                                                    Graph::ValueID class_weights,
                                                    std::int64_t classes) noexcept
        {
            SA_TRY_ASSIGN(const Graph::ValueID weighted, builder.mul(misses, class_weights));
            return builder.sum_rows(builder.reshape(weighted, Shape{classes, 1}));
        }
    } // namespace

    Graph::Traced emit_pixel_cross_entropy(const Graph::GraphBuilder& builder,
                                           const Graph::Graph& graph, Graph::ValueID logits,
                                           Graph::ValueID labels, Graph::ValueID weights) noexcept
    {
        const Detail::LossOperands checked(graph, "per-pixel cross entropy", logits);
        const Shape shape = checked.shape_of(logits, K_ROWS_RANK, "scores");
        const std::int64_t rows = shape[0];
        checked.require(weights, Shape{rows, 1}, "weights");

        // A label outside [0, classes), the ignore index, picks nothing and reads as zero.
        SA_TRY_ASSIGN(const Graph::ValueID picked,
                      builder.take_along(builder.log_softmax(logits), labels));
        SA_TRY_ASSIGN(const Graph::ValueID column, builder.reshape(picked, Shape{rows, 1}));

        return builder.scale(builder.sum_rows(builder.mul(column, weights)), -1.0);
    }

    Graph::Traced emit_soft_dice(const Graph::GraphBuilder& builder, const Graph::Graph& graph,
                                 Graph::ValueID logits, const DiceOperands& operands) noexcept
    {
        const Detail::LossOperands checked(graph, "soft Dice loss", logits);
        const Shape shape = checked.shape_of(logits, K_ROWS_RANK, "scores");
        const std::int64_t classes = shape[1];
        require_region_operands(checked, operands, shape);
        SA_TRY_ASSIGN(const RegionStatistics region,
                      emit_region_statistics(builder, logits, operands, shape));

        SA_TRY_ASSIGN(const Graph::ValueID denominators,
                      builder.add(builder.add(region.mass, operands.class_pixels),
                                  builder.constant_like(region.mass, K_DICE_EPSILON)));
        SA_TRY_ASSIGN(const Graph::ValueID ratios,
                      builder.div(builder.scale(region.hits, 2.0), denominators));
        SA_TRY_ASSIGN(const Graph::ValueID misses,
                      builder.sub(builder.constant_like(ratios, 1.0), ratios));

        return emit_class_mean(builder, misses, operands.class_weights, classes);
    }

    Graph::Traced emit_focal_tversky(const Graph::GraphBuilder& builder,
                                     const Graph::Graph& graph, Graph::ValueID logits,
                                     const DiceOperands& operands,
                                     const TverskyWeights& weights) noexcept
    {
        const Detail::LossOperands checked(graph, "focal Tversky loss", logits);
        const Shape shape = checked.shape_of(logits, K_ROWS_RANK, "scores");
        const std::int64_t classes = shape[1];
        require_region_operands(checked, operands, shape);
        SA_TRY_ASSIGN(const RegionStatistics region,
                      emit_region_statistics(builder, logits, operands, shape));

        // I + alpha (P - I) + beta (Y - I), written so each operand is read once.
        SA_TRY_ASSIGN(const Graph::ValueID weighted_masses,
                      builder.add(builder.scale(region.mass, weights.false_positive),
                                  builder.scale(operands.class_pixels, weights.false_negative)));
        SA_TRY_ASSIGN(const Graph::ValueID denominators,
                      builder.add(builder.add(weighted_masses,
                                              builder.scale(region.hits,
                                                            1.0 - weights.false_positive -
                                                                weights.false_negative)),
                                  builder.constant_like(region.mass, K_DICE_EPSILON / 2.0)));
        SA_TRY_ASSIGN(const Graph::ValueID ratios, builder.div(region.hits, denominators));
        SA_TRY_ASSIGN(Graph::ValueID misses,
                      builder.sub(builder.constant_like(ratios, 1.0), ratios));

        // At gamma 1 the miss is left as it is, so the loss equals Dice at alpha = beta = 0.5.
        if (weights.gamma != 1.0)
        {
            SA_TRY_ASSIGN(misses,
                          builder.pow(builder.maximum(
                                          misses, builder.constant_like(misses, K_SMALLEST_MISS)),
                                      1.0 / weights.gamma));
        }

        return emit_class_mean(builder, misses, operands.class_weights, classes);
    }

} // namespace SushiAI::Vision::Training
