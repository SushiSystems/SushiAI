/**************************************************************************/
/* pixel_losses.hpp                                                       */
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
 * @file pixel_losses.hpp
 * @brief Declares the loss graphs that compare [R, C] scores with one class per row.
 * @author Mustafa Garip
 */

#pragma once

#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/ir.hpp>

namespace SushiAI::Vision::Training
{
    /** @brief Holds the term added to a Dice denominator, which keeps an absent class finite. */
    inline constexpr double K_DICE_EPSILON = 1e-6;

    /**
     * @brief Emits minus the sum over rows of weight[r] * log_softmax(logits)[r, label[r]].
     * @param logits [R, C] scores of a real floating type.
     * @param labels The INT32 [R] leaf fill_pixel_targets() writes.
     * @param weights The [R, 1] leaf it writes, of the type of @p logits.
     * @pre The shapes and the types are as stated; anything else stops the process.
     * @return The id of a 1-element value; the failure of an emission the builder refuses.
     */
    [[nodiscard]] Graph::Traced emit_pixel_cross_entropy(const Graph::GraphBuilder& builder,
                                                         const Graph::Graph& graph,
                                                         Graph::ValueID logits,
                                                         Graph::ValueID labels,
                                                         Graph::ValueID weights) noexcept;

    /** @brief Holds the four leaves fill_dice_targets() writes, as values of one graph. */
    struct DiceOperands
    {
        Graph::ValueID labels = Graph::K_NO_VALUE;        /**< INT32 [R]. */
        Graph::ValueID kept = Graph::K_NO_VALUE;          /**< [R, 1]. */
        Graph::ValueID class_pixels = Graph::K_NO_VALUE;  /**< [C]. */
        Graph::ValueID class_weights = Graph::K_NO_VALUE; /**< [C]. */
    };

    /**
     * @brief Emits the sum over classes of weight[c] * (1 - 2 I[c] / (P[c] + Y[c] + eps)),
     *        the terms README.md defines over softmax(logits).
     * @param logits [R, C] scores of a real floating type, which the real operands share.
     * @pre The shapes and the types are as stated; anything else stops
     *      the process.
     * @return The id of a 1-element value; the failure of an emission the builder refuses.
     */
    [[nodiscard]] Graph::Traced emit_soft_dice(const Graph::GraphBuilder& builder,
                                               const Graph::Graph& graph, Graph::ValueID logits,
                                               const DiceOperands& operands) noexcept;

    /** @brief Holds the weights of the Tversky index and the focusing exponent of its miss. */
    struct TverskyWeights
    {
        double false_positive = 0.3; /**< alpha, the weight of predicted mass outside a class. */
        double false_negative = 0.7; /**< beta, the weight of the class's missed pixels. */
        double gamma = 4.0 / 3.0;    /**< A class's miss is raised to 1 / gamma. */
    };

    /**
     * @brief Emits the sum over classes of weight[c] * (1 - TI[c])^(1 / gamma), TI[c] being
     *        I / (I + alpha (P - I) + beta (Y - I) + eps / 2) over softmax(logits).
     * @param logits [R, C] scores of a real floating type, which the real operands share.
     * @pre As emit_soft_dice(); alpha and beta at least 0 and gamma above 0.
     * @return The id of a 1-element value; the failure of an emission the builder refuses.
     */
    [[nodiscard]] Graph::Traced emit_focal_tversky(const Graph::GraphBuilder& builder,
                                                   const Graph::Graph& graph,
                                                   Graph::ValueID logits,
                                                   const DiceOperands& operands,
                                                   const TverskyWeights& weights) noexcept;

} // namespace SushiAI::Vision::Training
