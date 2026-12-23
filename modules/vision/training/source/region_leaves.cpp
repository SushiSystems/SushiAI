/**************************************************************************/
/* region_leaves.cpp                                                      */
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
 * @file region_leaves.cpp
 * @brief Implements the leaves the region-overlap objectives share.
 * @author Mustafa Garip
 */

#include "region_leaves.hpp"

#include <SushiAI/data/roles.hpp>
#include <SushiAI/data/target.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/train/batch_role.hpp>
#include <SushiAI/vision/training/dice_objective.hpp>
#include <SushiAI/vision/training/dice_targets.hpp>

#include "pixel_objective.hpp"

namespace SushiAI::Vision::Training::Detail
{
    void declare_region_leaves(const Graph::GraphBuilder& builder, Train::ObjectiveLeaves& leaves,
                               const PixelExtents& extents, DType dtype)
    {
        const std::int64_t pixels = extents.pixels();
        const std::int64_t classes = extents.classes;
        leaves.add(K_DICE_LABELS_LEAF,
                   builder.input(Shape{pixels}, K_DICE_LABELS_LEAF, DType::Int32));
        leaves.add(K_DICE_KEPT_LEAF, builder.input(Shape{pixels, 1}, K_DICE_KEPT_LEAF, dtype));
        leaves.add(K_DICE_CLASS_PIXELS_LEAF,
                   builder.input(Shape{classes}, K_DICE_CLASS_PIXELS_LEAF, dtype));
        leaves.add(K_DICE_CLASS_WEIGHTS_LEAF,
                   builder.input(Shape{classes}, K_DICE_CLASS_WEIGHTS_LEAF, dtype));
        leaves.require(describe_mask_role(extents));
    }

    Status feed_region_leaves(const Data::Batch& batch, const Train::ObjectiveLeaves& leaves,
                              Graph::TensorPool& pool, std::int64_t classes,
                              std::int32_t ignore_index)
    {
        SA_TRY_ASSIGN(const Data::BatchTarget* const mask,
                      Train::require_batch_role(batch, Data::K_ROLE_MASK));

        DiceLeaves tensors;
        SA_TRY_ASSIGN(tensors.labels, Train::find_leaf_tensor(leaves, K_DICE_LABELS_LEAF, pool));
        SA_TRY_ASSIGN(tensors.kept, Train::find_leaf_tensor(leaves, K_DICE_KEPT_LEAF, pool));
        SA_TRY_ASSIGN(tensors.class_pixels,
                      Train::find_leaf_tensor(leaves, K_DICE_CLASS_PIXELS_LEAF, pool));
        SA_TRY_ASSIGN(tensors.class_weights,
                      Train::find_leaf_tensor(leaves, K_DICE_CLASS_WEIGHTS_LEAF, pool));

        return fill_dice_targets(mask->values, classes, ignore_index, tensors);
    }

    DiceOperands region_operands(const Train::ObjectiveLeaves& leaves)
    {
        return DiceOperands{leaves.at(K_DICE_LABELS_LEAF), leaves.at(K_DICE_KEPT_LEAF),
                            leaves.at(K_DICE_CLASS_PIXELS_LEAF),
                            leaves.at(K_DICE_CLASS_WEIGHTS_LEAF)};
    }

} // namespace SushiAI::Vision::Training::Detail
