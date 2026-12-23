/**************************************************************************/
/* region_leaves.hpp                                                      */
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
 * @file region_leaves.hpp
 * @brief Declares the four leaves the region-overlap objectives share, for this module alone.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>

#include <SushiAI/data/dataset.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/train/objective.hpp>
#include <SushiAI/vision/training/pixel_extents.hpp>
#include <SushiAI/vision/training/pixel_losses.hpp>

namespace SushiAI::Vision::Training::Detail
{
    /** @brief Declares the leaves fill_dice_targets() writes and requires the mask role. */
    void declare_region_leaves(const Graph::GraphBuilder& builder, Train::ObjectiveLeaves& leaves,
                               const PixelExtents& extents, DType dtype);

    /**
     * @brief Writes the leaves from the mask role of @p batch with fill_dice_targets().
     * @return InvalidDescription for a batch with no mask role, or what the fill refuses.
     */
    [[nodiscard]] Status feed_region_leaves(const Data::Batch& batch,
                                            const Train::ObjectiveLeaves& leaves,
                                            Graph::TensorPool& pool, std::int64_t classes,
                                            std::int32_t ignore_index);

    /** @brief Returns the operands of the leaves declare_region_leaves() added. */
    [[nodiscard]] DiceOperands region_operands(const Train::ObjectiveLeaves& leaves);

} // namespace SushiAI::Vision::Training::Detail
