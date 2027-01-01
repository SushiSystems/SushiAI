/**************************************************************************/
/* detection_decode.cpp                                                   */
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
 * @file detection_decode.cpp
 * @brief Implements the lowering rules that turn detection heads into boxes, scores and best rows.
 * @author Mustafa Garip
 */

#include <SushiAI/graph/lowering/detection_decode.hpp>

#include <SushiAI/device_kernels/detection_decode_kernels.hpp>
#include <SushiAI/failure/check.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/graph/anchor_slot.hpp>
#include <SushiAI/graph/lowering/context.hpp>
#include <SushiAI/ops/ops.hpp>

namespace SushiAI
{
    namespace Graph
    {
        namespace
        {
            /** @brief Returns the name the kernels give @p coding. */
            [[nodiscard]] DeviceKernels::SlotCoding slot_coding_of(AnchorCoding coding)
            {
                switch (coding)
                {
                    case AnchorCoding::Logistic:
                        return DeviceKernels::SlotCoding::Logistic;
                    case AnchorCoding::SquaredLogistic:
                        return DeviceKernels::SlotCoding::SquaredLogistic;
                    case AnchorCoding::Activated:
                        return DeviceKernels::SlotCoding::Activated;
                    case AnchorCoding::Offset:
                        return DeviceKernels::SlotCoding::Offset;
                }
                SA_FATAL("an anchor decode node holds a coding outside AnchorCoding");
            }
        } // namespace

        Status lower_free_box_decode(const LoweringContext& context) noexcept
        {
            context.require_arity(1, 1);

            SA_TRY_ASSIGN(SushiBLAS::Tensor& boxes, context.output(0));
            DeviceKernels::record_free_box_decode(
                context.recorder(), context.input(0),
                static_cast<float>(context.node().attributes.get(0)), boxes,
                Ops::K_FREE_BOX_DECODE.name.data());
            context.count(1);
            return Status();
        }

        Status lower_anchor_decode(const LoweringContext& context) noexcept
        {
            context.require_arity(1, 3);

            const AnchorSlot slot = read_anchor_slot(context.node().attributes);
            DeviceKernels::AnchorSlotGeometry geometry;
            geometry.slot = slot.slot;
            geometry.coding = slot_coding_of(slot.coding);
            geometry.scale_xy = static_cast<float>(slot.scale_xy);
            geometry.stride_x = static_cast<float>(slot.stride_x);
            geometry.stride_y = static_cast<float>(slot.stride_y);
            geometry.anchor_width = static_cast<float>(slot.anchor_width);
            geometry.anchor_height = static_cast<float>(slot.anchor_height);

            SA_TRY_ASSIGN(SushiBLAS::Tensor& boxes, context.output(0));
            SA_TRY_ASSIGN(SushiBLAS::Tensor& scores, context.output(1));
            SA_TRY_ASSIGN(SushiBLAS::Tensor& best, context.output(2));
            DeviceKernels::record_anchor_decode(context.recorder(), context.input(0), geometry,
                                                boxes, scores, best,
                                                Ops::K_ANCHOR_DECODE.name.data());
            context.count(1);
            return Status();
        }

        Status lower_top_rows(const LoweringContext& context) noexcept
        {
            context.require_arity(1, 1);

            SA_TRY_ASSIGN(SushiBLAS::Tensor& positions, context.output(0));
            DeviceKernels::record_top_rows(context.recorder(), context.input(0), positions,
                                           Ops::K_TOP_ROWS.name.data(), Ops::K_TOP_ROWS.id);
            context.count(1);
            return Status();
        }
    } // namespace Graph
} // namespace SushiAI
