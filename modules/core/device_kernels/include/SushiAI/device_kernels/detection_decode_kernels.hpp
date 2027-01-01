/**************************************************************************/
/* detection_decode_kernels.hpp                                           */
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
 * @file detection_decode_kernels.hpp
 * @brief Declares the launchers that turn the outputs of a detection head into boxes and scores.
 * @author Mustafa Garip
 * @see modules/core/device_kernels/README.md
 */

#pragma once

#include <cstdint>

#include <SushiRuntime/core/operation_id.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/tensor/tensor.hpp>

#include <SushiAI/device_kernels/export.hpp>

namespace SushiAI
{
    namespace DeviceKernels
    {
        /** @brief Names how the entries of an anchor slot encode a box and its scores. */
        enum class SlotCoding : std::uint8_t
        {
            Logistic,        /**< Logits; a side is the exponential of its entry. */
            SquaredLogistic, /**< Logits; a side is twice its logistic, squared. */
            Activated,       /**< Entries in (0, 1); a side is its square times four. */
            Offset,          /**< Plain offsets and exponential sides; the scores are logits. */
        };

        /** @brief Places one anchor slot of a head in the pixels of the network input. */
        struct AnchorSlotGeometry
        {
            std::int64_t slot = 0;                    /**< The slot among those of a cell. */
            SlotCoding coding = SlotCoding::Logistic; /**< How the entries are read. */
            float scale_xy = 1.0f;                    /**< Stretch of an offset about 0.5. */
            float stride_x = 1.0f;                    /**< Pixels of a cell along the columns. */
            float stride_y = 1.0f;                    /**< Pixels of a cell along the rows. */
            float anchor_width = 1.0f;                /**< Width of the anchor in pixels. */
            float anchor_height = 1.0f;               /**< Height of the anchor in pixels. */
        };

        /**
         * @brief Records the boxes of one level of an anchor-free head.
         * @param sides `[B, H, W, 4 * bins]` float32 logits, or distances for one bin.
         * @param stride Pixels of a cell.
         * @param boxes Receives `[B * H * W, 4]` centre x, centre y, width and height in pixels.
         */
        SA_DEVICE_API void record_free_box_decode(SushiBLAS::TaskRecorder& recorder,
                                                  const SushiBLAS::Tensor& sides, float stride,
                                                  SushiBLAS::Tensor& boxes,
                                                  const char* task_name);

        /**
         * @brief Records the boxes and the scores of one anchor slot of a head.
         * @param head `[B, H, W, A * (5 + C)]` float32: x, y, width, height, objectness, classes.
         * @param boxes Receives `[B * H * W, 4]` as record_free_box_decode() writes them.
         * @param scores Receives `[B * H * W, C]`, the objectness times each class.
         * @param best Receives `[B * H * W]`, the largest score, or the first that is not finite.
         */
        SA_DEVICE_API void record_anchor_decode(SushiBLAS::TaskRecorder& recorder,
                                                const SushiBLAS::Tensor& head,
                                                const AnchorSlotGeometry& geometry,
                                                SushiBLAS::Tensor& boxes,
                                                SushiBLAS::Tensor& scores,
                                                SushiBLAS::Tensor& best, const char* task_name);

        /**
         * @brief Records the choice of the K largest values of each row of a matrix.
         * @param values `[R, C]` float32; a NaN ranks above every number.
         * @param positions Receives `[R, K]` INT64 positions in the flat matrix, ascending within
         *        a row; of equal values at the cut, the lowest positions are taken.
         * @pre K is at most C.
         */
        SA_DEVICE_API void record_top_rows(SushiBLAS::TaskRecorder& recorder,
                                           const SushiBLAS::Tensor& values,
                                           SushiBLAS::Tensor& positions, const char* task_name,
                                           SushiRuntime::OperationID op_id);
    } // namespace DeviceKernels
} // namespace SushiAI
