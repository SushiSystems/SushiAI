/**************************************************************************/
/* detection_loss_kernels.hpp                                             */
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
 * @file detection_loss_kernels.hpp
 * @brief Declares the kernels of the terms of an anchor-free detection loss and their gradients.
 * @author Mustafa Garip
 * @see modules/core/device_kernels/README.md
 */

#pragma once

#include <SushiRuntime/core/operation_id.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/tensor/tensor.hpp>

#include <SushiAI/device_kernels/export.hpp>

namespace SushiAI
{
    namespace DeviceKernels
    {
        /** @brief Names what the box terms of a level read; boxes are x1 y1 x2 y2 in cells. */
        struct FreeBoxOperands
        {
            const SushiBLAS::Tensor& boxes;       /**< `[B, H, W, 4 * bins]` logits or distances. */
            const SushiBLAS::Tensor& mask;        /**< `[B, H, W, 4]`; 0 where no box is given. */
            const SushiBLAS::Tensor& weight;      /**< `[B, H, W, 1]` weight of a box. */
            const SushiBLAS::Tensor& targets;     /**< `[B, H, W, 4]` assigned boxes. */
            const SushiBLAS::Tensor& points;      /**< `[B, H, W, 2]` anchor points. */
            const SushiBLAS::Tensor* bin_weights; /**< As boxes; null for one bin a side. */
        };

        /**
         * @brief Records the sums over the assigned anchors of `(1 - CIoU) * weight` and of the
         *        cross entropy of each side's bins against their weights.
         * @param box Receives the first sum, one element.
         * @param distribution Receives the second; null when bin_weights is.
         */
        SA_DEVICE_API void record_free_box_loss(SushiBLAS::TaskRecorder& recorder,
                                                const FreeBoxOperands& operands,
                                                SushiBLAS::Tensor& box,
                                                SushiBLAS::Tensor* distribution,
                                                const char* task_name,
                                                SushiRuntime::OperationID op_id);

        /**
         * @brief Records the gradient of both sums by the boxes, 0 where no box is assigned.
         * @param dbox The gradient of the first sum, one element.
         * @param ddistribution The gradient of the second; null when bin_weights is.
         */
        SA_DEVICE_API void record_free_box_loss_backward(
            SushiBLAS::TaskRecorder& recorder, const FreeBoxOperands& operands,
            const SushiBLAS::Tensor& dbox, const SushiBLAS::Tensor* ddistribution,
            SushiBLAS::Tensor& dboxes, const char* task_name);

        /**
         * @brief Records the sum of `(softplus(logit) - logit * target) * weight`.
         * @param weights Shaped as the logits, or null for a weight of 1.
         * @param loss Receives the sum, one element.
         */
        SA_DEVICE_API void record_logistic_loss(SushiBLAS::TaskRecorder& recorder,
                                                const SushiBLAS::Tensor& logits,
                                                const SushiBLAS::Tensor& targets,
                                                const SushiBLAS::Tensor* weights,
                                                SushiBLAS::Tensor& loss, const char* task_name,
                                                SushiRuntime::OperationID op_id);

        /**
         * @brief Records `dloss * (sigmoid(logit) - target) * weight` for each logit.
         * @param dloss The gradient of the sum, one element.
         * @param weights Shaped as the logits, or null for a weight of 1.
         */
        SA_DEVICE_API void record_logistic_loss_backward(SushiBLAS::TaskRecorder& recorder,
                                                         const SushiBLAS::Tensor& dloss,
                                                         const SushiBLAS::Tensor& logits,
                                                         const SushiBLAS::Tensor& targets,
                                                         const SushiBLAS::Tensor* weights,
                                                         SushiBLAS::Tensor& dlogits,
                                                         const char* task_name);
    } // namespace DeviceKernels
} // namespace SushiAI
