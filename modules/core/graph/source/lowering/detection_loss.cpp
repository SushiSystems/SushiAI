/**************************************************************************/
/* detection_loss.cpp                                                     */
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
 * @file detection_loss.cpp
 * @brief Implements the lowering rows of the summed detection losses and their gradients.
 * @author Mustafa Garip
 */

#include <SushiAI/graph/lowering/detection_loss.hpp>

#include <cstddef>
#include <SushiAI/device_kernels/detection_loss_kernels.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/graph/lowering/context.hpp>
#include <SushiAI/ops/ops.hpp>

namespace SushiAI
{
    namespace Graph
    {
        namespace
        {
            /** @brief Counts the operands of FREE_BOX_LOSS ahead of the bin weights. */
            constexpr std::size_t K_BOX_OPERANDS = 5;

            /** @brief Returns operands 0 to 5 of the node; the last only when @p distributed. */
            [[nodiscard]] DeviceKernels::FreeBoxOperands box_operands_of(
                const LoweringContext& context, bool distributed)
            {
                return DeviceKernels::FreeBoxOperands{
                    context.input(0), context.input(1), context.input(2),
                    context.input(3), context.input(4),
                    distributed ? &context.input(K_BOX_OPERANDS) : nullptr};
            }
        } // namespace

        Status lower_logistic_loss(const LoweringContext& context) noexcept
        {
            context.require_arity_at_least(2, 1);

            const bool weighted = context.node().inputs.size() > 2;
            SA_TRY_ASSIGN(SushiBLAS::Tensor& loss, context.output(0));

            DeviceKernels::record_logistic_loss(
                context.recorder(), context.input(0), context.input(1),
                weighted ? &context.input(2) : nullptr, loss, Ops::K_LOGISTIC_LOSS.name.data(),
                Ops::K_LOGISTIC_LOSS.id);
            context.count(1);
            return Status();
        }

        Status lower_logistic_loss_backward(const LoweringContext& context) noexcept
        {
            context.require_arity_at_least(3, 1);

            const bool weighted = context.node().inputs.size() > 3;
            SA_TRY_ASSIGN(SushiBLAS::Tensor& dlogits, context.output(0));

            DeviceKernels::record_logistic_loss_backward(
                context.recorder(), context.input(0), context.input(1), context.input(2),
                weighted ? &context.input(3) : nullptr, dlogits,
                Ops::K_LOGISTIC_LOSS_BACKWARD.name.data());
            context.count(1);
            return Status();
        }

        Status lower_free_box_loss(const LoweringContext& context) noexcept
        {
            context.require_arity_at_least(K_BOX_OPERANDS, 1);

            const bool distributed = context.node().inputs.size() > K_BOX_OPERANDS;
            SA_TRY_ASSIGN(SushiBLAS::Tensor& box, context.output(0));
            SushiBLAS::Tensor* distribution = nullptr;
            if (distributed)
            {
                SA_TRY_ASSIGN(SushiBLAS::Tensor& sum, context.output(1));
                distribution = &sum;
            }

            DeviceKernels::record_free_box_loss(
                context.recorder(), box_operands_of(context, distributed), box, distribution,
                Ops::K_FREE_BOX_LOSS.name.data(), Ops::K_FREE_BOX_LOSS.id);
            context.count(1);
            return Status();
        }

        Status lower_free_box_loss_backward(const LoweringContext& context) noexcept
        {
            context.require_arity_at_least(K_BOX_OPERANDS + 1, 1);

            // The gradients of the sums follow the operands: one, or two after bin weights.
            const bool distributed = context.node().inputs.size() > K_BOX_OPERANDS + 1;
            const std::size_t gradients = distributed ? K_BOX_OPERANDS + 1 : K_BOX_OPERANDS;
            SA_TRY_ASSIGN(SushiBLAS::Tensor& dboxes, context.output(0));

            DeviceKernels::record_free_box_loss_backward(
                context.recorder(), box_operands_of(context, distributed),
                context.input(gradients),
                distributed ? &context.input(gradients + 1) : nullptr, dboxes,
                Ops::K_FREE_BOX_LOSS_BACKWARD.name.data());
            context.count(1);
            return Status();
        }
    } // namespace Graph
} // namespace SushiAI
