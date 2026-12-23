/**************************************************************************/
/* quantize.cpp                                                           */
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
 * @file quantize.cpp
 * @brief Records the fake quantisation operations through their device kernel.
 * @author Mustafa Garip
 */

#include <SushiAI/graph/lowering/quantize.hpp>

#include <array>

#include <SushiBLAS/tensor/tensor.hpp>

#include <SushiAI/device_kernels/graph_kernels.hpp>
#include <SushiAI/graph/fake_quant_grid.hpp>
#include <SushiAI/graph/lowering/context.hpp>

namespace SushiAI
{
    namespace Graph
    {
        Status lower_fake_quantize(const LoweringContext& context) noexcept
        {
            context.require_arity(2, 1);

            const FakeQuantGrid grid = read_fake_quant_grid(context.node().attributes);
            const SushiBLAS::Tensor& x = context.input(0);
            const SushiBLAS::Tensor& scale = context.input(1);
            SA_TRY_ASSIGN(SushiBLAS::Tensor& out, context.output(0));

            const OpID op = context.node().op;
            const Ops::OpName& name = op == Ops::K_FAKE_QUANTIZE.id ? Ops::K_FAKE_QUANTIZE
                : op == Ops::K_FAKE_QUANTIZE_MASK.id ? Ops::K_FAKE_QUANTIZE_MASK
                                                     : Ops::K_FAKE_QUANTIZE_STEP;
            const DeviceKernels::FakeQuantPart part =
                op == Ops::K_FAKE_QUANTIZE.id ? DeviceKernels::FakeQuantPart::Value
                : op == Ops::K_FAKE_QUANTIZE_MASK.id ? DeviceKernels::FakeQuantPart::Mask
                                                     : DeviceKernels::FakeQuantPart::Step;

            DeviceKernels::record_fake_quantize(
                context.recorder(), x, scale, out, part, grid.axis == QuantAxis::Leading,
                std::array<double, 3>{static_cast<double>(grid.q_min),
                                      static_cast<double>(grid.q_max),
                                      static_cast<double>(grid.zero_point)},
                name.name.data(), name.id);
            context.count(1);
            return Status();
        }
    } // namespace Graph
} // namespace SushiAI
