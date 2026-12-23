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
 * @brief Implements the straight-through and step size gradients of a fake quantisation.
 * @author Mustafa Garip
 */

#include <SushiAI/autograd/rules/quantize.hpp>

#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/fake_quant_grid.hpp>

namespace SushiAI
{
    namespace Autograd
    {
        void fake_quantize_backward(const GradientTape& tape) noexcept
        {
            const Graph::ValueID dy = tape.output_grad(0);
            if (dy == Graph::K_NO_VALUE) return;

            // The grid and the shapes are copied out before the first emission.
            const Graph::FakeQuantGrid grid = Graph::read_fake_quant_grid(tape.node().attributes);
            const Graph::ValueID x = tape.input(0);
            const Graph::ValueID scale = tape.input(1);
            const Shape shape = tape.graph().value(x).shape;
            const Shape scales = tape.graph().value(scale).shape;
            const Graph::GraphBuilder& builder = tape.builder();

            if (tape.input_requires_grad(0))
                tape.contribute_input(
                    0, builder.mul(dy, builder.fake_quantize_mask(x, scale, grid)));
            if (!tape.input_requires_grad(1))
                return;

            const Graph::Traced term =
                builder.mul(dy, builder.fake_quantize_step(x, scale, grid));
            const Graph::Traced summed =
                grid.axis == Graph::QuantAxis::PerTensor
                    ? builder.sum_along(
                          builder.reshape(term, Shape{shape.num_elements(), 1}), Shape{1},
                          Graph::BroadcastSide::Trailing)
                    : builder.sum_along(term, scales,
                                        grid.axis == Graph::QuantAxis::Leading
                                            ? Graph::BroadcastSide::Leading
                                            : Graph::BroadcastSide::Trailing);
            tape.contribute_input(1, builder.scale(summed, grid.gradient_scale));
        }
    } // namespace Autograd
} // namespace SushiAI
