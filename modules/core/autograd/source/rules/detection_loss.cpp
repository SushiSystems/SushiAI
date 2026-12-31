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
 * @brief Implements the backward rules of the summed detection losses.
 * @author Mustafa Garip
 */

#include <SushiAI/autograd/rules/detection_loss.hpp>

#include <cstddef>
#include <string>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiLog/text/text_format.hpp>

namespace SushiAI
{
    namespace Autograd
    {
        namespace
        {
            /** @brief Returns whether an operand past the first is on a gradient path. */
            [[nodiscard]] bool differentiates_a_target(const GradientTape& tape)
            {
                for (std::size_t at = 1; at < tape.node().inputs.size(); ++at)
                {
                    if (tape.input_requires_grad(at))
                        return true;
                }

                return false;
            }

            /** @brief Records that @p loss has a gradient for its first operand alone. */
            void refuse_target_gradient(const GradientTape& tape, std::string_view loss)
            {
                tape.observe(Status::from_message(StatusCode::InvalidDescription, [&]()
                {
                    return ::SushiLog::format_text(
                        "{} has a gradient for its predictions alone; pass its targets and "
                        "weights through stop_gradient()", loss);
                }));
            }

            /** @brief Returns @p gradient, or a zero like @p other where it is absent. */
            [[nodiscard]] Graph::Traced present(const GradientTape& tape, Graph::ValueID gradient,
                                                Graph::ValueID other)
            {
                return gradient != Graph::K_NO_VALUE ? Graph::Traced(gradient)
                                                     : tape.builder().constant_like(other, 0.0);
            }
        } // namespace

        void logistic_loss_backward(const GradientTape& tape) noexcept
        {
            const Graph::ValueID dloss = tape.output_grad(0);
            if (dloss == Graph::K_NO_VALUE) return;
            if (differentiates_a_target(tape))
                return refuse_target_gradient(tape, "LOGISTIC_LOSS");
            if (!tape.input_requires_grad(0)) return;

            const Graph::ValueID weights =
                tape.node().inputs.size() > 2 ? tape.input(2) : Graph::K_NO_VALUE;
            tape.contribute_input(0, tape.builder().logistic_loss_backward(
                                         dloss, tape.input(0), tape.input(1), weights));
        }

        void free_box_loss_backward(const GradientTape& tape) noexcept
        {
            const bool distributed = tape.node().outputs.size() > 1;
            const Graph::ValueID dbox = tape.output_grad(0);
            const Graph::ValueID ddistribution =
                distributed ? tape.output_grad(1) : Graph::K_NO_VALUE;
            if (dbox == Graph::K_NO_VALUE && ddistribution == Graph::K_NO_VALUE) return;
            if (differentiates_a_target(tape))
                return refuse_target_gradient(tape, "FREE_BOX_LOSS");
            if (!tape.input_requires_grad(0)) return;

            Graph::FreeBoxValues values;
            values.boxes = tape.input(0);
            values.mask = tape.input(1);
            values.weight = tape.input(2);
            values.targets = tape.input(3);
            values.points = tape.input(4);
            if (distributed)
                values.bin_weights = tape.input(5);

            const Graph::Traced box_gradient = present(tape, dbox, ddistribution);
            const Graph::Traced distribution_gradient =
                distributed ? present(tape, ddistribution, dbox)
                            : Graph::Traced(Graph::K_NO_VALUE);
            tape.contribute_input(0, tape.builder().free_box_loss_backward(
                                         values, box_gradient, distribution_gradient));
        }
    } // namespace Autograd
} // namespace SushiAI
