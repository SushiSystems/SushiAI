/**************************************************************************/
/* drop_path.hpp                                                          */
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
 * @file drop_path.hpp
 * @brief Declares DropPath, which drops whole samples of a residual branch during training.
 * @author Mustafa Garip
 */

#pragma once

#include <memory>
#include <string_view>
#include <tuple>
#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/nn/node.hpp>
#include <SushiAI/nn/trace.hpp>

namespace SushiAI
{
    namespace NN
    {
        /**
         * @brief Zeroes each whole sample of its input with probability rate during training and
         *        scales the survivors by 1 / (1 - rate); evaluation passes it through.
         */
        struct DropPath
        {
            double rate = 0.0; /**< Probability of dropping a sample, in [0, 1). */

            /** @brief Lists no state: the layer has no parameter and no buffer. */
            static constexpr auto fields() noexcept
            {
                return std::tuple<>{};
            }

            /**
             * @brief Emits one keep-or-drop draw per sample and multiplies @p x by it; a rate
             *        of 0 emits no node.
             * @return The value, or @p x at a rate of 0 and after trace.fail().
             */
            Graph::ValueID trace_training(const Trace& trace, Graph::ValueID x) noexcept;

            /** @brief Returns @p x, after trace.fail() when rate is outside [0, 1). */
            Graph::ValueID trace_evaluation(const Trace& trace, Graph::ValueID x) noexcept;

            /** @brief Returns @p input, the shape the layer keeps. */
            Result<Shape> output_shape(const Shape& input) const noexcept;
        };

        static_assert(ModalModule<DropPath>, "DropPath must satisfy the ModalModule contract");

        /**
         * @brief Builds a DropPath node from the required key "rate", a number in [0, 1).
         * @return The node, or InvalidDescription when @p inputs or the key does not fit.
         */
        [[nodiscard]] Result<std::unique_ptr<Node>> make_drop_path_node(
            ShapeSpan inputs, const Config::Value& attributes, std::string_view context) noexcept;

    } // namespace NN
} // namespace SushiAI
