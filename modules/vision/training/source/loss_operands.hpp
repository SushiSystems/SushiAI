/**************************************************************************/
/* loss_operands.hpp                                                      */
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
 * @file loss_operands.hpp
 * @brief Declares the check of the graph values a loss reads.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <string_view>

#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/shape/shape.hpp>

namespace SushiAI::Vision::Training::Detail
{
    /**
     * @brief Checks the values one loss reads; a value that does not fit stops the process.
     *
     * Every value of a loss has the element type of its first port. The object reads the graph
     * and is used before the loss emits its first operation.
     */
    class LossOperands final
    {
        public:
            /**
             * @brief Takes the element type every operand must have from @p port.
             * @param loss The loss in words, such as "YOLOX loss"; a message begins with it.
             * @pre @p port is a value of the graph; breaking it stops the process.
             */
            LossOperands(const Graph::Graph& graph, std::string_view loss, Graph::ValueID port);

            /**
             * @brief Returns the shape of @p id, by value: an emission can move the graph's values.
             * @pre @p id is a value of @p rank axes and at least one element.
             */
            [[nodiscard]] Shape shape_of(Graph::ValueID id, std::int32_t rank,
                                         std::string_view name) const;

            /** @brief Stops the process unless @p id has @p shape and the type of the port. */
            void require(Graph::ValueID id, const Shape& shape, std::string_view name) const;

            /** @brief Calls require() with the first three axes of @p port and @p channels. */
            void require_map(Graph::ValueID id, const Shape& port, std::int64_t channels,
                             std::string_view name) const;

        private:
            /** @brief Returns the value of @p id; stops the process when there is none. */
            [[nodiscard]] const Graph::Value& value_of(Graph::ValueID id,
                                                       std::string_view name) const;

            /// @brief Holds the graph the operands are values of.
            const Graph::Graph& graph_;

            /// @brief Holds the words a message names the loss by.
            std::string_view loss_;

            /// @brief Holds the element type of the first port.
            DType dtype_;
    };
} // namespace SushiAI::Vision::Training::Detail
