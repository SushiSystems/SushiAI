/**************************************************************************/
/* loss_operands.cpp                                                      */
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
 * @file loss_operands.cpp
 * @brief Implements the check of the graph values a loss reads.
 * @author Mustafa Garip
 */

#include "loss_operands.hpp"

#include <SushiAI/failure/check.hpp>

namespace SushiAI::Vision::Training::Detail
{
    LossOperands::LossOperands(const Graph::Graph& graph, std::string_view loss,
                               Graph::ValueID port)
        : graph_(graph), loss_(loss), dtype_(value_of(port, "first port").dtype)
    {

    }

    Shape LossOperands::shape_of(Graph::ValueID id, std::int32_t rank,
                                 std::string_view name) const
    {
        const Shape shape = value_of(id, name).shape;
        SA_FATAL_IF(shape.rank() != rank || shape.num_elements() < 1,
                    "The {} reads the {} with {} axes and at least one element; got {}", loss_,
                    name, rank, shape.to_string());

        return shape;
    }

    void LossOperands::require(Graph::ValueID id, const Shape& shape, std::string_view name) const
    {
        const Graph::Value& held = value_of(id, name);
        SA_FATAL_IF(held.shape != shape || held.dtype != dtype_,
                    "The {} reads the {} as {} {}; got {} {}", loss_, name, dtype_name(dtype_),
                    shape.to_string(), dtype_name(held.dtype), held.shape.to_string());
    }

    void LossOperands::require_map(Graph::ValueID id, const Shape& port, std::int64_t channels,
                                   std::string_view name) const
    {
        require(id, Shape{port[0], port[1], port[2], channels}, name);
    }

    const Graph::Value& LossOperands::value_of(Graph::ValueID id, std::string_view name) const
    {
        SA_FATAL_IF(id == Graph::K_NO_VALUE, "The {} is missing the {}", loss_, name);
        return graph_.value(id);
    }
} // namespace SushiAI::Vision::Training::Detail
