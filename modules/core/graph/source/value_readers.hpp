/**************************************************************************/
/* value_readers.hpp                                                      */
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
 * @file value_readers.hpp
 * @brief Declares ValueReaders, the nodes that read each value of a graph.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/failure/check.hpp>
#include <SushiAI/graph/ir.hpp>

namespace SushiAI
{
    namespace Graph
    {
        namespace Detail
        {
            /** @brief Lists the readers of every value, for a pass that replaces nodes. */
            class ValueReaders final
            {
                public:
                    /**
                     * @brief Collects the readers of @p graph; a persistent value is observed.
                     * @param observed The values something outside the graph reads as well.
                     * @param list The name of @p observed to its caller, for the fatal report of
                     *             a value the graph does not have.
                     */
                    ValueReaders(const Graph& graph, SushiRuntime::span<const ValueID> observed,
                                 std::string_view list)
                        : nodes_(graph.value_count()), observed_(graph.value_count(), false)
                    {
                        for (NodeID id = 0; id < static_cast<NodeID>(graph.node_count()); ++id)
                        {
                            for (const ValueID in : graph.node(id).inputs)
                                nodes_[in].push_back(id);
                        }

                        for (ValueID value = 0; value < graph.value_count(); ++value)
                            observed_[value] = is_persistent(graph.value(value).lifetime);

                        for (const ValueID value : observed)
                        {
                            SA_FATAL_IF(value >= graph.value_count(),
                                        "{} names value {}, which this graph does not have", list,
                                        value);
                            observed_[value] = true;
                        }
                    }

                    /** @brief Tells whether something outside the graph reads @p value. */
                    [[nodiscard]] bool is_observed(ValueID value) const noexcept
                    {
                        return observed_[value];
                    }

                    /** @brief Returns the nodes that read @p value, one entry a read, in order. */
                    [[nodiscard]] const std::vector<NodeID>& of(ValueID value) const noexcept
                    {
                        return nodes_[value];
                    }

                    /** @brief Returns how often @p value is read, an observed value once more. */
                    [[nodiscard]] std::size_t reads(ValueID value) const noexcept
                    {
                        return nodes_[value].size() + (observed_[value] ? 1u : 0u);
                    }

                    /** @brief Returns the one node that reads @p value, or K_NO_NODE. */
                    [[nodiscard]] NodeID sole(ValueID value) const noexcept
                    {
                        return reads(value) == 1 && !observed_[value] ? nodes_[value].front()
                                                                      : K_NO_NODE;
                    }

                private:
                    /// @brief The readers of each value.
                    std::vector<std::vector<NodeID>> nodes_;

                    /// @brief Whether something outside the graph reads each value.
                    std::vector<bool> observed_;
            };
        } // namespace Detail
    } // namespace Graph
} // namespace SushiAI
