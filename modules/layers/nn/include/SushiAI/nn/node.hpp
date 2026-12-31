/**************************************************************************/
/* node.hpp                                                               */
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
 * @file node.hpp
 * @brief Declares Node, the seam every node of a model graph is traced and walked through.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <string_view>
#include <vector>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/graph/ir.hpp>

namespace SushiAI
{
    namespace Config
    {
        class Value;
    } // namespace Config

    namespace NN
    {
        class BuiltRows;
        class StateVisitor;
        class Trace;

        /** @brief Views the values a node reads, in the order its sources were named. */
        using ValueSpan = SushiRuntime::span<const Graph::ValueID>;

        /** @brief Views the per-sample shapes a node is built over, one per input. */
        using ShapeSpan = SushiRuntime::span<const Shape>;

        /** @brief Names the port of a node that has one result. */
        inline constexpr std::string_view K_SINGLE_PORT_NAME = "output";

        /** @brief Describes one result of a node. */
        struct Port
        {
            /** @brief Holds K_SINGLE_PORT_NAME for a single result, else the role name. */
            std::string name;

            /** @brief Holds the per-sample shape, batch axis excluded. */
            Shape shape;
        };

        /** @brief Defines one node of a model graph: several values in, several values out. */
        class Node
        {
            public:
                /** @brief Releases the node through its base. */
                virtual ~Node() = default;

                /**
                 * @brief Traces the node and appends one id per entry of ports(), in order;
                 *        Graph::K_NO_VALUE stands for a result the trace omits.
                 * @param inputs The values read; input_count() of them.
                 * @param outputs Grows by ports().size() on success and stays as it was on
                 *                a failure this node reports.
                 * @return InvalidDescription when @p inputs does not fit the node.
                 */
                [[nodiscard]] virtual Status forward(const Trace& trace, ValueSpan inputs,
                                                     std::vector<Graph::ValueID>& outputs) = 0;

                /**
                 * @brief Traces the node's incremental form: the newest slice of each input,
                 *        with what the node carried from the runs before.
                 * @param trace A carrying trace.
                 * @param outputs Grows by ports().size() on success and stays as it was on a
                 *                failure this node reports.
                 * @return Unsupported unless the node overrides this entry.
                 */
                [[nodiscard]] virtual Status forward_incremental(
                    const Trace& trace, ValueSpan inputs, std::vector<Graph::ValueID>& outputs)
                {
                    static_cast<void>(trace);
                    static_cast<void>(outputs);
                    SA_FAIL_IF(true, StatusCode::Unsupported,
                               "the node has no incremental form, so it cannot be traced one "
                               "slice at a time; it was given {} inputs",
                               inputs.size());

                    return Status();
                }

                /**
                 * @brief Hands every declared parameter and defined buffer to @p visitor.
                 * @param prefix Dotted prefix the names of this node's state hang under.
                 */
                virtual void walk_state(std::string_view prefix, const StateVisitor& visitor) = 0;

                /**
                 * @brief Returns how many values forward() reads; at least one.
                 * @return A count fixed when the node was built, so ModelGraph::add() checks it.
                 */
                [[nodiscard]] virtual std::size_t input_count() const noexcept = 0;

                /**
                 * @brief Lists what forward() appends.
                 * @return A view that lives as long as the node.
                 */
                [[nodiscard]] virtual SushiRuntime::span<const Port> ports() const noexcept = 0;
        };

        /**
         * @brief Builds one node from a row of a model file.
         * @param inputs The per-sample shapes of the row's sources, batch axis excluded.
         * @param attributes The row's own keys; the factory refuses any it does not know.
         * @param context What to call the row in a diagnostic, e.g. "layer 3 'concat'".
         */
        using NodeFactory = Result<std::unique_ptr<Node>> (*)(ShapeSpan inputs,
                                                              const Config::Value& attributes,
                                                              std::string_view context);

        /** @brief Holds one row of the node registry. */
        struct NodeEntry
        {
            /** @brief Holds the "type" a model file spells. */
            std::string_view type;

            /** @brief Points at the factory that builds the type. */
            NodeFactory make;
        };

        /**
         * @brief Builds one node from a row that names a row above it.
         * @param above The nodes of the rows above; a node of it outlives the one built.
         *
         * The other parameters are those of NodeFactory.
         */
        using LinkedNodeFactory = Result<std::unique_ptr<Node>> (*)(
            ShapeSpan inputs, const Config::Value& attributes, std::string_view context,
            const BuiltRows& above);

        /** @brief Holds one row of the node registry whose factory reads the rows above. */
        struct LinkedNodeEntry
        {
            /** @brief Holds the "type" a model file spells. */
            std::string_view type;

            /** @brief Points at the factory that builds the type. */
            LinkedNodeFactory make;
        };

        namespace Detail
        {
            /** @brief Returns InvalidDescription unless @p inputs holds @p expected values. */
            [[nodiscard]] inline Status require_input_count(ValueSpan inputs, std::size_t expected)
            {
                SA_FAIL_IF(inputs.size() != expected, StatusCode::InvalidDescription,
                           "the node's input count is {}; the count it was given is {}",
                           expected, inputs.size());

                return Status();
            }

        } // namespace Detail
    } // namespace NN
} // namespace SushiAI
