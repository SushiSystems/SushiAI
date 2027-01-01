/**************************************************************************/
/* onnx_node_reader.hpp                                                   */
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
 * @file onnx_node_reader.hpp
 * @brief Declares OnnxNodeReader, which finds the writer and the readers of a tensor by name.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>
#include <SushiAI/interchange/onnx_graph.hpp>

namespace SushiAI
{
    namespace Vision::Importers
    {
        namespace Detail
        {
            /** @brief Reads the nodes of a graph backwards, from a tensor to what writes it. */
            class OnnxNodeReader final
            {
                public:
                    /** @brief Indexes @p nodes of @p graph; both must outlive the reader. */
                    OnnxNodeReader(const std::vector<Interchange::OnnxNode>& nodes,
                                   const Interchange::OnnxGraph& graph);

                    /** @brief Returns node @p index. */
                    [[nodiscard]] const Interchange::OnnxNode& node(std::size_t index) const;

                    /**
                     * @brief Returns the node of @p op_type, @p operands inputs and one output
                     *        that writes @p tensor and whose value @p readers operands read.
                     */
                    [[nodiscard]] std::optional<std::size_t> find_writer(
                        const std::string& tensor, std::string_view op_type,
                        std::size_t operands, std::size_t readers) const;

                    /** @brief Returns the float32 initializer @p tensor of one element. */
                    [[nodiscard]] std::optional<float> find_scalar(const std::string& tensor) const;

                private:
                    /// @brief The nodes in file order.
                    const std::vector<Interchange::OnnxNode>* nodes_;

                    /// @brief The index of the node that writes each tensor.
                    std::unordered_map<std::string, std::size_t> writers_;

                    /// @brief How many operands and graph outputs read each tensor.
                    std::unordered_map<std::string, std::size_t> readers_;

                    /// @brief The float32 initializers of one element.
                    std::unordered_map<std::string, float> scalars_;
            };
        } // namespace Detail
    } // namespace Vision::Importers
} // namespace SushiAI
