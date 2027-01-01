/**************************************************************************/
/* onnx_node_reader.cpp                                                   */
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
 * @file onnx_node_reader.cpp
 * @brief Implements OnnxNodeReader.
 * @author Mustafa Garip
 */

#include "onnx_node_reader.hpp"

#include <cstring>

namespace SushiAI
{
    namespace Vision::Importers
    {
        namespace Detail
        {
            OnnxNodeReader::OnnxNodeReader(const std::vector<Interchange::OnnxNode>& nodes,
                                           const Interchange::OnnxGraph& graph)
                : nodes_(&nodes)
            {
                for (std::size_t at = 0; at < nodes.size(); ++at)
                {
                    for (const std::string& name : nodes[at].outputs)
                        writers_[name] = at;
                    for (const std::string& name : nodes[at].inputs)
                        ++readers_[name];
                }
                for (const Interchange::OnnxValueInfo& output : graph.outputs)
                    ++readers_[output.name];
                for (const Interchange::OnnxTensor& tensor : graph.initializers)
                {
                    if (tensor.data_type != Interchange::OnnxDataType::Float
                        || tensor.element_count() != 1 || tensor.data.size() != sizeof(float))
                        continue;
                    float value = 0.0f;
                    std::memcpy(&value, tensor.data.bytes().data(), sizeof(float));
                    scalars_[tensor.name] = value;
                }
            }

            const Interchange::OnnxNode& OnnxNodeReader::node(std::size_t index) const
            {
                return (*nodes_)[index];
            }

            std::optional<std::size_t> OnnxNodeReader::find_writer(const std::string& tensor,
                                                                   std::string_view op_type,
                                                                   std::size_t operands,
                                                                   std::size_t readers) const
            {
                const auto writer = writers_.find(tensor);
                const auto read = readers_.find(tensor);
                if (writer == writers_.end() || read == readers_.end() || read->second != readers)
                    return std::nullopt;

                const Interchange::OnnxNode& found = node(writer->second);
                if (found.op_type != op_type || found.inputs.size() != operands
                    || found.outputs.size() != 1)
                    return std::nullopt;
                return writer->second;
            }

            std::optional<float> OnnxNodeReader::find_scalar(const std::string& tensor) const
            {
                const auto found = scalars_.find(tensor);
                return found == scalars_.end() ? std::nullopt : std::optional<float>(found->second);
            }
        } // namespace Detail
    } // namespace Vision::Importers
} // namespace SushiAI
