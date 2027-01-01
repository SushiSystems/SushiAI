/**************************************************************************/
/* onnx_fusion_mish.cpp                                                   */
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
 * @file onnx_fusion_mish.cpp
 * @brief Matches the two sets of nodes that spell a Mish.
 * @author Mustafa Garip
 * @see docs/design/MODEL_IMPORT/EXPORT.md
 */

#include "onnx_fusion.hpp"

namespace SushiAI
{
    namespace Vision::Importers
    {
        namespace Detail
        {
            namespace
            {
                /** @brief Holds the nodes of a gate, tanh(softplus(x)), by index. */
                using GateNodes = std::optional<std::vector<std::size_t>>;

                /** @brief Returns the Sub that writes @p difference as 2 - @p tensor. */
                std::optional<std::size_t> find_two_minus(const OnnxNodeReader& reader,
                                                          const std::string& difference,
                                                          const std::string& tensor)
                {
                    const auto found = reader.find_writer(difference, "Sub", 2, 1);
                    if (!found.has_value() || reader.node(*found).inputs[1] != tensor
                        || reader.find_scalar(reader.node(*found).inputs[0]) != 2.0f)
                        return std::nullopt;
                    return found;
                }

                /** @brief Returns the nodes of Tanh(Softplus(@p source)). */
                GateNodes match_named_gate(const OnnxNodeReader& reader, const std::string& tensor,
                                           const std::string& source)
                {
                    const auto gate = reader.find_writer(tensor, "Tanh", 1, 1);
                    if (!gate.has_value())
                        return std::nullopt;
                    const auto softplus =
                        reader.find_writer(reader.node(*gate).inputs[0], "Softplus", 1, 1);
                    if (!softplus.has_value() || reader.node(*softplus).inputs[0] != source)
                        return std::nullopt;
                    return std::vector<std::size_t>{*softplus, *gate};
                }

                /** @brief Returns the nodes of p / (2 - p), p = s (2 - s), s = Sigmoid(x). */
                GateNodes match_primitive_gate(const OnnxNodeReader& reader,
                                               const std::string& tensor,
                                               const std::string& source)
                {
                    const auto gate = reader.find_writer(tensor, "Div", 2, 1);
                    if (!gate.has_value())
                        return std::nullopt;
                    const std::string& above = reader.node(*gate).inputs[0];
                    const auto below = find_two_minus(reader, reader.node(*gate).inputs[1], above);
                    const auto product = reader.find_writer(above, "Mul", 2, 2);
                    if (!below.has_value() || !product.has_value())
                        return std::nullopt;
                    const std::string& share = reader.node(*product).inputs[0];
                    const auto rest =
                        find_two_minus(reader, reader.node(*product).inputs[1], share);
                    const auto sigmoid = reader.find_writer(share, "Sigmoid", 1, 2);
                    if (!rest.has_value() || !sigmoid.has_value()
                        || reader.node(*sigmoid).inputs[0] != source)
                        return std::nullopt;
                    return std::vector<std::size_t>{*sigmoid, *rest, *product, *below, *gate};
                }
            } // namespace

            std::optional<OnnxFusion> match_onnx_mish(const OnnxNodeReader& reader,
                                                      std::size_t node)
            {
                const Interchange::OnnxNode& product = reader.node(node);
                if (product.op_type != "Mul" || product.inputs.size() != 2)
                    return std::nullopt;

                for (const std::size_t side : {std::size_t{0}, std::size_t{1}})
                {
                    const std::string& source = product.inputs[1 - side];
                    GateNodes gate = match_named_gate(reader, product.inputs[side], source);
                    if (!gate.has_value())
                        gate = match_primitive_gate(reader, product.inputs[side], source);
                    if (gate.has_value())
                        return OnnxFusion{"mish", source, std::nullopt, *gate};
                }
                return std::nullopt;
            }
        } // namespace Detail
    } // namespace Vision::Importers
} // namespace SushiAI
