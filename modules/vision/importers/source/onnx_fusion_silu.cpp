/**************************************************************************/
/* onnx_fusion_silu.cpp                                                   */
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
 * @file onnx_fusion_silu.cpp
 * @brief Matches the nodes that spell a SiLU.
 * @author Mustafa Garip
 */

#include "onnx_fusion.hpp"

namespace SushiAI
{
    namespace Vision::Importers
    {
        namespace Detail
        {
            std::optional<OnnxFusion> match_onnx_silu(const OnnxNodeReader& reader,
                                                      std::size_t node)
            {
                const Interchange::OnnxNode& product = reader.node(node);
                if (product.op_type != "Mul" || product.inputs.size() != 2)
                    return std::nullopt;

                for (const std::size_t side : {std::size_t{0}, std::size_t{1}})
                {
                    const std::string& source = product.inputs[1 - side];
                    const auto gate = reader.find_writer(product.inputs[side], "Sigmoid", 1, 1);
                    if (gate.has_value() && reader.node(*gate).inputs[0] == source)
                        return OnnxFusion{"silu", source, std::nullopt, {*gate}};
                }
                return std::nullopt;
            }
        } // namespace Detail
    } // namespace Vision::Importers
} // namespace SushiAI
