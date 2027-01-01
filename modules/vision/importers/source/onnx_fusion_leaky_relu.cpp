/**************************************************************************/
/* onnx_fusion_leaky_relu.cpp                                             */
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
 * @file onnx_fusion_leaky_relu.cpp
 * @brief Matches the nodes an export writes for a leaky ReLU.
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
            std::optional<OnnxFusion> match_onnx_leaky_relu(const OnnxNodeReader& reader,
                                                            std::size_t node)
            {
                const Interchange::OnnxNode& difference = reader.node(node);
                if (difference.op_type != "Sub" || difference.inputs.size() != 2)
                    return std::nullopt;

                const auto above = reader.find_writer(difference.inputs[0], "Relu", 1, 1);
                const auto below = reader.find_writer(difference.inputs[1], "Relu", 1, 1);
                if (!above.has_value() || !below.has_value())
                    return std::nullopt;
                const std::string& source = reader.node(*above).inputs[0];
                const auto scaled = reader.find_writer(reader.node(*below).inputs[0], "Mul", 2, 1);
                if (!scaled.has_value() || reader.node(*scaled).inputs[0] != source)
                    return std::nullopt;
                const std::optional<float> factor =
                    reader.find_scalar(reader.node(*scaled).inputs[1]);
                if (!factor.has_value() || !(*factor < 0.0f && *factor > -1.0f))
                    return std::nullopt;
                return OnnxFusion{"leaky_relu", source, -static_cast<double>(*factor),
                                  {*above, *scaled, *below}};
            }
        } // namespace Detail
    } // namespace Vision::Importers
} // namespace SushiAI
