/**************************************************************************/
/* onnx_op_leaky_relu.cpp                                                 */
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
 * @file onnx_op_leaky_relu.cpp
 * @brief Translates the ONNX LeakyRelu operator.
 * @author Mustafa Garip
 */

#include "onnx_operator_table.hpp"

#include <iterator>
#include <string_view>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>

namespace SushiAI
{
    namespace Vision::Importers
    {
        namespace Detail
        {
            namespace
            {
                /** @brief Lists the attributes the translation reads. */
                constexpr std::string_view K_LEAKY_RELU_ATTRIBUTES[] = {"alpha"};

                /** @brief Holds the slope of a node that states none, as ONNX gives it. */
                constexpr float K_DEFAULT_ALPHA = 0.01f;
            } // namespace

            Status translate_onnx_leaky_relu(const Interchange::OnnxNode& node,
                                             OnnxProgress& progress)
            {
                SA_TRY(check_operand_count(node, 1, 1));
                SA_TRY(check_output_count(node, 1));
                SA_TRY(reject_unknown_attributes(
                    node, SushiRuntime::span<const std::string_view>(
                              K_LEAKY_RELU_ATTRIBUTES, std::size(K_LEAKY_RELU_ATTRIBUTES))));
                SA_TRY_ASSIGN(const float slope,
                              read_real_attribute(node, "alpha", K_DEFAULT_ALPHA));
                SA_FAIL_IF(!(slope > 0.0f && slope < 1.0f), StatusCode::Unsupported,
                           "{} states alpha {}, and a leaky_relu row takes a slope between 0 "
                           "and 1",
                           describe_node(node), slope);
                SA_TRY_ASSIGN(const OnnxValue* input, find_operand_value(progress, node, 0));
                const std::int64_t row =
                    append_row(progress, "leaky_relu", {"slope"}, {Config::Value::real(slope)},
                               {input->row});
                define_value(progress, node.outputs[0], row, input->dimensions,
                             input->flattened_from);
                return Status();
            }
        } // namespace Detail
    } // namespace Vision::Importers
} // namespace SushiAI
