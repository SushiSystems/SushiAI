/**************************************************************************/
/* onnx_row_mish.cpp                                                      */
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
 * @file onnx_row_mish.cpp
 * @brief Defines the two writers of the "mish" row, over named operators and over arithmetic.
 * @author Mustafa Garip
 * @see docs/design/MODEL_IMPORT/EXPORT.md
 */

#include <string>
#include <string_view>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/failure/status.hpp>
#include "onnx_export_progress.hpp"
#include "onnx_row_table.hpp"

namespace SushiAI
{
    namespace Vision::Exporters
    {
        namespace Detail
        {
            Status write_onnx_mish(const OnnxRowCall& call, OnnxExportProgress& progress)
            {
                SA_TRY(reject_unknown_keys(row_keys(call),
                                           SushiRuntime::span<const std::string_view>()));
                SA_TRY(check_source_count(call, 1));
                const OnnxRowValue& input = *call.sources[0];
                const std::string softplus = row_tensor_name(call.index, "softplus");
                const std::string gate = row_tensor_name(call.index, "gate");
                add_node(progress, call, "Softplus", "softplus", {input.name}, {softplus});
                add_node(progress, call, "Tanh", "gate", {softplus}, {gate});
                add_node(progress, call, "Mul", "node", {input.name, gate},
                         {row_output(progress, call)});
                define_row_value(progress, call, input.shape);
                return Status();
            }

            Status write_onnx_primitive_mish(const OnnxRowCall& call,
                                             OnnxExportProgress& progress)
            {
                SA_TRY(reject_unknown_keys(row_keys(call),
                                           SushiRuntime::span<const std::string_view>()));
                SA_TRY(check_source_count(call, 1));
                const OnnxRowValue& input = *call.sources[0];
                const std::string two = row_tensor_name(call.index, "two");
                const std::string share = row_tensor_name(call.index, "share");
                const std::string rest = row_tensor_name(call.index, "rest");
                const std::string above = row_tensor_name(call.index, "above");
                const std::string below = row_tensor_name(call.index, "below");
                const std::string gate = row_tensor_name(call.index, "gate");
                add_float_initializer(progress, two, {1}, {2.0f});

                // With s = sigmoid(x) and p = s (2 - s), tanh(softplus(x)) is p / (2 - p).
                add_node(progress, call, "Sigmoid", "share", {input.name}, {share});
                add_node(progress, call, "Sub", "rest", {two, share}, {rest});
                add_node(progress, call, "Mul", "above", {share, rest}, {above});
                add_node(progress, call, "Sub", "below", {two, above}, {below});
                add_node(progress, call, "Div", "gate", {above, below}, {gate});
                add_node(progress, call, "Mul", "node", {input.name, gate},
                         {row_output(progress, call)});
                define_row_value(progress, call, input.shape);
                return Status();
            }
        } // namespace Detail
    } // namespace Vision::Exporters
} // namespace SushiAI
