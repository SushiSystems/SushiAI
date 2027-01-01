/**************************************************************************/
/* onnx_row_leaky_relu.cpp                                                */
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
 * @file onnx_row_leaky_relu.cpp
 * @brief Defines the two writers of the "leaky_relu" row, as LeakyRelu and over Relu.
 * @author Mustafa Garip
 * @see docs/design/MODEL_IMPORT/EXPORT.md
 */

#include <iterator>
#include <string>
#include <string_view>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include "onnx_export_progress.hpp"
#include "onnx_row_table.hpp"

namespace SushiAI
{
    namespace Vision::Exporters
    {
        namespace Detail
        {
            namespace
            {
                /** @brief Lists every key of the row the writers read. */
                constexpr std::string_view K_LEAKY_RELU_KEYS[] = {"slope"};

                /** @brief Holds the slope of a row that states none. */
                constexpr double K_DEFAULT_SLOPE = 0.01;

                /** @brief Returns the slope of a row that reads one value. */
                Result<float> read_slope(const OnnxRowCall& call)
                {
                    const RowKeys keys = row_keys(call);
                    SA_TRY(reject_unknown_keys(
                        keys, SushiRuntime::span<const std::string_view>(
                                  K_LEAKY_RELU_KEYS, std::size(K_LEAKY_RELU_KEYS))));
                    SA_TRY(check_source_count(call, 1));
                    SA_TRY_ASSIGN(const double slope,
                                  read_real_key(keys, "slope", K_DEFAULT_SLOPE));
                    return static_cast<float>(slope);
                }
            } // namespace

            Status write_onnx_leaky_relu(const OnnxRowCall& call, OnnxExportProgress& progress)
            {
                SA_TRY_ASSIGN(const float slope, read_slope(call));
                const OnnxRowValue& input = *call.sources[0];
                add_node(progress, call, "LeakyRelu", "node", {input.name},
                         {row_output(progress, call)}, {make_real_attribute("alpha", slope)});
                define_row_value(progress, call, input.shape);
                return Status();
            }

            Status write_onnx_primitive_leaky_relu(const OnnxRowCall& call,
                                                   OnnxExportProgress& progress)
            {
                SA_TRY_ASSIGN(const float slope, read_slope(call));
                const OnnxRowValue& input = *call.sources[0];
                const std::string factor = row_tensor_name(call.index, "factor");
                const std::string above = row_tensor_name(call.index, "above");
                const std::string scaled = row_tensor_name(call.index, "scaled");
                const std::string below = row_tensor_name(call.index, "below");
                add_float_initializer(progress, factor, {1}, {-slope});

                // One of relu(x) and relu(-slope * x) is zero, so their difference is exact.
                add_node(progress, call, "Relu", "above", {input.name}, {above});
                add_node(progress, call, "Mul", "scaled", {input.name, factor}, {scaled});
                add_node(progress, call, "Relu", "below", {scaled}, {below});
                add_node(progress, call, "Sub", "node", {above, below},
                         {row_output(progress, call)});
                define_row_value(progress, call, input.shape);
                return Status();
            }
        } // namespace Detail
    } // namespace Vision::Exporters
} // namespace SushiAI
