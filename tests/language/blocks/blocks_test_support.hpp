/**************************************************************************/
/* blocks_test_support.hpp                                                */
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
 * @file blocks_test_support.hpp
 * @brief Declares the values and the state writes the blocks tests share for host evaluation.
 * @author Mustafa Garip
 */

#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/graph/host_evaluator.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/nn/buffer.hpp>
#include <SushiAI/nn/module.hpp>

namespace SushiAI
{
    namespace Test
    {
        /**
         * @brief Returns @p count eighths that cycle through -5/8 to 5/8, starting at @p offset.
         * @return Small dyadic values, so a sum or a product of a few of them is exact.
         */
        inline std::vector<double> eighths(int64_t count, int64_t offset)
        {
            std::vector<double> values;
            values.reserve(static_cast<std::size_t>(count));
            for (int64_t i = 0; i < count; ++i)
                values.push_back(static_cast<double>((i * 7 + offset) % 11 - 5) / 8.0);

            return values;
        }

        /**
         * @brief Writes eighths() into every parameter and buffer of @p module, in walk order,
         *        each from an offset one above the last.
         * @return A success, or the first failure HostEvaluator::write() returns.
         * @pre @p module was traced into @p graph.
         */
        template<typename Module>
        Status write_state(Graph::HostEvaluator& evaluator, const Graph::Graph& graph,
                           Module& module)
        {
            Status outcome;
            int64_t offset = 0;
            const auto write = [&](Graph::ValueID id, const Shape& shape)
            {
                const Status written =
                    evaluator.write(id, eighths(shape.num_elements(), offset++));
                if (outcome.is_ok())
                    outcome = written;
            };
            const auto on_parameter = [&](const std::string&, NN::Parameter& parameter)
            {
                write(parameter.id_in(graph), parameter.shape());
            };
            const auto on_buffer = [&](const std::string&, NN::Buffer& buffer)
            {
                write(buffer.id_in(graph), buffer.shape());
            };
            const NN::StateVisitor visitor(on_parameter, on_buffer);
            NN::walk_state(module, "", visitor);
            return outcome;
        }

        /** @brief Returns @p count rows of @p rows mapped through the linear weight and bias. */
        inline std::vector<double> linear_on_host(const std::vector<double>& rows,
                                                  std::size_t count,
                                                  const std::vector<double>& weight,
                                                  const std::vector<double>& bias)
        {
            const std::size_t out = bias.size();
            const std::size_t in = weight.size() / out;
            std::vector<double> result(count * out);
            for (std::size_t row = 0; row < count; ++row)
            {
                for (std::size_t column = 0; column < out; ++column)
                {
                    double sum = bias[column];
                    for (std::size_t i = 0; i < in; ++i)
                        sum += rows[row * in + i] * weight[column * in + i];

                    result[row * out + column] = sum;
                }
            }

            return result;
        }

        /** @brief Holds the state of one attention, as its two linear layers name it. */
        struct AttentionState
        {
            std::vector<double> qkv_weight;  /**< [3 D, D]. */
            std::vector<double> qkv_bias;    /**< [3 D]. */
            std::vector<double> proj_weight; /**< [D, D]. */
            std::vector<double> proj_bias;   /**< [D]. */
        };

        /**
         * @brief Returns the output of an unmasked attention of @p heads heads over the rows of
         *        @p x: scores scaled by one over the square root of the head width, softmax over
         *        the positions, the values mixed, then proj.
         */
        inline std::vector<double> attention_on_host(const std::vector<double>& x,
                                                     std::size_t heads,
                                                     const AttentionState& state)
        {
            const std::size_t dim = state.proj_bias.size();
            const std::size_t length = x.size() / dim;
            const std::size_t head_dim = dim / heads;
            const double scale = 1.0 / std::sqrt(static_cast<double>(head_dim));
            const std::vector<double> mixed =
                linear_on_host(x, length, state.qkv_weight, state.qkv_bias);

            std::vector<double> joined(length * dim);
            for (std::size_t head = 0; head < heads; ++head)
            {
                const std::size_t offset = head * head_dim;
                for (std::size_t row = 0; row < length; ++row)
                {
                    std::vector<double> weights(length);
                    double total = 0.0;
                    for (std::size_t other = 0; other < length; ++other)
                    {
                        double score = 0.0;
                        for (std::size_t i = 0; i < head_dim; ++i)
                            score += mixed[row * 3 * dim + offset + i]
                                   * mixed[other * 3 * dim + dim + offset + i];

                        weights[other] = std::exp(score * scale);
                        total += weights[other];
                    }

                    for (std::size_t i = 0; i < head_dim; ++i)
                    {
                        double sum = 0.0;
                        for (std::size_t other = 0; other < length; ++other)
                            sum += weights[other] / total
                                 * mixed[other * 3 * dim + 2 * dim + offset + i];

                        joined[row * dim + offset + i] = sum;
                    }
                }
            }

            return linear_on_host(joined, length, state.proj_weight, state.proj_bias);
        }

        /** @brief Returns row @p row of @p width elements of the row-major @p values. */
        inline std::vector<double> row_of(const std::vector<double>& values, std::size_t row,
                                          std::size_t width)
        {
            return std::vector<double>(values.begin() + static_cast<std::ptrdiff_t>(row * width),
                                       values.begin()
                                           + static_cast<std::ptrdiff_t>((row + 1) * width));
        }
    } // namespace Test
} // namespace SushiAI
