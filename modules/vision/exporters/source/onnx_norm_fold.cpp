/**************************************************************************/
/* onnx_norm_fold.cpp                                                     */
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
 * @file onnx_norm_fold.cpp
 * @brief Implements the folding of the normalisations of an ONNX graph into its convolutions.
 * @author Mustafa Garip
 * @see docs/design/MODEL_IMPORT/EXPORT.md
 */

#include "onnx_norm_fold.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/interchange/tensor_bytes.hpp>

namespace SushiAI
{
    namespace Vision::Exporters
    {
        namespace Detail
        {
            namespace
            {
                /** @brief Holds the place of the image among a BatchNormalization's operands. */
                constexpr std::size_t K_IMAGE = 0;

                /** @brief Holds the place of the factor of each channel. */
                constexpr std::size_t K_SCALE = 1;

                /** @brief Holds the place of the term added to each channel. */
                constexpr std::size_t K_SHIFT = 2;

                /** @brief Holds the place of the running mean. */
                constexpr std::size_t K_MEAN = 3;

                /** @brief Holds the place of the running variance. */
                constexpr std::size_t K_VARIANCE = 4;

                /** @brief Holds the operand count of a Conv without a bias. */
                constexpr std::size_t K_UNBIASED_OPERANDS = 2;

                /** @brief Finds the nodes and the tensors of a graph by tensor name. */
                struct GraphNames
                {
                    std::unordered_map<std::string, std::size_t> writers;      /**< Node indices. */
                    std::unordered_map<std::string, std::size_t> readers;      /**< Read counts. */
                    std::unordered_map<std::string, std::size_t> initializers; /**< Indices. */
                };

                /** @brief Returns the names of @p graph; a graph output counts as a reader. */
                GraphNames index_names(const Interchange::OnnxGraph& graph)
                {
                    GraphNames names;
                    for (std::size_t at = 0; at < graph.nodes.size(); ++at)
                    {
                        for (const std::string& name : graph.nodes[at].outputs)
                            names.writers[name] = at;
                        for (const std::string& name : graph.nodes[at].inputs)
                            ++names.readers[name];
                    }
                    for (const Interchange::OnnxValueInfo& output : graph.outputs)
                        ++names.readers[output.name];
                    for (std::size_t at = 0; at < graph.initializers.size(); ++at)
                        names.initializers[graph.initializers[at].name] = at;
                    return names;
                }

                /** @brief Returns the float32 elements of @p tensor. */
                std::vector<float> read_floats(const Interchange::OnnxTensor& tensor)
                {
                    std::vector<float> values(tensor.data.size() / sizeof(float));
                    if (!values.empty())
                        std::memcpy(values.data(), tensor.data.bytes().data(),
                                    values.size() * sizeof(float));
                    return values;
                }

                /** @brief Replaces the elements of @p tensor by @p values. */
                void write_floats(Interchange::OnnxTensor& tensor, const std::vector<float>& values)
                {
                    std::vector<std::byte> bytes(values.size() * sizeof(float));
                    if (!bytes.empty())
                        std::memcpy(bytes.data(), values.data(), bytes.size());
                    tensor.data = Interchange::TensorBytes::owning(std::move(bytes));
                }

                /** @brief Returns the node whose Conv @p norm folds into, or null. */
                Interchange::OnnxNode* find_convolution(Interchange::OnnxGraph& graph,
                                                        const GraphNames& names,
                                                        const Interchange::OnnxNode& norm)
                {
                    if (norm.op_type != "BatchNormalization")
                        return nullptr;

                    const auto writer = names.writers.find(norm.inputs[K_IMAGE]);
                    if (writer == names.writers.end()
                        || names.readers.at(norm.inputs[K_IMAGE]) != 1)
                        return nullptr;

                    Interchange::OnnxNode& node = graph.nodes[writer->second];
                    return node.op_type == "Conv" ? &node : nullptr;
                }

                /**
                 * @brief Gives the filters and the bias of @p conv the scale and shift of @p norm,
                 *        whose shift tensor becomes the bias.
                 */
                Status fold_into(Interchange::OnnxGraph& graph, const GraphNames& names,
                                 const Interchange::OnnxNode& norm, Interchange::OnnxNode& conv)
                {
                    const auto tensor = [&](const std::string& name) -> Interchange::OnnxTensor&
                    {
                        return graph.initializers[names.initializers.at(name)];
                    };
                    const std::vector<float> scale = read_floats(tensor(norm.inputs[K_SCALE]));
                    const std::vector<float> mean = read_floats(tensor(norm.inputs[K_MEAN]));
                    const std::vector<float> variance =
                        read_floats(tensor(norm.inputs[K_VARIANCE]));
                    std::vector<float> shift = read_floats(tensor(norm.inputs[K_SHIFT]));
                    std::vector<float> weight = read_floats(tensor(conv.inputs[1]));
                    const std::size_t filters = scale.size();
                    std::vector<float> bias(filters, 0.0f);
                    if (conv.inputs.size() > K_UNBIASED_OPERANDS)
                        bias = read_floats(tensor(conv.inputs[K_UNBIASED_OPERANDS]));
                    SA_FAIL_IF(filters == 0 || weight.size() % filters != 0
                                   || shift.size() != filters || mean.size() != filters
                                   || variance.size() != filters || bias.size() != filters,
                               StatusCode::InvalidDescription,
                               "'{}' normalises {} channels, and the filters of '{}' disagree",
                               norm.name, filters, conv.name);

                    const Interchange::OnnxAttribute* const stated = norm.find_attribute("epsilon");
                    const double epsilon = stated != nullptr ? stated->real : 1e-5;
                    const std::size_t taps = weight.size() / filters;
                    for (std::size_t filter = 0; filter < filters; ++filter)
                    {
                        const double factor = scale[filter] / std::sqrt(variance[filter] + epsilon);
                        for (std::size_t tap = filter * taps; tap < (filter + 1) * taps; ++tap)
                            weight[tap] = static_cast<float>(weight[tap] * factor);
                        const double centred = static_cast<double>(bias[filter]) - mean[filter];
                        shift[filter] = static_cast<float>(centred * factor + shift[filter]);
                    }
                    write_floats(tensor(conv.inputs[1]), weight);
                    write_floats(tensor(norm.inputs[K_SHIFT]), shift);
                    conv.inputs.resize(K_UNBIASED_OPERANDS);
                    conv.inputs.push_back(norm.inputs[K_SHIFT]);
                    conv.outputs = norm.outputs;
                    return Status();
                }

                /** @brief Drops the initializers no node of @p graph reads. */
                void drop_unread_initializers(Interchange::OnnxGraph& graph)
                {
                    std::unordered_set<std::string> read;
                    for (const Interchange::OnnxNode& node : graph.nodes)
                        read.insert(node.inputs.begin(), node.inputs.end());
                    graph.initializers.erase(
                        std::remove_if(graph.initializers.begin(), graph.initializers.end(),
                                       [&](const Interchange::OnnxTensor& tensor)
                                       {
                                           return read.count(tensor.name) == 0;
                                       }),
                        graph.initializers.end());
                }
            } // namespace

            Status fold_onnx_normalisations(Interchange::OnnxGraph& graph)
            {
                const GraphNames names = index_names(graph);
                std::vector<bool> folded(graph.nodes.size(), false);
                for (std::size_t at = 0; at < graph.nodes.size(); ++at)
                {
                    Interchange::OnnxNode* const conv =
                        find_convolution(graph, names, graph.nodes[at]);
                    if (conv == nullptr)
                        continue;
                    SA_TRY(fold_into(graph, names, graph.nodes[at], *conv));
                    folded[at] = true;
                }

                std::vector<Interchange::OnnxNode> kept;
                for (std::size_t at = 0; at < graph.nodes.size(); ++at)
                {
                    if (!folded[at])
                        kept.push_back(std::move(graph.nodes[at]));
                }
                graph.nodes = std::move(kept);
                drop_unread_initializers(graph);
                return Status();
            }
        } // namespace Detail
    } // namespace Vision::Exporters
} // namespace SushiAI
