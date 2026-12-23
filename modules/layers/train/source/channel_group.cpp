/**************************************************************************/
/* channel_group.cpp                                                      */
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
 * @file channel_group.cpp
 * @brief Finds the chains along which channels can be dropped.
 * @author Mustafa Garip
 */

#include <SushiAI/train/channel_group.hpp>

#include <algorithm>
#include <string>
#include <string_view>

#include <SushiAI/seam/seam.hpp>
#include <SushiAI/shape/shape.hpp>

namespace SushiAI
{
    namespace Train
    {
        namespace
        {
            /** @brief Lists the rows that pass each channel through unchanged. */
            constexpr std::string_view K_CHANNEL_KEEPING[] = {
                "relu", "gelu", "silu", "mish", "tanh", "sigmoid", "leaky_relu", "maxpool2d",
                "avgpool2d", "global_avgpool", "flatten", "dropout", "batchnorm2d"};

            /** @brief Returns whether @p layer is a row whose width a pruning sets. */
            [[nodiscard]] bool is_prunable(const Config::LayerSpec& layer) noexcept
            {
                if (layer.type == "linear")
                    return true;
                if (layer.type != "conv2d")
                    return false;

                const Config::Value one = Config::Value::integer(1);
                const Result<std::int64_t> groups =
                    layer.attributes.at_or("groups", one).as_int("groups");
                return groups.has_value() && groups.value() == 1;
            }

            /** @brief Returns the rows that read row @p index. */
            [[nodiscard]] std::vector<std::size_t> readers_of(const Config::ModelSpec& spec,
                                                              std::size_t index)
            {
                std::vector<std::size_t> readers;
                for (std::size_t row = 0; row < spec.layers.size(); ++row)
                {
                    for (const Config::SourceSpec& source : spec.layers[row].from)
                    {
                        if (source.node == static_cast<std::int64_t>(index))
                            readers.push_back(row);
                    }
                }

                return readers;
            }

            /** @brief Returns whether the model publishes a value of row @p index. */
            [[nodiscard]] bool is_published(const Config::ModelSpec& spec,
                                            std::size_t index) noexcept
            {
                if (spec.outputs.empty())
                    return index + 1 == spec.layers.size();

                return std::any_of(spec.outputs.begin(), spec.outputs.end(),
                                   [index](const Config::OutputSpec& output)
                {
                    return output.node == static_cast<std::int64_t>(index);
                });
            }

            /** @brief Returns the shape of the "weight" of row @p index. */
            [[nodiscard]] Result<Shape> weight_shape(const NN::ModelState& state,
                                                     std::size_t index)
            {
                const std::string name = std::to_string(index) + ".weight";
                for (const NN::StateEntry& entry : state.entries())
                {
                    if (entry.name == name)
                        return Result<Shape>(entry.shape);
                }

                SA_FAIL_IF(true, StatusCode::InvalidDescription,
                           "the state holds no '{}'; pass the weights of this model", name);
                return Result<Shape>(Shape{});
            }
        } // namespace

        Result<std::vector<ChannelGroup>> find_channel_groups(
            const Config::ModelSpec& spec, const NN::ModelState& state) noexcept
        {
            return SushiAI::Detail::guard_value(
                SushiAI::Detail::SeamPhase::Allocate,
                [&]() -> Result<std::vector<ChannelGroup>>
            {
                std::vector<ChannelGroup> groups;
                for (std::size_t producer = 0; producer < spec.layers.size(); ++producer)
                {
                    if (!is_prunable(spec.layers[producer]))
                        continue;

                    ChannelGroup group;
                    group.producer = producer;
                    std::size_t current = producer;
                    bool found = false;
                    while (!found && !is_published(spec, current))
                    {
                        const std::vector<std::size_t> readers = readers_of(spec, current);
                        if (readers.size() != 1 || spec.layers[readers[0]].from.size() != 1)
                            break;

                        current = readers[0];
                        const Config::LayerSpec& layer = spec.layers[current];
                        if (is_prunable(layer))
                        {
                            found = true;
                            group.consumer = current;
                        }
                        else if (std::find(std::begin(K_CHANNEL_KEEPING),
                                           std::end(K_CHANNEL_KEEPING),
                                           layer.type) == std::end(K_CHANNEL_KEEPING))
                            break;
                        else if (layer.type == "batchnorm2d")
                            group.norms.push_back(current);
                    }
                    if (!found)
                        continue;

                    SA_TRY_ASSIGN(const Shape made, weight_shape(state, producer));
                    SA_TRY_ASSIGN(const Shape read, weight_shape(state, group.consumer));
                    group.channels = made[0];
                    const bool convolution = spec.layers[group.consumer].type == "conv2d";
                    const std::int64_t inputs = read[convolution ? 3 : 1];
                    if (inputs % group.channels != 0 || (convolution && inputs != group.channels))
                        continue;

                    group.positions = inputs / group.channels;
                    groups.push_back(std::move(group));
                }

                return groups;
            });
        }

    } // namespace Train
} // namespace SushiAI
