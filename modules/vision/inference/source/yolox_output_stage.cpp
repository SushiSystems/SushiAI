/**************************************************************************/
/* yolox_output_stage.cpp                                                 */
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
 * @file yolox_output_stage.cpp
 * @brief Implements YoloxOutputStage.
 * @author Mustafa Garip
 * @see modules/vision/inference/README.md
 */

#include "yolox_output_stage.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/vision/detect/yolox/yolox_head_contract.hpp>
#include <SushiAI/vision/detect/yolox/yolox_layout.hpp>

#include "labelled_levels.hpp"

namespace SushiAI::Vision::Inference::Detail
{
    namespace
    {
        using Graph::ValueID;

        /** @brief Counts the ports of one level: boxes, objectness, classes. */
        constexpr std::size_t K_PORTS = 3;

        /** @brief Holds the ports of a level in the order an anchor slot holds its entries. */
        using LevelPorts = std::array<ValueID, K_PORTS>;

        /** @brief Returns the ports of level @p level, each of rank 4. */
        [[nodiscard]] Result<LevelPorts> ports_of(const Graph::Graph& graph,
                                                  const NN::ModelOutputs& published,
                                                  std::size_t level)
        {
            constexpr std::array<std::string_view, K_PORTS> K_ROLES = {
                Detect::Yolox::K_YOLOX_BOXES, Detect::Yolox::K_YOLOX_OBJECTNESS,
                Detect::Yolox::K_YOLOX_CLASSES};
            LevelPorts ports{};
            for (std::size_t port = 0; port < K_PORTS; ++port)
            {
                const std::string name = Detect::Yolox::yolox_port_name(level, K_ROLES[port]);
                SA_TRY_ASSIGN(ports[port], published.at(name));
                const Shape& shape = graph.value(ports[port]).shape;
                SA_FAIL_IF(shape.rank() != 4, StatusCode::InvalidDescription,
                           "YOLOX port '{}' is {}; expected [B, H, W, C]", name,
                           shape.to_string());
            }
            return ports;
        }

        /** @brief Returns the extents of the rank-4 value @p id. */
        [[nodiscard]] std::array<std::int64_t, 4> extents_of(const Graph::Graph& graph, ValueID id)
        {
            const Shape& shape = graph.value(id).shape;
            return {shape[0], shape[1], shape[2], shape[3]};
        }
    } // namespace

    YoloxOutputStage::YoloxOutputStage(const Shape& input) noexcept : input_(input)
    {

    }

    Result<NN::ModelOutputs> YoloxOutputStage::trace(
        const Graph::GraphBuilder& builder, const NN::ModelOutputs& published) const noexcept
    {
        const std::size_t count = published.all().size() / K_PORTS;
        SA_FAIL_IF(count == 0 || published.all().size() % K_PORTS != 0,
                   StatusCode::InvalidDescription,
                   "YOLOX model publishes {} outputs; expected 3 ports per level",
                   published.all().size());

        std::vector<LevelPorts> ports;
        std::vector<Detect::Yolox::YoloxPortExtents> extents;
        for (std::size_t k = 0; k < count; ++k)
        {
            SA_TRY_ASSIGN(const LevelPorts level, ports_of(builder.graph(), published, k));
            ports.push_back(level);
            extents.push_back(Detect::Yolox::YoloxPortExtents{
                extents_of(builder.graph(), level[2]), extents_of(builder.graph(), level[0]),
                extents_of(builder.graph(), level[1])});
        }
        SA_TRY_ASSIGN(const Detect::Yolox::YoloxLayout layout,
                      Detect::Yolox::derive_yolox_layout(
                          input_[0], input_[1],
                          SushiRuntime::span<const Detect::Yolox::YoloxPortExtents>(
                              extents.data(), extents.size())));

        NN::ModelOutputs decoded;
        for (std::size_t k = 0; k < count; ++k)
        {
            // A level is a head of one slot whose anchor is one cell.
            const auto stride = static_cast<double>(layout.levels[k].stride);
            Graph::AnchorSlot cell;
            cell.coding = Graph::AnchorCoding::Offset;
            cell.stride_x = stride;
            cell.stride_y = stride;
            cell.anchor_width = stride;
            cell.anchor_height = stride;

            SA_TRY_ASSIGN(const ValueID head,
                          builder.concat_channels(SushiRuntime::span<const ValueID>(
                              ports[k].data(), ports[k].size())));
            SA_TRY_ASSIGN(const Graph::AnchorDetections found,
                          builder.anchor_decode(head, layout.classes, cell));
            LabelledLevelValues values;
            values.boxes = found.boxes;
            values.best = found.best;
            SA_TRY_ASSIGN(values.label, builder.argmax_rows(found.scores));
            SA_TRY(LabelledLevels::publish(decoded, k, values));
        }
        return std::move(decoded);
    }

} // namespace SushiAI::Vision::Inference::Detail
