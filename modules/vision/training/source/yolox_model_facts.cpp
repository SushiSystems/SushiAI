/**************************************************************************/
/* yolox_model_facts.cpp                                                  */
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
 * @file yolox_model_facts.cpp
 * @brief Implements the facts of a traced YOLOX model.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/training/yolox_model_facts.hpp>

#include <array>
#include <cstddef>
#include <utility>

#include <SushiAI/failure/status.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiAI/vision/detect/yolox/yolox_head_contract.hpp>

namespace SushiAI::Vision::Training
{
    namespace
    {
        /** @brief Holds the rank of one input sample, [H, W, C]. */
        constexpr std::int32_t K_SAMPLE_RANK = 3;

        /** @brief Holds the rank of a published head output, [B, H, W, channels]. */
        constexpr std::int32_t K_PORT_RANK = 4;

        /** @brief Returns the extents of output @p name, which must be of rank 4. */
        [[nodiscard]] Result<std::array<std::int64_t, 4>> extents_of(
            const std::vector<Train::OutputShape>& outputs, const std::string& name)
        {
            const Train::OutputShape* const output = Train::find_output_shape(outputs, name);
            SA_FAIL_IF(output == nullptr, StatusCode::InvalidDescription,
                       "the model does not publish the output '{}'; a YOLOX model publishes the "
                       "head's ports under their own names",
                       name);
            SA_FAIL_IF(output->shape.rank() != K_PORT_RANK, StatusCode::InvalidDescription,
                       "the output '{}' is {}; a YOLOX port is [B, H, W, channels]", name,
                       output->shape.to_string());

            return std::array<std::int64_t, 4>{output->shape.dim(0), output->shape.dim(1),
                                               output->shape.dim(2), output->shape.dim(3)};
        }

        /** @brief Returns the names of the ports of level @p level. */
        [[nodiscard]] YoloxLevelPorts ports_of(std::size_t level)
        {
            using Detect::Yolox::yolox_port_name;

            return YoloxLevelPorts{yolox_port_name(level, Detect::Yolox::K_YOLOX_CLASSES),
                                   yolox_port_name(level, Detect::Yolox::K_YOLOX_BOXES),
                                   yolox_port_name(level, Detect::Yolox::K_YOLOX_OBJECTNESS)};
        }

        /** @brief Reads the ports of every level, from level 0 to the first absent one. */
        [[nodiscard]] Status read_levels(const std::vector<Train::OutputShape>& outputs,
                                         YoloxModelFacts& facts,
                                         std::vector<Detect::Yolox::YoloxPortExtents>& extents)
        {
            for (std::size_t level = 0;; ++level)
            {
                YoloxLevelPorts ports = ports_of(level);
                if (level > 0 && Train::find_output_shape(outputs, ports.boxes) == nullptr)
                    return Status();

                Detect::Yolox::YoloxPortExtents held;
                SA_TRY_ASSIGN(held.classes, extents_of(outputs, ports.classes));
                SA_TRY_ASSIGN(held.boxes, extents_of(outputs, ports.boxes));
                SA_TRY_ASSIGN(held.objectness, extents_of(outputs, ports.objectness));
                extents.push_back(held);
                facts.ports.push_back(std::move(ports));
            }
        }
    } // namespace

    Result<YoloxModelFacts> derive_yolox_model_facts(
        const Shape& input_sample, const std::vector<Train::OutputShape>& outputs) noexcept
    {
        SA_FAIL_IF(input_sample.rank() != K_SAMPLE_RANK, StatusCode::InvalidDescription,
                   "the model reads samples of {}; a YOLOX model needs [H, W, C]",
                   input_sample.to_string());

        YoloxModelFacts facts;
        std::vector<Detect::Yolox::YoloxPortExtents> extents;
        SA_TRY(::SushiAI::Detail::guard(::SushiAI::Detail::SeamPhase::Allocate,
                                        [&outputs, &facts, &extents]() -> Status
        {
            return read_levels(outputs, facts, extents);
        }));

        SA_TRY_ASSIGN(Detect::Yolox::YoloxLayout layout,
                      Detect::Yolox::derive_yolox_layout(
                          input_sample.dim(0), input_sample.dim(1),
                          SushiRuntime::span<const Detect::Yolox::YoloxPortExtents>(
                              extents.data(), extents.size())));
        facts.levels = std::move(layout.levels);
        facts.classes = layout.classes;

        return Result<YoloxModelFacts>(std::move(facts));
    }

} // namespace SushiAI::Vision::Training
