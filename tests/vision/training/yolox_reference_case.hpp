/**************************************************************************/
/* yolox_reference_case.hpp                                               */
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
 * @file yolox_reference_case.hpp
 * @brief Reads the input of the YOLOX 0.3.0 loss dump the reference cases compare against.
 * @author Mustafa Garip
 * @see tools/reference/README.md
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/reference_files/reference_file.hpp>
#include <SushiAI/vision/detect/ground_truth.hpp>
#include <SushiAI/vision/training/yolox_host_assignment.hpp>
#include <SushiAI/vision/training/yolox_objective.hpp>

namespace SushiAI::YoloxReferenceTest
{
    /** @brief Names the dump below the fixture folder. */
    inline constexpr const char* K_FILE = "yolox_loss/loss.sacp";

    /** @brief Holds the images of the batch. */
    inline constexpr std::int64_t K_BATCH = 3;

    /** @brief Holds the classes of the head. */
    inline constexpr std::int64_t K_CLASSES = 3;

    /** @brief Holds the levels of the head. */
    inline constexpr std::size_t K_LEVELS = 3;

    /** @brief Holds the grid side of each level over the 64 pixel input. */
    inline constexpr std::array<std::int64_t, K_LEVELS> K_SIDES = {8, 4, 2};

    /** @brief Holds the stride of each level. */
    inline constexpr std::array<std::int64_t, K_LEVELS> K_STRIDES = {8, 16, 32};

    /** @brief Returns the objective over the dump's three square levels and its batch. */
    [[nodiscard]] inline Result<Vision::Training::YoloxObjective> make_objective()
    {
        Vision::Training::YoloxModelFacts facts;
        for (std::size_t level = 0; level < K_LEVELS; ++level)
        {
            const std::string prefix = "level" + std::to_string(level) + ".";
            facts.levels.push_back({K_SIDES[level], K_SIDES[level], K_STRIDES[level]});
            facts.ports.push_back({prefix + "classes", prefix + "boxes", prefix + "objectness"});
        }
        facts.classes = K_CLASSES;
        return Vision::Training::YoloxObjective::make(facts, Vision::Detect::Yolox::YoloxTask{},
                                                      K_BATCH, {});
    }

    /** @brief Returns tensor @p name of @p reference as float32, failing the test if absent. */
    inline std::vector<float> floats_of(Test::ReferenceFile& reference, const std::string& name)
    {
        const Test::ReferenceTensor tensor = reference.read(name);
        EXPECT_TRUE(tensor.found) << tensor.reason;
        return tensor.found ? tensor.floats() : std::vector<float>();
    }

    /** @brief Returns the padded truth of the batch, its boxes corners in pixels. */
    inline Vision::Detect::GroundTruthBatch read_truth(Test::ReferenceFile& reference)
    {
        Vision::Detect::GroundTruthBatch truth;
        const Test::ReferenceTensor boxes = reference.read("truth.boxes");
        const Test::ReferenceTensor labels = reference.read("truth.labels");
        const Test::ReferenceTensor valid = reference.read("truth.valid");
        EXPECT_TRUE(boxes.found && labels.found && valid.found) << boxes.reason;
        if (!boxes.found || !labels.found || !valid.found)
            return truth;

        truth.batch = K_BATCH;
        truth.max_boxes = boxes.shape.dim(1);
        truth.boxes = boxes.floats();
        truth.labels = labels.int64s();
        for (const std::int32_t flag : valid.int32s())
            truth.valid.push_back(static_cast<std::uint8_t>(flag));
        return truth;
    }

    /** @brief Assigns the dump's truth over its head outputs, the ports of @p host. */
    [[nodiscard]] inline Status assign(Vision::Training::YoloxHostAssignment& host,
                                       Test::ReferenceFile& reference)
    {
        std::vector<std::vector<float>> ports;
        for (const Vision::Training::HostValue& port : host.ports())
            ports.push_back(floats_of(reference, "ports." + port.name));
        std::vector<SushiRuntime::span<const float>> views;
        for (const std::vector<float>& values : ports)
            views.emplace_back(values.data(), values.size());
        return host.assign({views.data(), views.size()}, read_truth(reference));
    }

} // namespace SushiAI::YoloxReferenceTest
