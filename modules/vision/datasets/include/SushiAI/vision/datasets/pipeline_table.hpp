/**************************************************************************/
/* pipeline_table.hpp                                                     */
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
 * @file pipeline_table.hpp
 * @brief Declares the table that maps the name of a pipeline to what builds it.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/vision/datasets/byte_source.hpp>
#include <SushiAI/vision/datasets/fit_sample.hpp>
#include <SushiAI/vision/datasets/sample_pipeline.hpp>

namespace SushiAI::Vision::Datasets
{
    /** @brief Holds what a pipeline factory is told of the dataset it builds a pipeline for. */
    struct PipelineRequest
    {
        /** @brief Holds the input size and how the task fits an image to it. */
        SampleFitOptions fit{};

        /** @brief Counts the channels of the input. */
        std::int32_t channels = 0;

        /** @brief Holds the seed of the dataset. */
        std::uint64_t seed = 0;

        /**
         * @brief Serves the files of the samples to the pipeline; null reads the file system.
         * @pre The source, when given, outlives the pipeline.
         */
        const ByteSource* source = nullptr;

        /** @brief False when the task's collator reads no mask, so none is decoded. */
        bool decode_masks = true;

        /** @brief Holds the data section, from which a row reads the keys it lists. */
        Config::Value section;

        /** @brief Names the section in a message. */
        std::string context;
    };

    /**
     * @brief Builds one pipeline for a dataset.
     * @return The pipeline, never null; InvalidDescription for a request it cannot serve.
     */
    using PipelineFactory =
        Result<std::unique_ptr<const SamplePipeline>> (*)(const PipelineRequest& request);

    /**
     * @brief Checks the keys a row reads of a data section, before any file is read.
     * @return Ok; InvalidDescription for a key value the row's factory would refuse.
     */
    using PipelineCheck = Status (*)(const Config::Value& section, std::string_view context);

    /** @brief Holds one row of the pipeline table. */
    struct PipelineEntry
    {
        /** @brief Names the pipeline, as a data section spells it. */
        std::string_view name;

        /** @brief Points at what builds the pipeline; never null. */
        PipelineFactory make;

        /**
         * @brief Lists the keys the row reads of PipelineRequest::section.
         *
         * The section reader refuses a key that no section, reader, task or pipeline row lists.
         */
        SushiRuntime::span<const std::string_view> keys;

        /** @brief Points at the check of those keys; null for a row that reads none. */
        PipelineCheck check = nullptr;
    };

    /**
     * @brief Returns the rows of the table.
     *
     * They are none, which only fits; default, the reference training transforms, whose preset
     * object overrides their settings; darknet, the crop and colour distortion of Darknet's
     * detector training, which reads the keys jitter, hue, saturation and exposure of the
     * section; and compose, the stages a compose object lists.
     */
    [[nodiscard]] SushiRuntime::span<const PipelineEntry> pipeline_table() noexcept;

    /**
     * @brief Returns the pipeline a "pipeline" value names: a string, a preset object or a
     *        compose object.
     * @return The name, whether or not the table holds it; InvalidDescription for a value of
     *         another shape.
     */
    [[nodiscard]] Result<std::string> pipeline_name_of(const Config::Value& stated,
                                                       std::string_view context) noexcept;

    /** @brief Returns the row named @p name, or null when the table holds none. */
    [[nodiscard]] const PipelineEntry* find_pipeline(std::string_view name) noexcept;
} // namespace SushiAI::Vision::Datasets
