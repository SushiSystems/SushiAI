/**************************************************************************/
/* transform_table.hpp                                                    */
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
 * @file transform_table.hpp
 * @brief Declares the table that maps a stage type of the compose pipeline to what builds it.
 * @author Mustafa Garip
 */

#pragma once

#include <string_view>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/vision/imaging/image.hpp>
#include <SushiAI/vision/imaging/transform_chain.hpp>

namespace SushiAI::Vision::Datasets
{
    /** @brief Holds what a stage factory is told. */
    struct StageRequest
    {
        /** @brief Holds the stage object, from which the factory reads its keys. */
        const Config::Value& section;

        /** @brief Names the stage in a message. */
        std::string_view context;

        /** @brief Holds the size the pipeline's samples come out at. */
        Imaging::ImageSize image_size;
    };

    /**
     * @brief Builds one stage's transform.
     * @return The transform, never null; InvalidDescription for a key value it refuses.
     */
    using TransformFactory = Result<Imaging::AnyTransform> (*)(const StageRequest& request);

    /** @brief Holds one row of the transform table. */
    struct TransformEntry
    {
        /** @brief Names the stage, as a data section spells it. */
        std::string_view type;

        /** @brief Points at what builds the stage; never null. */
        TransformFactory make;

        /** @brief Lists the keys make reads, beside those every stage has. */
        SushiRuntime::span<const std::string_view> keys;

        /** @brief Holds the gate probability of a stage that states no "p". */
        float default_probability = 1.0f;
    };

    /** @brief Returns the rows of the table, one span per family of transforms. */
    [[nodiscard]] SushiRuntime::span<const SushiRuntime::span<const TransformEntry>>
    transform_table() noexcept;

    /** @brief Returns the row of @p type, or null when the table holds none. */
    [[nodiscard]] const TransformEntry* find_transform(std::string_view type) noexcept;
} // namespace SushiAI::Vision::Datasets
