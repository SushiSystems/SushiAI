/**************************************************************************/
/* sampler_config.hpp                                                     */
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
 * @file sampler_config.hpp
 * @brief Declares the reading of a training file's "sampler" section.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <memory>
#include <string_view>
#include <vector>

#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/data/index_sampler.hpp>

namespace SushiAI
{
    namespace Data
    {
        /** @brief Names the data section's key that states a sampler. */
        inline constexpr std::string_view K_SAMPLER_KEY = "sampler";

        /** @brief Holds the categories each sample carries, for class-aware samplers. */
        struct SampleCategories
        {
            std::vector<std::vector<std::int32_t>> of; /**< Categories of each sample. */
            std::int32_t count = 0;                    /**< Categories there are. */
        };

        /**
         * @brief Builds the sampler @p section states by its "type".
         *
         * "weighted" takes power (1 = inverse class frequency) or class_weights, and length;
         * "repeat_factor" takes threshold (LVIS); "repeated" takes copies.
         * @return The sampler, or InvalidDescription naming the key refused, or a class-aware
         *         type over samples that carry no category.
         */
        [[nodiscard]] Result<std::unique_ptr<IndexSampler>> make_sampler(
            const Config::Value& section, std::string_view context,
            const SampleCategories& categories, std::uint64_t seed) noexcept;
    } // namespace Data
} // namespace SushiAI
