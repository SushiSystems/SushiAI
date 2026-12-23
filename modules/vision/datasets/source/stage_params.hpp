/**************************************************************************/
/* stage_params.hpp                                                       */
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
 * @file stage_params.hpp
 * @brief Declares the typed reads of a stage object's keys, each with its default.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <string>
#include <string_view>

#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>

namespace SushiAI::Vision::Datasets::Detail
{
    /** @brief Reads the keys of one object; an absent key gives its fallback. */
    class StageParams final
    {
        public:
            /** @brief Views a section, which outlives the reader, named @p context. */
            StageParams(const Config::Value& section, std::string_view context) noexcept
                : section_(&section), context_(context)
            {

            }

            /** @brief Reads a number float32 holds. */
            [[nodiscard]] Result<float> real(std::string_view key, float fallback) const noexcept;

            /** @brief Reads an integer int32 holds. */
            [[nodiscard]] Result<std::int32_t> whole(std::string_view key,
                                                     std::int32_t fallback) const noexcept;

            /** @brief Reads an integer in [0, 255]. */
            [[nodiscard]] Result<std::uint8_t> byte(std::string_view key,
                                                    std::uint8_t fallback) const noexcept;

            /** @brief Reads a boolean. */
            [[nodiscard]] Result<bool> flag(std::string_view key, bool fallback) const noexcept;

            /** @brief Reads a string. */
            [[nodiscard]] Result<std::string> word(std::string_view key,
                                                   std::string_view fallback) const noexcept;

        private:
            /// @brief Points at the section.
            const Config::Value* section_;

            /// @brief Names the section in a message.
            std::string_view context_;
    };
} // namespace SushiAI::Vision::Datasets::Detail
