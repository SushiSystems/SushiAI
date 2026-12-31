/**************************************************************************/
/* choice_names.hpp                                                       */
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
 * @file choice_names.hpp
 * @brief Declares the strings a configuration states for the choices of an anchor head.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <string_view>

#include <SushiAI/vision/detect/anchor/head_options.hpp>
#include <SushiAI/vision/detect/anchor/head_training_options.hpp>

/** @brief Holds the units of the anchor part that no caller names. */
namespace SushiAI::Vision::Detect::Anchor::Detail
{
    /** @brief Pairs one enumerator with the string a section states for it. */
    template<typename Enumerator>
    struct ChoiceName
    {
        Enumerator value;      /**< The enumerator. */
        std::string_view name; /**< Its string in the section. */
    };

    /** @brief Lists every box loss with its string. */
    inline constexpr ChoiceName<BoxLoss> K_BOX_LOSS_NAMES[] = {
        {BoxLoss::SquaredError, "squared_error"},
        {BoxLoss::CompleteIoU, "complete_iou"}};

    /** @brief Lists every head coding with its string. */
    inline constexpr ChoiceName<HeadCoding> K_CODING_NAMES[] = {
        {HeadCoding::Logit, "logit"},
        {HeadCoding::Activated, "activated"}};

    /** @brief Returns the string @p table holds for @p value, or "unknown" without a row. */
    template<typename Enumerator, std::size_t N>
    [[nodiscard]] constexpr std::string_view choice_name(const ChoiceName<Enumerator> (&table)[N],
                                                         Enumerator value) noexcept
    {
        for (const ChoiceName<Enumerator>& row : table)
        {
            if (row.value == value)
                return row.name;
        }
        return "unknown";
    }
} // namespace SushiAI::Vision::Detect::Anchor::Detail
