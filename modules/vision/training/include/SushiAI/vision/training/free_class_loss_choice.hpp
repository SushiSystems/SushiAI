/**************************************************************************/
/* free_class_loss_choice.hpp                                             */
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
 * @file free_class_loss_choice.hpp
 * @brief Declares the functions that build the class loss an anchor-free objective selects.
 * @author Mustafa Garip
 * @see modules/vision/training/README.md
 */

#pragma once

#include <memory>
#include <string_view>

#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/vision/training/free_class_loss.hpp>

namespace SushiAI::Vision::Training
{
    /** @brief Holds the member of an objective section that selects the class loss. */
    inline constexpr std::string_view K_FREE_CLASS_LOSS_KEY = "class_loss";

    /**
     * @brief Returns the sigmoid cross entropy of every class against its task-aligned score.
     * @return The loss, never null.
     */
    [[nodiscard]] Result<std::shared_ptr<const FreeClassLoss>>
        make_assigned_class_loss() noexcept;

    /**
     * @brief Reads "class_loss" of an objective section, `{"type": T, ...}`, T being "bce",
     *        "varifocal" ("alpha" 0.75, "gamma" 2) or "mal" ("gamma" 1.5).
     * @param section The "objective" object of a training file.
     * @return The loss, make_assigned_class_loss() when absent; or InvalidDescription.
     */
    [[nodiscard]] Result<std::shared_ptr<const FreeClassLoss>> read_free_class_loss(
        const Config::Value& section) noexcept;

} // namespace SushiAI::Vision::Training
