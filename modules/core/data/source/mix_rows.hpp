/**************************************************************************/
/* mix_rows.hpp                                                           */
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
 * @file mix_rows.hpp
 * @brief Declares the pairing, blending and pasting the mixing transforms share.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <optional>
#include <string_view>
#include <vector>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/data/batch_gate.hpp>
#include <SushiAI/data/batch_transform.hpp>

namespace SushiAI::Data::Mixing
{
    /** @brief Holds a rectangle of rows and columns pasted from the partner row. */
    struct Region
    {
        std::int64_t top = 0;    /**< First row. */
        std::int64_t left = 0;   /**< First column. */
        std::int64_t height = 0; /**< Rows. */
        std::int64_t width = 0;  /**< Columns. */
    };

    /** @brief Holds one batch's mix: the share each row keeps of itself. */
    struct Mix
    {
        double weight = 1.0;          /**< 1 leaves the batch as it was. */
        std::optional<Region> region; /**< Set to paste a region instead of blending. */
    };

    /** @brief Refuses an alpha that is not positive or a gate outside its ranges. */
    [[nodiscard]] Status check_settings(double alpha, const BatchGate& gate,
                                        std::string_view unit) noexcept;

    /** @brief Returns whether @p gate lets a transform act on this draw, given @p u. */
    [[nodiscard]] bool is_open(const BatchGate& gate, const BatchDraw& draw, double u) noexcept;

    /**
     * @brief Returns the targets after mixing, adding "soft_labels" for integer labels.
     * @param pastes Whether rows are pasted by region, which admits masks and needs [H, W, C].
     */
    [[nodiscard]] Result<std::vector<TargetDescription>> describe_mixed(
        const InputDescription& input, const std::vector<TargetDescription>& targets, bool pastes,
        std::string_view unit) noexcept;

    /** @brief Writes @p source mixed with its mirrored rows into @p batch. */
    [[nodiscard]] Status mix_rows(const Batch& source, const Mix& mix, Batch& batch,
                                  std::string_view unit) noexcept;
} // namespace SushiAI::Data::Mixing
