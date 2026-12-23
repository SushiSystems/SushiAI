/**************************************************************************/
/* clahe_transform.hpp                                                    */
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
 * @file clahe_transform.hpp
 * @brief Declares contrast-limited adaptive histogram equalisation of the value channel.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/vision/imaging/image.hpp>
#include <SushiAI/vision/imaging/pixel_transform.hpp>

namespace SushiAI::Vision::Imaging
{
    /** @brief Holds the tile grid and the clip limit (albumentations' defaults). */
    struct ClaheSettings
    {
        std::int32_t tiles = 8; /**< Tiles per side, in [1, 64]. */
        float clip_max = 4.0f;  /**< The limit drawn in [1, clip_max], at least 1. */
    };

    /**
     * @brief Equalises each tile's value histogram, clipped at a limit, and blends tables.
     *
     * The limit is clip times the tile's mean bin count; the excess is spread over all bins.
     */
    class ClaheTransform final : public PixelTransform
    {
        public:
            /**
             * @brief Builds the equalisation.
             * @return The transform; InvalidDescription for tiles outside [1, 64] or a clip
             *         limit below 1.
             */
            [[nodiscard]] static Result<std::unique_ptr<ClaheTransform>> make(
                const ClaheSettings& settings) noexcept;

            [[nodiscard]] Status apply(Image& image, Random& random) noexcept override;

        private:
            /** @brief Stores settings that make() has checked. */
            explicit ClaheTransform(const ClaheSettings& settings) noexcept : settings_(settings)
            {

            }

            /// @brief Holds the settings.
            ClaheSettings settings_;

            /// @brief Holds the value channel of the image.
            std::vector<std::uint8_t> value_;

            /// @brief Holds the 256-entry table of every tile.
            std::vector<std::uint8_t> tables_;
    };
} // namespace SushiAI::Vision::Imaging
