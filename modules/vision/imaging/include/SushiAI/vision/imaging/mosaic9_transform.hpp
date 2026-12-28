/**************************************************************************/
/* mosaic9_transform.hpp                                                  */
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
 * @file mosaic9_transform.hpp
 * @brief Declares the nine-tile mosaic.
 * @author Mustafa Garip
 */

#pragma once

#include <array>
#include <memory>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/vision/imaging/image.hpp>
#include <SushiAI/vision/imaging/mosaic.hpp>
#include <SushiAI/vision/imaging/partner_transform.hpp>
#include <SushiAI/vision/imaging/sample_loading.hpp>

namespace SushiAI::Vision::Imaging
{
    /** @brief Counts the tiles of a nine-tile mosaic. */
    inline constexpr std::size_t K_MOSAIC9_TILES = 9;

    /**
     * @brief Lays the sample and eight partners on a 3x3 grid and crops 2H by 2W of it.
     *
     * The sample sits in the centre cell and every other tile touches its cell's side toward
     * the centre. The crop's corner is drawn over the grid, so the output has the size a
     * four-tile mosaic has and the same affine follows it. The gate is drawn first; a closed one
     * asks for no partner.
     */
    class Mosaic9Transform final : public PartnerTransform
    {
        public:
            /**
             * @brief Builds the mosaic for samples fitted within @p size.
             * @return The transform; what validate_mosaic refuses, and InvalidDescription for
             *         a size whose 3x3 grid is larger than an image may be.
             */
            [[nodiscard]] static Result<std::unique_ptr<Mosaic9Transform>> make(
                const MosaicSettings& settings, ImageSize size) noexcept;

            [[nodiscard]] Status apply(SampleCanvas& canvas, const PartnerContext& context,
                                       Random& random) noexcept override;

            /** @brief Takes boxes and masks; apply() needs the partner masks of a masked sample. */
            [[nodiscard]] Status check_content(
                const SampleContent& content) const noexcept override;

        private:
            /** @brief Stores settings and a size that make() has checked. */
            Mosaic9Transform(const MosaicSettings& settings, ImageSize size) noexcept
                : settings_(settings), size_(size)
            {

            }

            /** @brief Composes the grid on the canvas and crops it at @p left, @p top. */
            [[nodiscard]] Status compose(SampleCanvas& canvas, const PartnerContext& context,
                                         const std::array<std::size_t, K_MOSAIC9_TILES - 1>&
                                             partners,
                                         std::int32_t left, std::int32_t top);

            /// @brief Holds the settings.
            MosaicSettings settings_;

            /// @brief Holds the size samples are fitted within.
            ImageSize size_;

            /// @brief Holds the decoder's scratch.
            LoadBuffers buffers_;

            /// @brief Holds the partners' images.
            std::array<Image, K_MOSAIC9_TILES - 1> partners_{};

            /// @brief Holds a partner's mask before its resize.
            Image decoded_mask_;

            /// @brief Holds the partners' masks.
            std::array<Image, K_MOSAIC9_TILES - 1> partner_masks_{};

            /// @brief Holds the grid's pixels.
            Image grid_;

            /// @brief Holds the grid's mask.
            Image grid_mask_;
    };
} // namespace SushiAI::Vision::Imaging
