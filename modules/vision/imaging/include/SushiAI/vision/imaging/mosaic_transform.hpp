/**************************************************************************/
/* mosaic_transform.hpp                                                   */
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
 * @file mosaic_transform.hpp
 * @brief Declares the four-image mosaic as a partner transform of a chain.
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
    /**
     * @brief Composes the canvas sample and three partners into a mosaic of twice each side.
     *
     * The draws are draw_mosaic's. The mask, when the canvas has one, is composed with the
     * same plan and the canvas's void value in the gaps.
     */
    class MosaicTransform final : public PartnerTransform
    {
        public:
            /**
             * @brief Builds a mosaic of partners loaded within @p size.
             * @return The transform; InvalidDescription for settings validate_mosaic refuses
             *         or a size validate_mosaic_size refuses.
             */
            [[nodiscard]] static Result<std::unique_ptr<MosaicTransform>> make(
                const MosaicSettings& settings, ImageSize size) noexcept;

            [[nodiscard]] Status apply(SampleCanvas& canvas, const PartnerContext& context,
                                       Random& random) noexcept override;

            /** @brief Takes boxes and masks; apply() needs the partner masks of a masked sample. */
            [[nodiscard]] Status check_content(
                const SampleContent& content) const noexcept override;

        private:
            /** @brief Stores settings and a size that make() has checked. */
            MosaicTransform(const MosaicSettings& settings, ImageSize size) noexcept
                : settings_(settings), size_(size)
            {

            }

            /** @brief Loads the partners of @p draw and composes image, labels and mask. */
            [[nodiscard]] Status compose(SampleCanvas& canvas, const PartnerContext& context,
                                         const MosaicDraw& draw);

            /// @brief Holds the settings.
            MosaicSettings settings_;

            /// @brief Holds the size a partner is loaded within.
            ImageSize size_;

            /// @brief Holds the scratch of one partner load.
            LoadBuffers buffers_;

            /// @brief Holds the resized images of the three partners.
            std::array<Image, K_MOSAIC_PARTNERS> partners_{};

            /// @brief Holds a mask at its stored resolution.
            Image decoded_mask_;

            /// @brief Holds the resized masks of the three partners.
            std::array<Image, K_MOSAIC_PARTNERS> partner_masks_{};

            /// @brief Holds the composed image before it replaces the canvas image.
            Image image_;

            /// @brief Holds the composed mask before it replaces the canvas mask.
            Image mask_;
    };
} // namespace SushiAI::Vision::Imaging
