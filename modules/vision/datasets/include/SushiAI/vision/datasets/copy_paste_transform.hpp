/**************************************************************************/
/* copy_paste_transform.hpp                                               */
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
 * @file copy_paste_transform.hpp
 * @brief Declares the pasting of a partner's segmented objects onto a sample.
 * @author Mustafa Garip
 */

#pragma once

#include <memory>
#include <vector>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/vision/imaging/image.hpp>
#include <SushiAI/vision/imaging/label_set.hpp>
#include <SushiAI/vision/imaging/partner_transform.hpp>
#include <SushiAI/vision/imaging/sample_loading.hpp>

namespace SushiAI::Vision::Datasets
{
    /** @brief Holds how partner objects are pasted. */
    struct CopyPasteSettings
    {
        /** @brief Holds the probability each polygon object of the partner is pasted. */
        float object_probability = 0.5f;

        /** @brief Holds the fraction of an object that must stay uncovered to keep it. */
        float min_visibility = 0.1f;

        /** @brief Holds the probability the partner is mirrored before pasting. */
        float flip_probability = 0.5f;
    };

    /**
     * @brief Pastes a partner's polygon objects at a random offset (Ghiasi et al.).
     *
     * The partner is fitted within the canvas. Pasted pixels take the partner's image, mask
     * and labels; an object of the sample covered past min_visibility is dropped, and one
     * partly covered keeps its box and polygon. Box-only partner objects are not pasted.
     */
    class CopyPasteTransform final : public Imaging::PartnerTransform
    {
        public:
            /**
             * @brief Builds the pasting.
             * @return The transform; InvalidDescription for a value outside [0, 1].
             */
            [[nodiscard]] static Result<std::unique_ptr<CopyPasteTransform>> make(
                const CopyPasteSettings& settings) noexcept;

            [[nodiscard]] Status apply(Imaging::SampleCanvas& canvas,
                                       const Imaging::PartnerContext& context,
                                       Imaging::Random& random) noexcept override;

            /** @brief Takes boxes and masks; apply() needs the partner masks of a masked sample. */
            [[nodiscard]] Status check_content(
                const Imaging::SampleContent& content) const noexcept override;

        private:
            /** @brief Stores settings that make() has checked. */
            explicit CopyPasteTransform(const CopyPasteSettings& settings) noexcept
                : settings_(settings)
            {

            }

            /**
             * @brief Draws the partner objects to paste and rasterises them into cover_.
             * @return The pasted labels in canvas pixels.
             */
            [[nodiscard]] Result<Imaging::Labels> select(const Imaging::Labels& partner,
                                                         Imaging::ImageSize canvas,
                                                         Imaging::Point offset,
                                                         Imaging::Random& random);

            /** @brief Drops the objects of @p labels that cover_ hides past the threshold. */
            [[nodiscard]] Status drop_hidden(Imaging::Labels& labels, Imaging::ImageSize size);

            /// @brief Holds the settings.
            CopyPasteSettings settings_;

            /// @brief Holds the decoder's scratch.
            Imaging::LoadBuffers buffers_;

            /// @brief Holds the partner's image.
            Imaging::Image partner_;

            /// @brief Holds the partner's mask before its resize.
            Imaging::Image decoded_mask_;

            /// @brief Holds the partner's mask.
            Imaging::Image partner_mask_;

            /// @brief Holds 1 where a pasted object lands.
            Imaging::Image cover_;

            /// @brief Holds one object's raster.
            Imaging::Image object_;
    };
} // namespace SushiAI::Vision::Datasets
