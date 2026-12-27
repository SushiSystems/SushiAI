/**************************************************************************/
/* partner_mixup_transform.hpp                                            */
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
 * @file partner_mixup_transform.hpp
 * @brief Declares the blend of a partner image into a detection sample.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <memory>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/vision/imaging/image.hpp>
#include <SushiAI/vision/imaging/partner_transform.hpp>
#include <SushiAI/vision/imaging/sample_loading.hpp>

namespace SushiAI::Vision::Imaging
{
    /** @brief Holds the blend of PartnerMixUpTransform. */
    struct PartnerMixUpSettings
    {
        /** @brief Holds k of the Beta(k, k) blend weight, in [1, 256]; 1 is uniform. */
        std::int32_t shape = 2;

        /** @brief Holds the value around a partner smaller than the canvas. */
        std::uint8_t fill_value = 114;
    };

    /**
     * @brief Blends a letterboxed partner over the sample and keeps both label sets.
     *
     * Draws context.partners.choose, whose first partner is used, then 2k - 1 uniform values;
     * the k-th smallest is the weight. A byte becomes round(weight * sample + (1 - weight) *
     * partner) and the partner's objects follow the sample's. A mask is refused, since class
     * indices do not blend.
     */
    class PartnerMixUpTransform final : public PartnerTransform
    {
        public:
            /**
             * @brief Builds the transform.
             * @return It, or InvalidDescription for a shape outside [1, 256].
             */
            [[nodiscard]] static Result<std::unique_ptr<PartnerMixUpTransform>> make(
                const PartnerMixUpSettings& settings) noexcept;

            [[nodiscard]] Status apply(SampleCanvas& canvas, const PartnerContext& context,
                                       Random& random) noexcept override;

            [[nodiscard]] Status check_content(
                const SampleContent& content) const noexcept override;

        private:
            /** @brief Stores settings that make() has checked. */
            explicit PartnerMixUpTransform(const PartnerMixUpSettings& settings) noexcept
                : settings_(settings)
            {

            }

            /// @brief Holds the settings.
            PartnerMixUpSettings settings_;

            /// @brief Holds the decoder's scratch.
            LoadBuffers buffers_;

            /// @brief Holds the partner's image as loaded.
            Image partner_;

            /// @brief Holds the partner's image letterboxed to the canvas.
            Image letterboxed_;
    };
} // namespace SushiAI::Vision::Imaging
