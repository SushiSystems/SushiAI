/**************************************************************************/
/* augmix_transform.hpp                                                   */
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
 * @file augmix_transform.hpp
 * @brief Declares AugMix, a blend of short augmentation chains with the image.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <memory>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/vision/imaging/spatial_transform.hpp>

namespace SushiAI::Vision::Imaging
{
    /** @brief Holds the settings of AugMixTransform. */
    struct AugMixSettings
    {
        std::int32_t width = 3;    /**< Chains blended, 1 to 8. */
        std::int32_t severity = 3; /**< Strength of each operation, 1 to 10. */
        bool keep_first_copy = false; /**< Leaves copy 0 clean, for consistency training. */
    };

    /**
     * @brief Blends width chains of 1 to 3 operations with the image (Hendrycks et al.).
     *
     * Chain weights are Dirichlet(1, ..., 1) and the blend with the image Beta(1, 1), the
     * paper's defaults. It moves pixels inside each chain only, so a sample with boxes or a
     * mask is refused.
     */
    class AugMixTransform final : public SpatialTransform
    {
        public:
            /**
             * @brief Builds the transform.
             * @return It, or InvalidDescription for settings outside their ranges.
             */
            [[nodiscard]] static Result<std::unique_ptr<AugMixTransform>> make(
                const AugMixSettings& settings) noexcept;

            ~AugMixTransform() override;

            [[nodiscard]] Status apply(SampleCanvas& canvas, Random& random) noexcept override;

            [[nodiscard]] Status check_content(
                const SampleContent& content) const noexcept override;

        private:
            /** @brief Holds the chain canvas, the operations' buffers and the float sum. */
            struct Scratch;

            /** @brief Stores settings that make() has checked. */
            AugMixTransform(const AugMixSettings& settings,
                            std::unique_ptr<Scratch> scratch) noexcept;

            /// @brief Holds the settings.
            AugMixSettings settings_;

            /// @brief Holds the buffers one apply() works in.
            std::unique_ptr<Scratch> scratch_;
    };
} // namespace SushiAI::Vision::Imaging
