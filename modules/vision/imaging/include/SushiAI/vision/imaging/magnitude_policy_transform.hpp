/**************************************************************************/
/* magnitude_policy_transform.hpp                                         */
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
 * @file magnitude_policy_transform.hpp
 * @brief Declares RandAugment and TrivialAugmentWide over one set of operations.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <memory>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/vision/imaging/image.hpp>
#include <SushiAI/vision/imaging/spatial_transform.hpp>

namespace SushiAI::Vision::Imaging
{
    /** @brief Names the magnitude ranges a policy draws from. */
    enum class PolicyRanges : std::uint8_t
    {
        Standard, /**< RandAugment's ranges (Cubuk et al.). */
        Wide,     /**< TrivialAugmentWide's ranges (Müller and Hutter). */
    };

    /** @brief Holds the settings of MagnitudePolicyTransform. */
    struct MagnitudePolicySettings
    {
        std::int32_t operations = 2;                  /**< Operations per sample, 1 to 16. */
        std::int32_t magnitude = 9;                   /**< Bin of 31, or -1 to draw each. */
        PolicyRanges ranges = PolicyRanges::Standard; /**< What bin 30 means. */
        std::uint8_t fill_value = 114;                /**< Value a warp leaves uncovered. */
    };

    /**
     * @brief Applies operations drawn uniformly, with replacement, at a magnitude bin.
     *
     * The set is identity, shear, translation, rotation, brightness, colour, contrast,
     * sharpness, posterize, solarize, autocontrast and equalize; signed ones draw their sign.
     * RandAugment is two operations at one magnitude; TrivialAugmentWide is one operation at a
     * drawn magnitude of the wide ranges. Labels and masks follow the geometric ones.
     */
    class MagnitudePolicyTransform final : public SpatialTransform
    {
        public:
            /**
             * @brief Builds the policy.
             * @return It, or InvalidDescription for settings outside their ranges.
             */
            [[nodiscard]] static Result<std::unique_ptr<MagnitudePolicyTransform>> make(
                const MagnitudePolicySettings& settings) noexcept;

            ~MagnitudePolicyTransform() override;

            [[nodiscard]] Status apply(SampleCanvas& canvas, Random& random) noexcept override;

            /** @brief Takes boxes and masks, which it moves with the image. */
            [[nodiscard]] Status check_content(
                const SampleContent& content) const noexcept override;

        private:
            /** @brief Holds the buffers the operations work in. */
            struct Scratch;

            /** @brief Stores settings that make() has checked. */
            MagnitudePolicyTransform(const MagnitudePolicySettings& settings,
                                     std::unique_ptr<Scratch> scratch) noexcept;

            /// @brief Holds the settings.
            MagnitudePolicySettings settings_;

            /// @brief Holds the operations' buffers.
            std::unique_ptr<Scratch> scratch_;
    };
} // namespace SushiAI::Vision::Imaging
