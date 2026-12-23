/**************************************************************************/
/* preset_recipe.hpp                                                      */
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
 * @file preset_recipe.hpp
 * @brief Declares the recipe of the reference training transforms with typed overrides.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <limits>
#include <string_view>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/vision/datasets/chain_recipe.hpp>
#include <SushiAI/vision/imaging/flip.hpp>
#include <SushiAI/vision/imaging/full_affine_transform.hpp>
#include <SushiAI/vision/imaging/hsv.hpp>
#include <SushiAI/vision/imaging/mosaic.hpp>

namespace SushiAI::Vision::Datasets
{
    /** @brief Holds the settings of the mosaic, affine, colour and flip stages. */
    struct PresetSettings
    {
        /** @brief Holds the mosaic, its probability among them. */
        Imaging::MosaicSettings mosaic{};

        /** @brief Counts the first epochs that compose mosaics. */
        std::int32_t mosaic_epochs = std::numeric_limits<std::int32_t>::max();

        /** @brief Counts the last epochs of the run without mosaic; needs the run's length. */
        std::int32_t close_mosaic = 0;

        /** @brief Holds the affine; degrees, shear or perspective add the full homography. */
        Imaging::FullAffineSettings affine{};

        /** @brief Holds the colour jitter. */
        Imaging::HSVSettings hsv{};

        /** @brief Holds the horizontal flip. */
        Imaging::FlipSettings flip{};

        /** @brief Holds the probability of a vertical flip; 0 leaves the stage out. */
        float vertical_flip = 0.0f;
    };

    /** @brief Checks every stage's settings; InvalidDescription for one outside its ranges. */
    [[nodiscard]] Status validate_preset(const PresetSettings& settings) noexcept;

    /**
     * @brief Builds mosaic, affine, HSV and flips in one shared stream, the default pipeline.
     */
    class PresetRecipe final : public ChainRecipe
    {
        public:
            /** @brief Keeps the settings, which build() checks. */
            explicit PresetRecipe(const PresetSettings& settings) noexcept : settings_(settings)
            {

            }

            [[nodiscard]] std::string_view name() const noexcept override;

            [[nodiscard]] Result<Imaging::TransformChain> build(
                Imaging::ImageSize size) const noexcept override;

        private:
            /// @brief Holds the settings.
            PresetSettings settings_;
    };
} // namespace SushiAI::Vision::Datasets
