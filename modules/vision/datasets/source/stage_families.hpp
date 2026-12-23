/**************************************************************************/
/* stage_families.hpp                                                     */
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
 * @file stage_families.hpp
 * @brief Declares the families of the transform table and the stage builders they share.
 * @author Mustafa Garip
 */

#pragma once

#include <memory>
#include <utility>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/vision/datasets/transform_table.hpp>
#include <SushiAI/vision/imaging/full_affine_transform.hpp>
#include <SushiAI/vision/imaging/transform_chain.hpp>

namespace SushiAI::Vision::Datasets::Detail
{
    /** @brief Returns the mosaic, affine, HSV and flip rows. */
    [[nodiscard]] SushiRuntime::span<const TransformEntry> reference_stages() noexcept;

    /** @brief Returns the crop, turn, deformation and fit rows. */
    [[nodiscard]] SushiRuntime::span<const TransformEntry> geometric_stages() noexcept;

    /** @brief Returns the colour, blur, noise, tone and compression rows. */
    [[nodiscard]] SushiRuntime::span<const TransformEntry> photometric_stages() noexcept;

    /** @brief Returns the erasing, dropout and grid rows. */
    [[nodiscard]] SushiRuntime::span<const TransformEntry> occlusion_stages() noexcept;

    /** @brief Returns the nine-tile mosaic, copy-paste and mixup rows. */
    [[nodiscard]] SushiRuntime::span<const TransformEntry> partner_stages() noexcept;

    /** @brief Returns the 3-Augment, RandAugment, TrivialAugmentWide and AugMix rows. */
    [[nodiscard]] SushiRuntime::span<const TransformEntry> policy_stages() noexcept;

    /** @brief Builds the plain affine, or the full one when degrees, shear or perspective ask. */
    [[nodiscard]] Result<Imaging::AnyTransform> make_affine_stage(
        const Imaging::FullAffineSettings& settings, Imaging::ImageSize size) noexcept;

    /** @brief Wraps a pixel transform a factory made as a stage. */
    template <typename Transform>
    [[nodiscard]] Imaging::AnyTransform pixel_stage(std::unique_ptr<Transform> made) noexcept
    {
        return std::unique_ptr<Imaging::PixelTransform>(std::move(made));
    }

    /** @brief Wraps a spatial transform a factory made as a stage. */
    template <typename Transform>
    [[nodiscard]] Imaging::AnyTransform spatial_stage(std::unique_ptr<Transform> made) noexcept
    {
        return std::unique_ptr<Imaging::SpatialTransform>(std::move(made));
    }

    /** @brief Wraps a partner transform a factory made as a stage. */
    template <typename Transform>
    [[nodiscard]] Imaging::AnyTransform partner_stage(std::unique_ptr<Transform> made) noexcept
    {
        return std::unique_ptr<Imaging::PartnerTransform>(std::move(made));
    }
} // namespace SushiAI::Vision::Datasets::Detail
