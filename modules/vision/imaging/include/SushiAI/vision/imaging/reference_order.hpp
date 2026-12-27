/**************************************************************************/
/* reference_order.hpp                                                    */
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
 * @file reference_order.hpp
 * @brief Declares the order the default detection pipeline runs its stages in.
 * @author Mustafa Garip
 */

#pragma once

#include <memory>

#include <SushiAI/failure/status.hpp>
#include <SushiAI/vision/imaging/transform_chain.hpp>

namespace SushiAI::Vision::Imaging
{
    /** @brief Holds the stages of the default detection pipeline, by what each one does. */
    struct ReferenceStages
    {
        std::unique_ptr<PartnerTransform> mosaic;        /**< Composes it with partners. */
        StageGate mosaic_gate{};                         /**< When the mosaic runs. */
        AnyTransform affine;                             /**< Warps the sample. */
        std::unique_ptr<PixelTransform> colour;          /**< Jitters the colours. */
        std::unique_ptr<SpatialTransform> vertical_flip; /**< Null leaves the stage out. */
        std::unique_ptr<SpatialTransform> flip;          /**< Mirrors the sample. */
    };

    /**
     * @brief Appends @p stages to @p chain in the order of the default detection pipeline.
     * @return What TransformChain::add returns for the first stage it refuses.
     */
    [[nodiscard]] Status add_reference_stages(TransformChain& chain,
                                              ReferenceStages stages) noexcept;
} // namespace SushiAI::Vision::Imaging
