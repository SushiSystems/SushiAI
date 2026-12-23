/**************************************************************************/
/* partner_transform.hpp                                                  */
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
 * @file partner_transform.hpp
 * @brief Declares a transform that combines a sample with partner samples of its dataset.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>

#include <SushiAI/failure/status.hpp>
#include <SushiAI/vision/imaging/mask_source.hpp>
#include <SushiAI/vision/imaging/partner_source.hpp>
#include <SushiAI/vision/imaging/random.hpp>
#include <SushiAI/vision/imaging/sample_canvas.hpp>
#include <SushiAI/vision/imaging/sample_source.hpp>

namespace SushiAI::Vision::Imaging
{
    /** @brief Holds where a partner transform finds the other samples. */
    struct PartnerContext
    {
        /** @brief Loads the partners' images and labels. */
        const SampleSource& samples;

        /** @brief Loads the partners' masks; null when no mask is made. */
        const MaskSource* masks;

        /** @brief Chooses the partners. */
        PartnerSource& partners;

        /** @brief Holds the index of the sample the canvas holds. */
        std::size_t index;
    };

    /**
     * @brief Combines a sample with partner samples, keeping labels and mask aligned.
     *
     * An implementer may keep scratch images, so one instance serves one thread.
     */
    class PartnerTransform
    {
        public:
            /** @brief Destroys the transform through a base pointer. */
            virtual ~PartnerTransform() = default;

            /**
             * @brief Combines the canvas with the partners one generator chooses.
             * @return Success, or the failure of a partner's load or of the composition.
             */
            [[nodiscard]] virtual Status apply(SampleCanvas& canvas, const PartnerContext& context,
                                               Random& random) noexcept = 0;

            /**
             * @brief Checks that the stage takes samples that carry @p content.
             * @return Success; else why its apply() refuses such a sample.
             */
            [[nodiscard]] virtual Status check_content(
                const SampleContent& content) const noexcept = 0;
    };
} // namespace SushiAI::Vision::Imaging
