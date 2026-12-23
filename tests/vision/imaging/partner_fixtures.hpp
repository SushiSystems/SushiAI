/**************************************************************************/
/* partner_fixtures.hpp                                                   */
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
 * @file partner_fixtures.hpp
 * @brief Declares the sources the partner transform tests read from.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>

#include <SushiAI/failure/status.hpp>
#include <SushiAI/vision/imaging/partner_source.hpp>
#include <SushiAI/vision/imaging/sample_source.hpp>

#include <support/imaging_images.hpp>

namespace SushiAI::Test
{
    /** @brief Serves eight flat images, each with one box covering it. */
    class FlatSource final : public Vision::Imaging::SampleSource
    {
        public:
            [[nodiscard]] std::size_t size() const noexcept override { return 8; }

            [[nodiscard]] Status load(std::size_t index, Vision::Imaging::Image& image,
                                      Vision::Imaging::FileLabels& labels) const override
            {
                image = make_flat_image({16, 16}, 3, static_cast<std::uint8_t>(20 + index));
                labels.add(2, Vision::Imaging::NormalizedBox{0.5f, 0.5f, 1.0f, 1.0f});
                return Status();
            }
    };

    /** @brief Names the three samples after the asked one as its partners. */
    class NextPartners final : public Vision::Imaging::PartnerSource
    {
        public:
            [[nodiscard]] Vision::Imaging::MosaicPartners choose(
                std::size_t index, Vision::Imaging::Random&) override
            {
                return {(index + 1) % 8, (index + 2) % 8, (index + 3) % 8};
            }
    };
} // namespace SushiAI::Test
