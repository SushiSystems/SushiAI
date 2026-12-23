/**************************************************************************/
/* tone_transform.cpp                                                     */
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
 * @file tone_transform.cpp
 * @brief Implements the construction of each tone table.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/imaging/tone_transform.hpp>

#include <SushiAI/seam/seam.hpp>

#include "tone_tables.hpp"

namespace SushiAI::Vision::Imaging
{
    Result<std::unique_ptr<ToneTransform>> ToneTransform::make(
        const ToneSettings& settings) noexcept
    {
        SA_FAIL_IF(!(settings.gamma_min > 0.0f && settings.gamma_min <= settings.gamma_max) ||
                       settings.bits_min < 1 || settings.bits_min > 8 || settings.threshold < 0 ||
                       settings.threshold > 256,
                   StatusCode::InvalidDescription,
                   "Tone: a gamma range of [{}, {}] above 0, {} bits in [1, 8] and a threshold "
                   "of {} in [0, 256]",
                   settings.gamma_min, settings.gamma_max, settings.bits_min,
                   settings.threshold);

        return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate, [&]()
        {
            return std::unique_ptr<ToneTransform>(new ToneTransform(settings));
        });
    }

    Status ToneTransform::apply(Image& image, Random& random) noexcept
    {
        std::array<Detail::ByteTable, K_MAX_CHANNELS> tables{};

        switch (settings_.operation)
        {
            case ToneOperation::Gamma:
                tables.fill(Detail::gamma_table(
                    random.uniform(settings_.gamma_min, settings_.gamma_max)));
                break;
            case ToneOperation::AutoContrast:
                Detail::auto_contrast_tables(image.view(), tables);
                break;
            case ToneOperation::Equalize:
                Detail::equalize_tables(image.view(), tables);
                break;
            case ToneOperation::Posterize:
                tables.fill(Detail::posterize_table(
                    settings_.bits_min +
                    static_cast<std::int32_t>(random.index(
                        static_cast<std::uint32_t>(9 - settings_.bits_min)))));
                break;
            case ToneOperation::Solarize:
                tables.fill(Detail::solarize_table(settings_.threshold));
                break;
        }

        Detail::apply_tables(image, tables);
        return Status();
    }
} // namespace SushiAI::Vision::Imaging
