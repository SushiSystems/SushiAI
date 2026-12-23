/**************************************************************************/
/* gaussian_blur_transform.cpp                                            */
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
 * @file gaussian_blur_transform.cpp
 * @brief Implements the two separable passes of the Gaussian blur.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/imaging/gaussian_blur_transform.hpp>

#include <algorithm>

#include <SushiAI/seam/seam.hpp>

#include "adjustments.hpp"
#include "gaussian_kernel.hpp"

namespace SushiAI::Vision::Imaging
{
    Result<std::unique_ptr<GaussianBlurTransform>> GaussianBlurTransform::make(
        const GaussianBlurSettings& settings) noexcept
    {
        SA_FAIL_IF(!(settings.sigma_min > 0.0f && settings.sigma_min <= settings.sigma_max &&
                     settings.sigma_max <= 50.0f),
                   StatusCode::InvalidDescription,
                   "GaussianBlur: a sigma range of [{}, {}] is not inside (0, 50]",
                   settings.sigma_min, settings.sigma_max);

        return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate, [&]()
        {
            return std::unique_ptr<GaussianBlurTransform>(new GaussianBlurTransform(settings));
        });
    }

    Status GaussianBlurTransform::apply(Image& image, Random& random) noexcept
    {
        const float sigma = random.uniform(settings_.sigma_min, settings_.sigma_max);

        return SushiAI::Detail::guard(SushiAI::Detail::SeamPhase::Allocate, [&]()
        {
            Detail::gaussian_kernel(sigma, kernel_);
            const auto radius = static_cast<std::int32_t>(kernel_.size() / 2);
            const std::int32_t width = image.width();
            const std::int32_t height = image.height();
            const std::int32_t channels = image.channels();
            const std::int32_t stride = width * channels;
            across_.resize(image.byte_count());

            for (std::int32_t y = 0; y < height; ++y)
            {
                const std::uint8_t* in = image.row(y);
                for (std::int32_t x = 0; x < width; ++x)
                {
                    for (std::int32_t c = 0; c < channels; ++c)
                    {
                        float sum = 0.0f;
                        for (std::int32_t k = -radius; k <= radius; ++k)
                        {
                            const std::int32_t sx = std::clamp(x + k, 0, width - 1);
                            sum += kernel_[static_cast<std::size_t>(k + radius)] *
                                   in[sx * channels + c];
                        }
                        across_[static_cast<std::size_t>(y * stride + x * channels + c)] = sum;
                    }
                }
            }

            for (std::int32_t y = 0; y < height; ++y)
            {
                std::uint8_t* out = image.row(y);
                for (std::int32_t i = 0; i < stride; ++i)
                {
                    float sum = 0.0f;
                    for (std::int32_t k = -radius; k <= radius; ++k)
                    {
                        const std::int32_t sy = std::clamp(y + k, 0, height - 1);
                        sum += kernel_[static_cast<std::size_t>(k + radius)] *
                               across_[static_cast<std::size_t>(sy * stride + i)];
                    }
                    out[i] = Detail::clamp_byte(sum);
                }
            }

            return Status();
        });
    }
} // namespace SushiAI::Vision::Imaging
