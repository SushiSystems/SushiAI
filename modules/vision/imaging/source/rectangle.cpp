/**************************************************************************/
/* rectangle.cpp                                                          */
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
 * @file rectangle.cpp
 * @brief Implements the order and the batch shapes of rectangular validation.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/imaging/rectangle.hpp>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <utility>

#include <SushiAI/seam/seam.hpp>
#include <SushiAI/vision/imaging/resize.hpp>

namespace SushiAI::Vision::Imaging
{
    namespace
    {
        /** @brief Returns every dataset index by rising height / width, equal ratios in order. */
        [[nodiscard]] std::vector<std::size_t> sort_by_ratio(const std::vector<ImageSize>& sizes)
        {
            std::vector<std::size_t> order(sizes.size());
            std::iota(order.begin(), order.end(), std::size_t{0});

            const auto ratio_of = [&sizes](std::size_t index)
            {
                return static_cast<double>(sizes[index].height) / sizes[index].width;
            };
            std::stable_sort(order.begin(), order.end(), [&ratio_of](std::size_t a, std::size_t b)
            {
                return ratio_of(a) < ratio_of(b);
            });

            return order;
        }

        /** @brief Returns the least multiple of the stride that holds a side and the pad. */
        [[nodiscard]] Result<std::int32_t> pad_side(std::int32_t fitted,
                                                    const RectangleSettings& settings) noexcept
        {
            const double strides =
                std::ceil(static_cast<double>(fitted) / settings.stride + settings.pad);
            const double side = settings.stride * strides;
            SA_FAIL_IF(side > K_MAX_IMAGE_SIDE, StatusCode::InvalidDescription,
                       "plan_rectangular_batches: a batch side of {} pixels is above {}", side,
                       K_MAX_IMAGE_SIDE);

            return static_cast<std::int32_t>(side);
        }

        /** @brief Returns InvalidDescription unless there is an image and each size is valid. */
        [[nodiscard]] Status check_sizes(const std::vector<ImageSize>& sizes) noexcept
        {
            SA_FAIL_IF(sizes.empty(), StatusCode::InvalidDescription,
                       "plan_rectangular_batches: there is no image to order");

            for (std::size_t i = 0; i < sizes.size(); ++i)
                SA_FAIL_IF(!is_valid_size(sizes[i]), StatusCode::InvalidDescription,
                           "plan_rectangular_batches: image {} has a size of {}x{}; both sides "
                           "must be in [1, {}]",
                           i, sizes[i].height, sizes[i].width, K_MAX_IMAGE_SIDE);

            return Status();
        }

        /** @brief Orders the images and shapes each batch; the sizes and settings are valid. */
        [[nodiscard]] Result<RectangularBatches> plan_batches(const std::vector<ImageSize>& sizes,
                                                              const RectangleSettings& settings)
        {
            RectangularBatches batches;
            batches.batch_size = static_cast<std::size_t>(settings.batch_size);
            batches.order = sort_by_ratio(sizes);

            const ImageSize square = square_size(settings.image_size);
            for (std::size_t first = 0; first < sizes.size(); first += batches.batch_size)
            {
                const std::size_t end = std::min(first + batches.batch_size, sizes.size());
                ImageSize largest{1, 1};
                for (std::size_t position = first; position < end; ++position)
                {
                    const ImageSize fitted = fit_within(sizes[batches.order[position]], square);
                    largest.height = std::max(largest.height, fitted.height);
                    largest.width = std::max(largest.width, fitted.width);
                }

                SA_TRY_ASSIGN(const std::int32_t height, pad_side(largest.height, settings));
                SA_TRY_ASSIGN(const std::int32_t width, pad_side(largest.width, settings));
                batches.shapes.push_back(ImageSize{height, width});
            }

            return Result<RectangularBatches>(std::move(batches));
        }
    } // namespace

    Status validate_rectangle(const RectangleSettings& settings) noexcept
    {
        SA_FAIL_IF(!is_valid_side(settings.image_size), StatusCode::InvalidDescription,
                   "validate_rectangle: an image_size of {} must be in [1, {}]",
                   settings.image_size, K_MAX_IMAGE_SIDE);
        SA_FAIL_IF(settings.batch_size < 1, StatusCode::InvalidDescription,
                   "validate_rectangle: a batch_size of {} must be above zero",
                   settings.batch_size);
        SA_FAIL_IF(settings.stride < 1, StatusCode::InvalidDescription,
                   "validate_rectangle: a stride of {} must be above zero", settings.stride);
        SA_FAIL_IF(!std::isfinite(settings.pad) || settings.pad < 0.0,
                   StatusCode::InvalidDescription,
                   "validate_rectangle: a pad of {} must be finite and not negative",
                   settings.pad);

        return Status();
    }

    Result<RectangularBatches> plan_rectangular_batches(const std::vector<ImageSize>& sizes,
                                                        const RectangleSettings& settings) noexcept
    {
        SA_TRY(validate_rectangle(settings));
        SA_TRY(check_sizes(sizes));

        return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate, [&]()
        {
            return plan_batches(sizes, settings);
        });
    }
} // namespace SushiAI::Vision::Imaging
