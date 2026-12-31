/**************************************************************************/
/* free_box_terms.hpp                                                     */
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
 * @file free_box_terms.hpp
 * @brief Defines the arithmetic of the box and distribution terms of one anchor.
 * @author Mustafa Garip
 * @see modules/core/device_kernels/README.md
 */

#pragma once

#include <cstddef>

#include <sycl/sycl.hpp>

#include "dual_number.hpp"

namespace SushiAI
{
    namespace DeviceKernels
    {
        namespace Detail
        {
            /** @brief Holds the sides of a box: left, top, right, bottom. */
            inline constexpr std::size_t K_BOX_SIDES = 4;

            /** @brief Holds the term each divisor of the complete IoU is kept above 0 by. */
            inline constexpr double K_OVERLAP_EPSILON = 1e-7;

            /** @brief Holds 4 / pi^2, the factor of the aspect term of the complete IoU. */
            inline constexpr double K_ASPECT_FACTOR = 0.40528473456935108578;

            /** @brief Holds the softmax of the bins of one side of a box. */
            template<typename T>
            struct SideDistribution
            {
                T largest;  /**< The largest logit. */
                T log_sum;  /**< The logarithm of the sum of `exp(logit - largest)`. */
                T expected; /**< The mean bin, the distance the side stands for. */

                /** @brief Returns the logarithm of the probability of a bin of @p logit. */
                [[nodiscard]] T log_probability(T logit) const noexcept
                {
                    return logit - largest - log_sum;
                }
            };

            /** @brief Returns the distribution the @p bins logits at @p logits describe. */
            template<typename T, typename S>
            [[nodiscard]] SideDistribution<T> distribution_of(const S* logits,
                                                              std::size_t bins) noexcept
            {
                SideDistribution<T> side;
                side.largest = static_cast<T>(logits[0]);
                for (std::size_t bin = 1; bin < bins; ++bin)
                    side.largest = sycl::fmax(side.largest, static_cast<T>(logits[bin]));

                T sum = T(0);
                T moment = T(0);
                for (std::size_t bin = 0; bin < bins; ++bin)
                {
                    const T share = sycl::exp(static_cast<T>(logits[bin]) - side.largest);
                    sum += share;
                    moment += share * static_cast<T>(bin);
                }
                side.log_sum = sycl::log(sum);
                side.expected = moment / sum;
                return side;
            }

            /**
             * @brief Returns the complete IoU of Zheng et al. (2020) of two corner boxes.
             * @tparam N T, or Dual<T> for the derivatives by the corners of the first box.
             * @param box The predicted x1 y1 x2 y2.
             * @param target The target x1 y1 x2 y2.
             */
            template<typename T, typename N>
            [[nodiscard]] N complete_iou(const N (&box)[K_BOX_SIDES],
                                         const T (&target)[K_BOX_SIDES]) noexcept
            {
                const T epsilon = static_cast<T>(K_OVERLAP_EPSILON);
                const N width = box[2] - box[0];
                const N height = box[3] - box[1] + epsilon;
                const T target_width = target[2] - target[0];
                const T target_height = target[3] - target[1] + epsilon;

                const N shared_width =
                    positive_part(smaller(box[2], target[2]) - larger(box[0], target[0]));
                const N shared_height =
                    positive_part(smaller(box[3], target[3]) - larger(box[1], target[1]));
                const N shared = shared_width * shared_height;
                const N covered =
                    width * height + target_width * target_height - shared + epsilon;
                const N iou = shared / covered;

                const N hull_width = larger(box[2], target[2]) - smaller(box[0], target[0]);
                const N hull_height = larger(box[3], target[3]) - smaller(box[1], target[1]);
                const N diagonal = hull_width * hull_width + hull_height * hull_height + epsilon;
                const N shift_x = box[0] + box[2] - (target[0] + target[2]);
                const N shift_y = box[1] + box[3] - (target[1] + target[3]);
                const N shift = (shift_x * shift_x + shift_y * shift_y) * T(0.25);

                const N angle =
                    arc_tangent(width / height) - T(sycl::atan(target_width / target_height));
                const N aspect = angle * angle * static_cast<T>(K_ASPECT_FACTOR);

                // The weight of the aspect term is a constant of the derivative.
                const T weight =
                    value_of(aspect) / (value_of(aspect) - value_of(iou) + T(1) + epsilon);
                return iou - shift / diagonal - aspect * weight;
            }
        } // namespace Detail
    } // namespace DeviceKernels
} // namespace SushiAI
