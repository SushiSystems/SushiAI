/**************************************************************************/
/* norm_activation.hpp                                                    */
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
 * @file norm_activation.hpp
 * @brief Declares the activations a batch normalisation computes in its own kernels.
 * @author Mustafa Garip
 */

#pragma once

#include <SushiBLAS/arithmetic/mish.hpp>
#include <SushiBLAS/arithmetic/safe_math.hpp>
#include <SushiBLAS/geometry/convolution_activation.hpp>

namespace SushiAI
{
    namespace DeviceKernels
    {
        /** @brief Leaves a normalised value as it is. */
        struct NoActivation
        {
            /** @brief Tells that slope() ignores its argument. */
            static constexpr bool K_READS_INPUT = false;

            /** @brief Returns @p x. */
            template<typename T>
            [[nodiscard]] T value(T x) const noexcept
            {
                return x;
            }

            /** @brief Returns 1. */
            template<typename T>
            [[nodiscard]] T slope(T) const noexcept
            {
                return T(1);
            }
        };

        /** @brief Scales a value that is not above zero. */
        struct LeakyReLUActivation
        {
            /** @brief Tells that slope() reads its argument. */
            static constexpr bool K_READS_INPUT = true;

            float below = 0.0f; /**< The slope of a value that is not above zero. */

            /** @brief Returns @p x, scaled when it is not above zero. */
            template<typename T>
            [[nodiscard]] T value(T x) const noexcept
            {
                return x * slope(x);
            }

            /** @brief Returns the derivative at @p x. */
            template<typename T>
            [[nodiscard]] T slope(T x) const noexcept
            {
                return SushiBLAS::Dispatch::greater_than_zero(x) ? T(1) : static_cast<T>(below);
            }
        };

        /** @brief Computes `x / (1 + exp(-x))`. */
        struct SiLUActivation
        {
            /** @brief Tells that slope() reads its argument. */
            static constexpr bool K_READS_INPUT = true;

            /** @brief Returns the SiLU of @p x. */
            template<typename T>
            [[nodiscard]] T value(T x) const noexcept
            {
                return x / (T(1) + SushiBLAS::Dispatch::safe_exp(-x));
            }

            /** @brief Returns the derivative at @p x. */
            template<typename T>
            [[nodiscard]] T slope(T x) const noexcept
            {
                const T sigmoid = T(1) / (T(1) + SushiBLAS::Dispatch::safe_exp(-x));
                return sigmoid + x * sigmoid * (T(1) - sigmoid);
            }
        };

        /** @brief Computes `x * tanh(ln(1 + exp(x)))`. */
        struct MishActivation
        {
            /** @brief Tells that slope() reads its argument. */
            static constexpr bool K_READS_INPUT = true;

            /** @brief Returns the Mish of @p x. */
            template<typename T>
            [[nodiscard]] T value(T x) const noexcept
            {
                return SushiBLAS::Math::mish(x);
            }

            /** @brief Returns the derivative at @p x. */
            template<typename T>
            [[nodiscard]] T slope(T x) const noexcept
            {
                return SushiBLAS::Math::mish_slope(x);
            }
        };

        /** @brief Calls @p arm with the type above that computes @p activation. */
        template<typename Arm>
        void with_activation(const SushiBLAS::Spatial::ConvolutionActivation& activation,
                             const Arm& arm)
        {
            switch (activation.kind)
            {
                case SushiBLAS::Spatial::ActivationKind::Identity:
                    return arm(NoActivation{});
                case SushiBLAS::Spatial::ActivationKind::LeakyReLU:
                    return arm(LeakyReLUActivation{activation.slope});
                case SushiBLAS::Spatial::ActivationKind::SiLU:
                    return arm(SiLUActivation{});
                case SushiBLAS::Spatial::ActivationKind::Mish:
                    return arm(MishActivation{});
            }
        }
    } // namespace DeviceKernels
} // namespace SushiAI
