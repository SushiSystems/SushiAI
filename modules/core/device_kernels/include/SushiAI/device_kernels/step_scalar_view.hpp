/**************************************************************************/
/* step_scalar_view.hpp                                                   */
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
 * @file step_scalar_view.hpp
 * @brief Declares StepScalarView, the address an update kernel reads the scalars of a step from.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <type_traits>

namespace SushiAI
{
    namespace DeviceKernels
    {
        /**
         * @brief Points at the float32 and the float64 copy of a run of step scalars.
         *
         * A kernel captures it by value; it dereferences the copy of its element type alone, so a
         * float32 update runs on a device without float64.
         */
        class StepScalarView final
        {
            public:
                /** @brief Points at no scalar; at() must not be called. */
                StepScalarView() noexcept = default;

                /**
                 * @brief Points at @p single and @p precise, which hold the same scalars in the
                 *        same order.
                 */
                StepScalarView(const float* single, const double* precise) noexcept
                    : single_(single), precise_(precise)
                {

                }

                /**
                 * @brief Returns scalar @p index in element type T.
                 * @return The float64 copy for a double, and the float32 copy converted to T
                 *         for every other type.
                 */
                template<typename T>
                [[nodiscard]] T at(std::size_t index) const noexcept
                {
                    if constexpr (std::is_same_v<T, double>)
                        return precise_[index];
                    else
                        return static_cast<T>(single_[index]);
                }

            private:
                /// @brief The scalars rounded to float32.
                const float* single_ = nullptr;

                /// @brief The scalars as they were given.
                const double* precise_ = nullptr;
        };
    } // namespace DeviceKernels
} // namespace SushiAI
