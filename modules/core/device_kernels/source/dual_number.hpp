/**************************************************************************/
/* dual_number.hpp                                                        */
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
 * @file dual_number.hpp
 * @brief Defines a number that carries its derivatives along the four sides of a box.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>

#include <sycl/sycl.hpp>

namespace SushiAI
{
    namespace DeviceKernels
    {
        namespace Detail
        {
            /** @brief Holds a value and its derivatives by four variables. */
            template<typename T>
            struct Dual
            {
                /// @brief The variables a value is differentiated by.
                static constexpr std::size_t K_VARIABLES = 4;

                T value = T(0);         /**< The value. */
                T slope[K_VARIABLES]{}; /**< Its derivative by each variable. */

                /** @brief Returns the number that stands for variable @p index at @p value. */
                [[nodiscard]] static Dual variable(T value, std::size_t index) noexcept
                {
                    Dual made;
                    made.value = value;
                    made.slope[index] = T(1);
                    return made;
                }
            };

            /** @brief Returns the value @p x stands for. */
            template<typename T>
            [[nodiscard]] T value_of(T x) noexcept
            {
                return x;
            }

            /** @brief Returns the value @p x stands for, without its derivatives. */
            template<typename T>
            [[nodiscard]] T value_of(const Dual<T>& x) noexcept
            {
                return x.value;
            }

            /** @brief Returns `f(a)` for an @p f of value @p value and derivative @p da. */
            template<typename T>
            [[nodiscard]] Dual<T> chain(T value, const Dual<T>& a, T da) noexcept
            {
                Dual<T> made;
                made.value = value;
                for (std::size_t i = 0; i < Dual<T>::K_VARIABLES; ++i)
                    made.slope[i] = da * a.slope[i];
                return made;
            }

            /** @brief Returns `f(a, b)` for an @p f of the partial derivatives @p da and @p db. */
            template<typename T>
            [[nodiscard]] Dual<T> chain(T value, const Dual<T>& a, T da, const Dual<T>& b,
                                        T db) noexcept
            {
                Dual<T> made;
                made.value = value;
                for (std::size_t i = 0; i < Dual<T>::K_VARIABLES; ++i)
                    made.slope[i] = da * a.slope[i] + db * b.slope[i];
                return made;
            }

            /** @brief Returns `a + b`. */
            template<typename T>
            [[nodiscard]] Dual<T> operator+(const Dual<T>& a, const Dual<T>& b) noexcept
            {
                return chain(a.value + b.value, a, T(1), b, T(1));
            }

            /** @brief Returns `a + b` for a constant @p b. */
            template<typename T>
            [[nodiscard]] Dual<T> operator+(const Dual<T>& a, T b) noexcept
            {
                return chain(a.value + b, a, T(1));
            }

            /** @brief Returns `a - b`. */
            template<typename T>
            [[nodiscard]] Dual<T> operator-(const Dual<T>& a, const Dual<T>& b) noexcept
            {
                return chain(a.value - b.value, a, T(1), b, T(-1));
            }

            /** @brief Returns `a - b` for a constant @p b. */
            template<typename T>
            [[nodiscard]] Dual<T> operator-(const Dual<T>& a, T b) noexcept
            {
                return chain(a.value - b, a, T(1));
            }

            /** @brief Returns `a * b`. */
            template<typename T>
            [[nodiscard]] Dual<T> operator*(const Dual<T>& a, const Dual<T>& b) noexcept
            {
                return chain(a.value * b.value, a, b.value, b, a.value);
            }

            /** @brief Returns `a * b` for a constant @p b. */
            template<typename T>
            [[nodiscard]] Dual<T> operator*(const Dual<T>& a, T b) noexcept
            {
                return chain(a.value * b, a, b);
            }

            /** @brief Returns `a / b`. */
            template<typename T>
            [[nodiscard]] Dual<T> operator/(const Dual<T>& a, const Dual<T>& b) noexcept
            {
                const T inverse = T(1) / b.value;
                const T quotient = a.value * inverse;
                return chain(quotient, a, inverse, b, -quotient * inverse);
            }

            /** @brief Returns the smaller of @p a and the constant @p b, @p a at a tie. */
            template<typename N, typename T>
            [[nodiscard]] N smaller(const N& a, T b) noexcept
            {
                N made{};
                return value_of(a) <= b ? a : made + b;
            }

            /** @brief Returns the larger of @p a and the constant @p b, @p a at a tie. */
            template<typename N, typename T>
            [[nodiscard]] N larger(const N& a, T b) noexcept
            {
                N made{};
                return value_of(a) >= b ? a : made + b;
            }

            /** @brief Returns @p a, or a constant 0 unless it is above 0. */
            template<typename N>
            [[nodiscard]] N positive_part(const N& a) noexcept
            {
                return value_of(a) > 0 ? a : N{};
            }

            /** @brief Returns the arc tangent of @p x. */
            template<typename T>
            [[nodiscard]] T arc_tangent(T x) noexcept
            {
                return sycl::atan(x);
            }

            /** @brief Returns the arc tangent of @p x. */
            template<typename T>
            [[nodiscard]] Dual<T> arc_tangent(const Dual<T>& x) noexcept
            {
                return chain(T(sycl::atan(x.value)), x, T(1) / (T(1) + x.value * x.value));
            }
        } // namespace Detail
    } // namespace DeviceKernels
} // namespace SushiAI
