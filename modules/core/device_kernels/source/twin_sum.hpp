/**************************************************************************/
/* twin_sum.hpp                                                           */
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
 * @file twin_sum.hpp
 * @brief Declares TwinSum, two sums taken in one pass with twice the digits of their type.
 * @author Mustafa Garip
 */

#pragma once

#include <sycl/sycl.hpp>

namespace SushiAI
{
    namespace DeviceKernels
    {
        /** @brief Holds a number as a rounded value and what the rounding lost. */
        template<typename T>
        struct DoubleWord
        {
            T high = T(0); /**< The rounded value. */
            T low = T(0);  /**< What high lacks. */
        };

        /** @brief Returns `a + b` without an error. */
        template<typename T>
        [[nodiscard]] DoubleWord<T> exact_sum(T a, T b) noexcept
        {
            const T sum = a + b;
            const T other = sum - a;
            return DoubleWord<T>{sum, (a - (sum - other)) + (b - other)};
        }

        /** @brief Returns `a * b` without an error, save for an underflow. */
        template<typename T>
        [[nodiscard]] DoubleWord<T> exact_product(T a, T b) noexcept
        {
            const T product = a * b;
            return DoubleWord<T>{product, sycl::fma(a, b, -product)};
        }

        /** @brief Returns `a + b`, its high part rounded to the nearest value of T. */
        template<typename T>
        [[nodiscard]] DoubleWord<T> add(DoubleWord<T> a, DoubleWord<T> b) noexcept
        {
            const DoubleWord<T> sum = exact_sum(a.high, b.high);
            return exact_sum(sum.high, sum.low + (a.low + b.low));
        }

        /** @brief Returns `a * b`, its high part rounded to the nearest value of T. */
        template<typename T>
        [[nodiscard]] DoubleWord<T> multiply(DoubleWord<T> a, DoubleWord<T> b) noexcept
        {
            const DoubleWord<T> product = exact_product(a.high, b.high);
            return exact_sum(product.high, product.low + (a.high * b.low + a.low * b.high));
        }

        /** @brief Holds one term, or one total, of each of two sums. */
        template<typename T>
        struct Twin
        {
            DoubleWord<T> first;  /**< The first sum. */
            DoubleWord<T> second; /**< The second sum. */
        };

        /**
         * @brief Accumulates two sums, the accumulator SushiBLAS's axis folds run in.
         * @tparam W A Twin.
         */
        template<typename W>
        class TwinSum
        {
            public:
                /** @brief Returns the total of no terms. */
                [[nodiscard]] static W identity() noexcept
                {
                    return W{};
                }

                /** @brief Returns the total of the terms of @p a and those of @p b. */
                [[nodiscard]] static W combine(W a, W b) noexcept
                {
                    return W{add(a.first, b.first), add(a.second, b.second)};
                }

                /** @brief Adds one term to each sum. */
                void accumulate(W term) noexcept
                {
                    accumulate(total_.first, term.first);
                    accumulate(total_.second, term.second);
                }

                /** @brief Returns both totals. */
                [[nodiscard]] W value() const noexcept
                {
                    return W{exact_sum(total_.first.high, total_.first.low),
                             exact_sum(total_.second.high, total_.second.low)};
                }

            private:
                /** @brief Adds @p term to @p sum, whose low part gathers every error. */
                template<typename T>
                static void accumulate(DoubleWord<T>& sum, DoubleWord<T> term) noexcept
                {
                    const DoubleWord<T> next = exact_sum(sum.high, term.high);
                    sum.high = next.high;
                    sum.low += next.low + term.low;
                }

                /// @brief The totals so far.
                W total_{};
        };
    } // namespace DeviceKernels
} // namespace SushiAI
