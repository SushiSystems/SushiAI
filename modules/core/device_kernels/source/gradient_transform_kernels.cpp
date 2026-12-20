/**************************************************************************/
/* gradient_transform_kernels.cpp                                         */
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
 * @file gradient_transform_kernels.cpp
 * @brief Implements the SYCL kernel launchers of the gradient transforms for sushiai_device.
 * @author Mustafa Garip
 */

#include <SushiAI/device_kernels/optim_kernels.hpp>

#include <cmath>
#include <cstddef>
#include <type_traits>

#include <SushiRuntime/core/determinism.hpp>

#include <SushiBLAS/arithmetic/device_math.hpp>
#include <SushiBLAS/arithmetic/safe_math.hpp>
#include <SushiBLAS/elementwise/dispatch.hpp>
#include <SushiBLAS/engine/operation_options.hpp>
#include <SushiBLAS/functor_map/read_binding.hpp>
#include <SushiBLAS/functor_map/scalar_binding.hpp>
#include <SushiBLAS/functor_map/update_binding.hpp>
#include <SushiBLAS/functor_map/write_binding.hpp>
#include <SushiBLAS/index/index_ops.hpp>

namespace SushiAI
{
    namespace DeviceKernels
    {
        namespace
        {
            /** @brief Indexes the threshold a block clip reads. */
            constexpr std::size_t K_THRESHOLD = 0;

            /** @brief Indexes 1 / the gradient loss scale a block clip reads. */
            constexpr std::size_t K_INVERSE_LOSS_SCALE = 1;

            /** @brief Folds the squares of one unit's elements into its Euclidean norm. */
            struct UnitNorm
            {
                std::size_t units; /**< @brief The extent of the unit axis. */
                std::size_t inner; /**< @brief The elements behind each index of the unit axis. */
                std::size_t outer; /**< @brief The indices ahead of the unit axis. */

                /** @brief Writes the norm of unit @p unit into norms[unit]. */
                template<typename T>
                void operator()(std::size_t unit, const T* values, T* norms) const
                {
                    T sum = T(0);
                    for (std::size_t block = 0; block < outer; ++block)
                    {
                        const std::size_t base = (block * units + unit) * inner;
                        for (std::size_t k = 0; k < inner; ++k)
                            sum = sum + values[base + k] * values[base + k];
                    }

                    norms[unit] = SushiBLAS::Dispatch::safe_sqrt(sum);
                }
            };

            /** @brief Folds one unit's elements into their mean. */
            struct UnitMean
            {
                std::size_t units; /**< @brief The extent of the unit axis. */
                std::size_t inner; /**< @brief The elements behind each index of the unit axis. */
                std::size_t outer; /**< @brief The indices ahead of the unit axis. */

                /** @brief Writes the mean of unit @p unit into means[unit]. */
                template<typename T>
                void operator()(std::size_t unit, const T* values, T* means, T inverse_fan) const
                {
                    T sum = T(0);
                    for (std::size_t block = 0; block < outer; ++block)
                    {
                        const std::size_t base = (block * units + unit) * inner;
                        for (std::size_t k = 0; k < inner; ++k)
                            sum = sum + values[base + k];
                    }

                    means[unit] = sum * inverse_fan;
                }
            };

            /** @brief Scales one gradient element by the clip of its unit. */
            struct UnitClip
            {
                std::size_t units;    /**< @brief The extent of the unit axis. */
                std::size_t inner;    /**< @brief The elements behind each index of that axis. */
                const float* scalars; /**< @brief The UnitClipScalar tuple, in device memory. */

                /** @brief Scales gradient[i] when its unit's norm is over its parameter's share. */
                template<typename T>
                void operator()(std::size_t i, const T* gradient_norms, const T* parameter_norms,
                                T* gradient) const
                {
                    const std::size_t unit = (i / inner) % units;
                    const T floor = static_cast<T>(scalars[UnitClipScalar::K_FLOOR]);
                    const T weight = parameter_norms[unit] > floor ? parameter_norms[unit] : floor;
                    const T limit = static_cast<T>(scalars[UnitClipScalar::K_CLIPPING]) * weight;
                    const T norm = gradient_norms[unit]
                                 * static_cast<T>(scalars[UnitClipScalar::K_INVERSE_LOSS_SCALE]);
                    if (norm > limit)
                        gradient[i] = gradient[i] * (limit / norm);
                }
            };

            /** @brief Takes the mean of its unit off one gradient element. */
            struct UnitCentre
            {
                std::size_t units; /**< @brief The extent of the unit axis. */
                std::size_t inner; /**< @brief The elements behind each index of that axis. */

                /** @brief Writes gradient[i] less the mean of its unit. */
                template<typename T>
                void operator()(std::size_t i, const T* means, T* gradient) const
                {
                    gradient[i] = gradient[i] - means[(i / inner) % units];
                }
            };

            /** @brief Returns how many indices lie ahead of a unit axis of @p units by @p inner. */
            std::size_t outer_of(const SushiBLAS::Tensor& values, std::size_t units,
                                 std::size_t inner)
            {
                return static_cast<std::size_t>(values.num_elements) / (units * inner);
            }
        } // namespace

        void record_gradient_zero(SushiBLAS::TaskRecorder& recorder,
                                  SushiBLAS::Tensor& gradient,
                                  const char* task_name,
                                  SushiRuntime::OperationID op_id)
        {
            SushiBLAS::Dispatch::execute_unary_inplace(
                recorder, gradient, task_name, op_id,
                [](auto value)
                {
                    using T = std::decay_t<decltype(value)>;
                    return SushiBLAS::Math::isfinite(value) ? value : static_cast<T>(0);
                });
        }

        void record_gradient_clamp(SushiBLAS::TaskRecorder& recorder,
                                   SushiBLAS::Tensor& gradient,
                                   const float* bound,
                                   const char* task_name,
                                   SushiRuntime::OperationID op_id)
        {
            SushiBLAS::Dispatch::execute_unary_inplace(
                recorder, gradient, task_name, op_id,
                [bound](auto value)
                {
                    using T = std::decay_t<decltype(value)>;
                    const T limit = static_cast<T>(bound[0]);
                    if (value > limit) return limit;
                    if (value < -limit) return static_cast<T>(-limit);
                    return value;
                });
        }

        void record_gradient_block_rms(SushiBLAS::TaskRecorder& recorder,
                                       SushiBLAS::Tensor& gradient,
                                       const SushiBLAS::Tensor& norm,
                                       const float* scalars,
                                       const char* task_name,
                                       SushiRuntime::OperationID op_id)
        {
            // The root of the element count turns the Euclidean norm into a root mean square.
            const double elements = static_cast<double>(gradient.num_elements);
            const double inverse_root = 1.0 / std::sqrt(elements > 0.0 ? elements : 1.0);

            SushiBLAS::Dispatch::execute_unary_inplace(
                recorder, gradient, task_name, op_id,
                SushiBLAS::Dispatch::bind_reads(
                    SushiBLAS::Dispatch::bind_scalars(
                        [scalars](auto value, auto norms, auto inverse_root_of_count)
                        {
                            using T = std::decay_t<decltype(value)>;
                            const T root_mean_square =
                                norms[0] * inverse_root_of_count
                                * static_cast<T>(scalars[K_INVERSE_LOSS_SCALE]);
                            const T threshold = static_cast<T>(scalars[K_THRESHOLD]);
                            return root_mean_square > threshold
                                       ? value * (threshold / root_mean_square)
                                       : value;
                        },
                        SushiBLAS::Dispatch::ElementScalar(inverse_root)),
                    SushiBLAS::Dispatch::read_as_element(norm)));
        }

        void record_unit_norms(SushiBLAS::TaskRecorder& recorder,
                               const SushiBLAS::Tensor& values,
                               SushiBLAS::Tensor& norms,
                               std::size_t units, std::size_t inner,
                               const char* task_name)
        {
            SushiBLAS::IndexOps index(recorder);
            index.for_each(
                units,
                SushiBLAS::Dispatch::bind_writes(
                    SushiBLAS::Dispatch::bind_reads(
                        UnitNorm{units, inner, outer_of(values, units, inner)},
                        SushiBLAS::Dispatch::read_as_element(values)),
                    SushiBLAS::Dispatch::write_as_element(norms)),
                SushiBLAS::OperationOptions{task_name, SushiRuntime::Determinism::Bitwise});
        }

        void record_unit_means(SushiBLAS::TaskRecorder& recorder,
                               const SushiBLAS::Tensor& values,
                               SushiBLAS::Tensor& means,
                               std::size_t units, std::size_t inner,
                               const char* task_name)
        {
            const std::size_t outer = outer_of(values, units, inner);
            const double fan = static_cast<double>(outer * inner);

            SushiBLAS::IndexOps index(recorder);
            index.for_each(
                units,
                SushiBLAS::Dispatch::bind_writes(
                    SushiBLAS::Dispatch::bind_reads(
                        SushiBLAS::Dispatch::bind_scalars(
                            UnitMean{units, inner, outer},
                            SushiBLAS::Dispatch::ElementScalar(1.0 / fan)),
                        SushiBLAS::Dispatch::read_as_element(values)),
                    SushiBLAS::Dispatch::write_as_element(means)),
                SushiBLAS::OperationOptions{task_name, SushiRuntime::Determinism::Bitwise});
        }

        void record_unit_clip(SushiBLAS::TaskRecorder& recorder,
                              SushiBLAS::Tensor& gradient,
                              const SushiBLAS::Tensor& gradient_norms,
                              const SushiBLAS::Tensor& parameter_norms,
                              std::size_t units, std::size_t inner,
                              const float* scalars,
                              const char* task_name)
        {
            SushiBLAS::IndexOps index(recorder);
            index.for_each(
                static_cast<std::size_t>(gradient.num_elements),
                SushiBLAS::Dispatch::bind_updates(
                    SushiBLAS::Dispatch::bind_reads(
                        UnitClip{units, inner, scalars},
                        SushiBLAS::Dispatch::read_as_element(gradient_norms),
                        SushiBLAS::Dispatch::read_as_element(parameter_norms)),
                    SushiBLAS::Dispatch::update_as_element(gradient)),
                SushiBLAS::OperationOptions{task_name, SushiRuntime::Determinism::Bitwise});
        }

        void record_unit_centre(SushiBLAS::TaskRecorder& recorder,
                                SushiBLAS::Tensor& gradient,
                                const SushiBLAS::Tensor& means,
                                std::size_t units, std::size_t inner,
                                const char* task_name)
        {
            SushiBLAS::IndexOps index(recorder);
            index.for_each(
                static_cast<std::size_t>(gradient.num_elements),
                SushiBLAS::Dispatch::bind_updates(
                    SushiBLAS::Dispatch::bind_reads(
                        UnitCentre{units, inner},
                        SushiBLAS::Dispatch::read_as_element(means)),
                    SushiBLAS::Dispatch::update_as_element(gradient)),
                SushiBLAS::OperationOptions{task_name, SushiRuntime::Determinism::Bitwise});
        }
    } // namespace DeviceKernels
} // namespace SushiAI
