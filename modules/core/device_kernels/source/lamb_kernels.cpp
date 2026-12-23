/**************************************************************************/
/* lamb_kernels.cpp                                                       */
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
 * @file lamb_kernels.cpp
 * @brief Implements the SYCL kernel launchers of LAMB for sushiai_device.
 * @author Mustafa Garip
 */

#include <SushiAI/device_kernels/optim_kernels.hpp>

#include <array>
#include <type_traits>
#include <SushiBLAS/elementwise/dispatch.hpp>
#include "update_reads.hpp"

namespace SushiAI
{
    namespace DeviceKernels
    {
        namespace
        {
            /** @brief Names the layout of the tuple the kernels read. */
            namespace Scalar = LambScalar;
        } // namespace

        void record_lamb_direction(SushiBLAS::TaskRecorder& recorder,
                                   SushiBLAS::Tensor& parameter, SushiBLAS::Tensor& gradient,
                                   SushiBLAS::Tensor& momentum, SushiBLAS::Tensor& velocity,
                                   SushiBLAS::Tensor& direction, const float* scalars,
                                   const SushiBLAS::Tensor* overflow,
                                   const SushiBLAS::Tensor* clip, bool decays,
                                   const char* task_name, SushiRuntime::OperationID op_id)
        {
            const std::array<SushiBLAS::Tensor*, 5> operands{&parameter, &gradient, &momentum,
                                                             &velocity, &direction};
            Detail::record_update(
                recorder, operands, clip, overflow, task_name, op_id,
                [scalars, decays](auto& theta, auto& g, auto& m, auto& v, auto& d, auto... reads)
                {
                    using T = std::decay_t<decltype(theta)>;
                    if (Detail::step_overflowed<T>(reads...)) return;
                    const auto s = [scalars](std::size_t at)
                    { return static_cast<T>(scalars[at]); };
                    const T staged = g * s(Scalar::K_INVERSE_LOSS_SCALE)
                                   * Detail::clip_factor<T>(reads...);
                    m = m * s(Scalar::K_BETA1) + s(Scalar::K_ONE_MINUS_BETA1) * staged;
                    v = v * s(Scalar::K_BETA2)
                      + s(Scalar::K_ONE_MINUS_BETA2) * staged * staged;
                    const T root = SushiBLAS::Dispatch::safe_sqrt(v * s(Scalar::K_INVERSE_BC2));
                    d = m * s(Scalar::K_INVERSE_BC1) / (root + s(Scalar::K_EPSILON));
                    if (decays)
                        d = d + s(Scalar::K_WEIGHT_DECAY) * theta;
                });
        }

        void record_lamb_ratio(SushiBLAS::TaskRecorder& recorder, SushiBLAS::Tensor& ratio,
                               const SushiBLAS::Tensor& parameter_norm,
                               const SushiBLAS::Tensor& direction_norm, const float* scalars,
                               const char* task_name, SushiRuntime::OperationID op_id)
        {
            namespace Dispatch = SushiBLAS::Dispatch;

            Dispatch::execute_unary_inplace(
                recorder, ratio, task_name, op_id,
                Dispatch::bind_reads(
                    [scalars](auto previous, auto weights, auto directions)
                    {
                        using T = std::decay_t<decltype(previous)>;
                        const T floor = static_cast<T>(scalars[Scalar::K_NORM_FLOOR]);
                        const T ceiling = static_cast<T>(scalars[Scalar::K_NORM_CEILING]);
                        T weight = weights[0] < floor ? floor : weights[0];
                        weight = weight > ceiling ? ceiling : weight;
                        const bool usable = weight > static_cast<T>(0) &&
                                            directions[0] > static_cast<T>(0);
                        return usable ? weight / directions[0] : static_cast<T>(1);
                    },
                    Dispatch::read_as_element(parameter_norm),
                    Dispatch::read_as_element(direction_norm)));
        }

        void record_lamb_apply(SushiBLAS::TaskRecorder& recorder, SushiBLAS::Tensor& parameter,
                               SushiBLAS::Tensor& direction, const float* scalars,
                               const SushiBLAS::Tensor* overflow, const SushiBLAS::Tensor* ratio,
                               const char* task_name, SushiRuntime::OperationID op_id)
        {
            const std::array<SushiBLAS::Tensor*, 2> operands{&parameter, &direction};
            // The ratio is read as record_update() reads a clip factor: one element, or 1.
            Detail::record_update(
                recorder, operands, ratio, overflow, task_name, op_id,
                [scalars](auto& theta, auto& d, auto... reads)
                {
                    using T = std::decay_t<decltype(theta)>;
                    if (Detail::step_overflowed<T>(reads...)) return;
                    theta = theta + static_cast<T>(scalars[Scalar::K_NEG_LEARNING_RATE])
                                  * Detail::clip_factor<T>(reads...) * d;
                });
        }
    } // namespace DeviceKernels
} // namespace SushiAI
