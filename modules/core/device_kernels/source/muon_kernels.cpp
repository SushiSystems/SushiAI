/**************************************************************************/
/* muon_kernels.cpp                                                       */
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
 * @file muon_kernels.cpp
 * @brief Implements the SYCL kernel launchers of a Muon direction for sushiai_device.
 * @author Mustafa Garip
 */

#include <SushiAI/device_kernels/optim_kernels.hpp>

#include <array>
#include <cstddef>
#include <type_traits>
#include <SushiBLAS/elementwise/dispatch.hpp>
#include "update_reads.hpp"

namespace SushiAI
{
    namespace DeviceKernels
    {
        namespace
        {
            /** @brief Names the layout of the tuple the tasks read. */
            namespace Scalar = MuonScalar;

            /** @brief Moves one element's momentum and writes the direction it gives. */
            template<typename T>
            void apply_momentum(T staged, T& m, T& d, const float* s)
            {
                const T beta = static_cast<T>(s[Scalar::K_MOMENTUM]);
                const T fresh = static_cast<T>(s[Scalar::K_ONE_MINUS_MOMENTUM]) * staged;
                m = m * beta + fresh;
                if (static_cast<T>(s[Scalar::K_NESTEROV]) != static_cast<T>(0))
                    d = m * beta + fresh;
                else
                    d = m;
            }
        } // namespace

        void record_muon_momentum(SushiBLAS::TaskRecorder& recorder,
                                  SushiBLAS::Tensor& gradient,
                                  SushiBLAS::Tensor& momentum,
                                  SushiBLAS::Tensor& direction,
                                  const float* scalars,
                                  const SushiBLAS::Tensor* overflow,
                                  const SushiBLAS::Tensor* clip,
                                  const char* task_name,
                                  SushiRuntime::OperationID op_id)
        {
            const std::array<SushiBLAS::Tensor*, 3> operands{&gradient, &momentum, &direction};
            Detail::record_update(
                recorder, operands, clip, overflow, task_name, op_id,
                [scalars](auto& g, auto& m, auto& d, auto... reads)
                {
                    using T = std::decay_t<decltype(g)>;
                    if (Detail::step_overflowed<T>(reads...)) return;
                    const T staged = g * static_cast<T>(scalars[Scalar::K_INVERSE_LOSS_SCALE])
                                   * Detail::clip_factor<T>(reads...);
                    apply_momentum<T>(staged, m, d, scalars);
                });
        }

        void record_muon_normalise(SushiBLAS::TaskRecorder& recorder,
                                   SushiBLAS::Tensor& direction,
                                   const SushiBLAS::Tensor& norm,
                                   const float* scalars,
                                   const char* task_name,
                                   SushiRuntime::OperationID op_id)
        {
            namespace Dispatch = SushiBLAS::Dispatch;
            const std::array<SushiBLAS::Tensor*, 1> operands{&direction};
            Dispatch::execute_zip_inplace(
                recorder, operands, task_name, op_id,
                Dispatch::bind_reads(
                    [scalars](auto& d, const auto* length)
                    {
                        using T = std::decay_t<decltype(d)>;
                        d = d / (length[0] + static_cast<T>(scalars[Scalar::K_EPSILON]));
                    },
                    Dispatch::read_as_element(norm)));
        }

        void record_muon_apply(SushiBLAS::TaskRecorder& recorder,
                               SushiBLAS::Tensor& parameter,
                               SushiBLAS::Tensor& direction,
                               const float* scalars,
                               const SushiBLAS::Tensor* overflow,
                               const char* task_name,
                               SushiRuntime::OperationID op_id)
        {
            const std::array<SushiBLAS::Tensor*, 2> operands{&parameter, &direction};
            Detail::record_update(
                recorder, operands, nullptr, overflow, task_name, op_id,
                [scalars](auto& theta, auto& d, auto... reads)
                {
                    using T = std::decay_t<decltype(theta)>;
                    if (Detail::step_overflowed<T>(reads...)) return;
                    theta = theta * static_cast<T>(scalars[Scalar::K_DECAY_FACTOR])
                          + static_cast<T>(scalars[Scalar::K_NEG_RATE]) * d;
                });
        }
    } // namespace DeviceKernels
} // namespace SushiAI
