/**************************************************************************/
/* quantize_kernels.cpp                                                   */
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
 * @file quantize_kernels.cpp
 * @brief Records the value, the clamp mask and the step gradient of a fake quantisation.
 * @author Mustafa Garip
 */

#include <SushiAI/device_kernels/graph_kernels.hpp>

#include <array>

#include <sycl/sycl.hpp>

#include <SushiBLAS/broadcast/dispatch.hpp>
#include <SushiBLAS/functor_map/scalar_binding.hpp>

namespace SushiAI
{
    namespace DeviceKernels
    {
        namespace
        {
            /** @brief Records `out = functor(x, scale, q_min, q_max, z)` per entry. */
            template<typename Functor>
            void record_grid(SushiBLAS::TaskRecorder& recorder, const SushiBLAS::Tensor& x,
                             const SushiBLAS::Tensor& scale, SushiBLAS::Tensor& out,
                             bool leading, const std::array<double, 3>& grid,
                             const char* task_name, SushiRuntime::OperationID op_id,
                             Functor functor)
            {
                const std::array<SushiBLAS::BroadcastOperand, 1> vectors{
                    {{&scale, leading ? SushiBLAS::BroadcastAxis::Leading
                                      : SushiBLAS::BroadcastAxis::Trailing}}};
                SushiBLAS::Dispatch::execute_broadcast(
                    recorder, x, vectors, out, task_name, op_id,
                    SushiBLAS::Dispatch::bind_scalars(
                        functor, SushiBLAS::Dispatch::ElementScalar(grid[0]),
                        SushiBLAS::Dispatch::ElementScalar(grid[1]),
                        SushiBLAS::Dispatch::ElementScalar(grid[2])),
                    {grid[0], grid[1], grid[2]});
            }
        } // namespace

        void record_fake_quantize(SushiBLAS::TaskRecorder& recorder,
                                  const SushiBLAS::Tensor& x,
                                  const SushiBLAS::Tensor& scale,
                                  SushiBLAS::Tensor& out,
                                  FakeQuantPart part,
                                  bool leading,
                                  const std::array<double, 3>& grid,
                                  const char* task_name,
                                  SushiRuntime::OperationID op_id)
        {
            // grid holds q_min, q_max and the zero point; rint rounds ties to even.
            switch (part)
            {
                case FakeQuantPart::Value:
                    record_grid(recorder, x, scale, out, leading, grid, task_name, op_id,
                                [](auto v, auto s, auto lo, auto hi, auto z)
                    {
                        const auto q = sycl::clamp(sycl::rint(v / s) + z, lo, hi);
                        return (q - z) * s;
                    });
                    break;
                case FakeQuantPart::Mask:
                    record_grid(recorder, x, scale, out, leading, grid, task_name, op_id,
                                [](auto v, auto s, auto lo, auto hi, auto z)
                    {
                        const auto q = sycl::rint(v / s) + z;
                        return q >= lo && q <= hi ? decltype(v)(1) : decltype(v)(0);
                    });
                    break;
                case FakeQuantPart::Step:
                    record_grid(recorder, x, scale, out, leading, grid, task_name, op_id,
                                [](auto v, auto s, auto lo, auto hi, auto z)
                    {
                        const auto ratio = v / s;
                        const auto rounded = sycl::rint(ratio);
                        if (rounded + z < lo)
                            return decltype(v)(lo - z);
                        if (rounded + z > hi)
                            return decltype(v)(hi - z);
                        return decltype(v)(rounded - ratio);
                    });
                    break;
            }
        }
    } // namespace DeviceKernels
} // namespace SushiAI
