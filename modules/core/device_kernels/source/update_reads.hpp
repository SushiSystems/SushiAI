/**************************************************************************/
/* update_reads.hpp                                                       */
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
 * @file update_reads.hpp
 * @brief Defines how a fused update declares and reads its clip factor and overflow count.
 * @author Mustafa Garip
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <SushiRuntime/core/operation_id.hpp>
#include <SushiBLAS/elementwise/dispatch.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/tensor/tensor.hpp>

namespace SushiAI
{
    namespace DeviceKernels
    {
        namespace Detail
        {
            /** @brief Reports no overflow, for an update that declares no read. */
            template<typename T>
            inline bool step_overflowed() noexcept
            {
                return false;
            }

            /** @brief Reports no overflow, for an update that reads the clip factor alone. */
            template<typename T>
            inline bool step_overflowed(const T*) noexcept
            {
                return false;
            }

            /** @brief Returns whether the step counted a non-finite gradient element. */
            template<typename T>
            inline bool step_overflowed(const std::int64_t* overflow) noexcept
            {
                return overflow[0] != 0;
            }

            /** @brief Returns whether the step counted one, for an update that reads both. */
            template<typename T>
            inline bool step_overflowed(const T*, const std::int64_t* overflow) noexcept
            {
                return overflow[0] != 0;
            }

            /** @brief Returns one, for an update that declares no read. */
            template<typename T>
            inline T clip_factor() noexcept
            {
                return static_cast<T>(1);
            }

            /** @brief Returns the factor the clip folded for this step. */
            template<typename T>
            inline T clip_factor(const T* clip) noexcept
            {
                return clip[0];
            }

            /** @brief Returns one, for an update that reads the overflow count alone. */
            template<typename T>
            inline T clip_factor(const std::int64_t*) noexcept
            {
                return static_cast<T>(1);
            }

            /** @brief Returns the factor the clip folded, for an update that reads both. */
            template<typename T>
            inline T clip_factor(const T* clip, const std::int64_t*) noexcept
            {
                return clip[0];
            }

            /**
             * @brief Records a fused in-place update that declares a read of each tensor given.
             * @param clip The one-element clip factor of the operands' element type, or null.
             * @param overflow The one-element int64 overflow count of the step, or null.
             * @param update Callable over one element of each operand, then the pointer of the
             *               clip factor and the pointer of the overflow count, each only when
             *               its tensor is given.
             */
            template<std::size_t N, typename Update>
            void record_update(SushiBLAS::TaskRecorder& recorder,
                               const std::array<SushiBLAS::Tensor*, N>& operands,
                               const SushiBLAS::Tensor* clip, const SushiBLAS::Tensor* overflow,
                               const char* task_name, SushiRuntime::OperationID op_id,
                               Update update)
            {
                namespace Dispatch = SushiBLAS::Dispatch;

                if (clip == nullptr && overflow == nullptr)
                    Dispatch::execute_zip_inplace(recorder, operands, task_name, op_id,
                                                  std::move(update));
                else if (overflow == nullptr)
                    Dispatch::execute_zip_inplace(
                        recorder, operands, task_name, op_id,
                        Dispatch::bind_reads(std::move(update),
                                             Dispatch::read_as_element(*clip)));
                else if (clip == nullptr)
                    Dispatch::execute_zip_inplace(
                        recorder, operands, task_name, op_id,
                        Dispatch::bind_reads(std::move(update),
                                             Dispatch::read_as<std::int64_t>(*overflow)));
                else
                    Dispatch::execute_zip_inplace(
                        recorder, operands, task_name, op_id,
                        Dispatch::bind_reads(std::move(update),
                                             Dispatch::read_as_element(*clip),
                                             Dispatch::read_as<std::int64_t>(*overflow)));
            }
        } // namespace Detail
    } // namespace DeviceKernels
} // namespace SushiAI
