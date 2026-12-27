/**************************************************************************/
/* step_scalars.cpp                                                       */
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
 * @file step_scalars.cpp
 * @brief Implements device-resident scalar buffer management for optimizer kernels.
 * @author Mustafa Garip
 */

#include <SushiAI/optim/step_scalars.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <SushiAI/allocation/allocation.hpp>
#include <SushiAI/failure/check.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/failure/status.hpp>

namespace SushiAI
{
    namespace Optim
    {
        Status check_scalar_write(std::size_t held, std::size_t given) noexcept
        {
            SA_FAIL_IF(given != held, StatusCode::InvalidDescription,
                       "This step-scalar buffer holds {} slots but {} values were written", held,
                       given);
            return Status();
        }

        Status check_scalar_range(std::size_t held, std::size_t offset, std::size_t given) noexcept
        {
            SA_FAIL_IF(offset > held || given > held - offset, StatusCode::InvalidDescription,
                       "This step-scalar buffer holds {} slots but {} values were written from "
                       "slot {}",
                       held, given, offset);
            return Status();
        }

        Result<StepScalars> StepScalars::make(SushiBLAS::Engine& engine, std::size_t count) noexcept
        {
            SA_FAIL_IF(count == 0, StatusCode::InvalidDescription,
                       "A step-scalar buffer needs at least one slot");

            SA_TRY_ASSIGN(SushiBLAS::Tensor buffer,
                          allocate_tensor(engine, Shape{static_cast<int64_t>(count)},
                                          DType::Float32, TensorAccess::Host));

            SA_TRY_ASSIGN(SushiBLAS::Tensor double_buffer,
                          allocate_tensor(engine, Shape{static_cast<int64_t>(count)},
                                          DType::Float64, TensorAccess::Host));

            // The buffers are pinned host memory the kernels read; the host zeroes them in place.
            std::fill_n(buffer.data_as<float>(), count, 0.0f);
            std::fill_n(double_buffer.data_as<double>(), count, 0.0);
            return StepScalars(std::move(buffer), std::move(double_buffer), count);
        }

        StepScalars::StepScalars(SushiBLAS::Tensor buffer, SushiBLAS::Tensor double_buffer,
                                 std::size_t count) noexcept
            : buffer_(std::move(buffer)), double_buffer_(std::move(double_buffer)),
              data_(buffer_.data_as<float>()), doubles_(double_buffer_.data_as<double>()),
              count_(count)
        {

        }

        void StepScalars::set(std::size_t index, double value) noexcept
        {
            data_[index] = static_cast<float>(value);
            doubles_[index] = value;
        }

        void StepScalars::write(SushiRuntime::span<const double> values) noexcept
        {
            const Status checked = check_scalar_write(count_, values.size());
            SA_FATAL_IF(!checked.is_ok(), "{}", checked.message());

            for (std::size_t i = 0; i < count_; ++i) set(i, values[i]);
        }

        void StepScalars::write_at(std::size_t offset,
                                   SushiRuntime::span<const double> values) noexcept
        {
            const Status checked = check_scalar_range(count_, offset, values.size());
            SA_FATAL_IF(!checked.is_ok(), "{}", checked.message());

            for (std::size_t i = 0; i < values.size(); ++i) set(offset + i, values[i]);
        }

    } // namespace Optim
} // namespace SushiAI
