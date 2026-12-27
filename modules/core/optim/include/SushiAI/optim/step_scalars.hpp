/**************************************************************************/
/* step_scalars.hpp                                                       */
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
 * @file step_scalars.hpp
 * @brief Declares the pinned host scalar buffer that optimizer kernels read.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>

namespace SushiAI
{
    namespace Optim
    {
        /**
         * @brief Checks that a write of @p given values fits a buffer of @p held slots.
         * @return Success, or InvalidDescription naming both counts when they differ;
         *         StepScalars::write() stops the process on it.
         */
        [[nodiscard]] Status check_scalar_write(std::size_t held, std::size_t given) noexcept;

        /**
         * @brief Checks that @p given values written from @p offset fit a buffer of @p held slots.
         * @return Success, or InvalidDescription naming the three numbers when the write runs
         *         past the buffer; StepScalars::write_at() stops the process on it.
         */
        [[nodiscard]] Status check_scalar_range(std::size_t held, std::size_t offset,
                                                std::size_t given) noexcept;

        /**
         * @class StepScalars
         * @brief A tiny vector in pinned host memory, rewritten from the host per step.
         *
         * Every scalar is held as it was given and rounded to float32, so an update reads its
         * own element type and a float32 one runs on a device without float64. The object is not
         * copyable, since its kernels captured the one address it has.
         */
        class StepScalars final
        {
            public:
                /**
                 * @brief Allocates and zeroes the pinned host buffer for step scalars.
                 * @param engine Engine whose context owns the allocator.
                 * @param count Number of scalars the buffer holds; must be positive.
                 * @return The buffer, or InvalidDescription for a zero count, or the failure
                 *         allocate_tensor returns.
                 */
                [[nodiscard]] static Result<StepScalars> make(SushiBLAS::Engine& engine,
                                                              std::size_t count) noexcept;

                StepScalars(const StepScalars&) = delete;
                StepScalars& operator=(const StepScalars&) = delete;
                StepScalars(StepScalars&&) noexcept = default;
                StepScalars& operator=(StepScalars&&) noexcept = default;
                ~StepScalars() = default;

                /**
                 * @brief Returns the address of the float32 scalars, which a kernel captures.
                 *
                 * Stable for the life of this object, which is what makes the
                 * capture legal across replays.
                 *
                 * @return A pointer to element 0 of the buffer.
                 */
                const float* device_pointer() const noexcept { return data_; }

                /**
                 * @brief The address of the float64 scalars, as stable as device_pointer().
                 * @return A pointer to element 0, for an update of float64 elements.
                 */
                const double* double_device_pointer() const noexcept { return doubles_; }

                /**
                 * @brief Overwrites buffer contents from the host before replay.
                 * @pre @p values holds exactly count() elements; a mismatch stops the process.
                 */
                void write(SushiRuntime::span<const double> values) noexcept;

                /**
                 * @brief Overwrites @p values.size() scalars from @p offset on, before a replay.
                 * @pre @p offset + @p values.size() is at most count(); more stops the process.
                 */
                void write_at(std::size_t offset, SushiRuntime::span<const double> values) noexcept;

                /** @brief How many scalars the buffer holds. */
                std::size_t count() const noexcept { return count_; }

            private:
                /**
                 * @brief Takes ownership of the two allocated buffers.
                 * @param buffer Tensor of @p count float32 elements, owned from here on.
                 * @param double_buffer Tensor of @p count float64 elements, owned from here on.
                 * @param count Number of elements in each.
                 */
                StepScalars(SushiBLAS::Tensor buffer, SushiBLAS::Tensor double_buffer,
                            std::size_t count) noexcept;

                /** @brief Writes @p value into both copies of slot @p index. */
                void set(std::size_t index, double value) noexcept;

                /// @brief The tensor that owns the float32 scalars.
                SushiBLAS::Tensor buffer_;

                /// @brief The tensor that owns the float64 scalars.
                SushiBLAS::Tensor double_buffer_;

                /// @brief Element 0 of buffer_, cached so that device_pointer() is free.
                float* data_ = nullptr;

                /// @brief Element 0 of double_buffer_.
                double* doubles_ = nullptr;

                /// @brief Number of elements in each buffer.
                std::size_t count_ = 0;
        };

    } // namespace Optim
} // namespace SushiAI
