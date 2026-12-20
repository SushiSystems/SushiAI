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
         * @brief A tiny float vector in pinned host memory, rewritten from the host per step.
         *
         * Non-copyable: the whole point of the object is the stability of the
         * one address its kernels captured, and a copy would suggest there can
         * be two.
         */
        class StepScalars final
        {
            public:
                /**
                 * @brief Allocates and zeroes the pinned host buffer for step scalars.
                 * @param engine Engine whose context owns the allocator.
                 * @param count Number of float scalars the buffer holds; must be positive.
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
                 * @brief The address a device kernel captures by value.
                 *
                 * Stable for the life of this object, which is what makes the
                 * capture legal across replays.
                 *
                 * @return A pointer to element 0 of the buffer.
                 */
                const float* device_pointer() const noexcept { return data_; }

                /**
                 * @brief Overwrites buffer contents from the host before replay.
                 * @pre @p values holds exactly count() elements; a mismatch stops the process.
                 */
                void write(SushiRuntime::span<const float> values) noexcept;

                /**
                 * @brief Overwrites @p values.size() scalars from @p offset on, before a replay.
                 * @pre @p offset + @p values.size() is at most count(); more stops the process.
                 */
                void write_at(std::size_t offset, SushiRuntime::span<const float> values) noexcept;

                /** @brief How many scalars the buffer holds. */
                std::size_t count() const noexcept { return count_; }

            private:
                /**
                 * @brief Takes ownership of an allocated buffer.
                 * @param buffer Tensor of @p count float elements, owned from here on.
                 * @param count Number of elements in @p buffer.
                 */
                StepScalars(SushiBLAS::Tensor buffer, std::size_t count) noexcept;

                /// @brief The tensor that owns the device storage.
                SushiBLAS::Tensor buffer_;

                /// @brief Element 0 of buffer_, cached so that device_pointer() is free.
                float* data_ = nullptr;

                /// @brief Number of elements in buffer_.
                std::size_t count_ = 0;
        };

    } // namespace Optim
} // namespace SushiAI
