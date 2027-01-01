/**************************************************************************/
/* host_readback.hpp                                                      */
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
 * @file host_readback.hpp
 * @brief Declares HostReadback for reusable host copies of device output tensors.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiRuntime/core/span.hpp>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>

namespace SushiAI
{
    class ExecutionBackend;
}

namespace SushiAI::Vision::Inference
{
    /** @brief Holds a host copy of each output it binds; refresh() copies them. */
    class HostReadback final
    {
        public:
            /** @brief Copies each output on its own into pageable memory. */
            HostReadback() noexcept = default;

            /**
             * @brief Copies every output in one recording into memory the device writes itself.
             * @param backend Records the copies and allocates the memory; it outlives this object.
             */
            explicit HostReadback(ExecutionBackend& backend) noexcept;

            /**
             * @brief Binds a float32 @p tensor, which must outlive this object.
             * @return A view of its host copy, stable across subsequent binds and for this object's
             *         lifetime, or InvalidDescription for another element type.
             */
            [[nodiscard]] Result<SushiRuntime::span<const float>> bind(
                const SushiBLAS::Tensor& tensor) noexcept;

            /** @brief Binds an INT64 @p tensor as bind() does a float32 one. */
            [[nodiscard]] Result<SushiRuntime::span<const std::int64_t>> bind_indices(
                const SushiBLAS::Tensor& tensor) noexcept;

            /**
             * @brief Copies every bound tensor into its host copy.
             * @return Success, or the failure of the first copy that fails.
             */
            [[nodiscard]] Status refresh() const noexcept;

            /** @brief Releases every bound entry. */
            void clear() noexcept;

        private:
            /** @brief Pairs a bound tensor with its host copy. */
            struct Entry
            {
                const SushiBLAS::Tensor* tensor = nullptr; /**< The output; not owned. */
                mutable std::vector<std::byte> values;     /**< Its copy without a backend. */
                mutable SushiBLAS::Tensor pinned;          /**< Its copy with a backend. */
            };

            /** @brief Binds @p tensor and returns where its host copy starts. */
            [[nodiscard]] Result<const void*> bind_bytes(const SushiBLAS::Tensor& tensor);

            /// @brief Records the copies; null copies each output on its own.
            ExecutionBackend* backend_ = nullptr;

            /// @brief Holds the bound outputs in bind order; heap entries keep spans stable.
            std::vector<std::unique_ptr<Entry>> entries_;
    };

} // namespace SushiAI::Vision::Inference
