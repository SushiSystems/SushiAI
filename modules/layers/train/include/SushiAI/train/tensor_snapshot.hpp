/**************************************************************************/
/* tensor_snapshot.hpp                                                    */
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
 * @file tensor_snapshot.hpp
 * @brief Declares the host copy of a set of tensors that is written back over them.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <vector>

#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiRuntime/core/span.hpp>

#include <SushiAI/failure/result.hpp>

namespace SushiAI
{
    namespace Train
    {
        /**
         * @class TensorSnapshot
         * @brief Holds the elements some tensors had when it was taken and writes them back.
         */
        class TensorSnapshot final
        {
            public:
                /** @brief Builds a snapshot of no tensor. */
                TensorSnapshot() noexcept = default;

                /**
                 * @brief Copies every element of @p tensors to host memory and waits.
                 * @return The snapshot, what copy_to_host() refuses, or OutOfMemory when the
                 *         copy cannot be held.
                 */
                [[nodiscard]] static Result<TensorSnapshot> take(
                    SushiRuntime::span<const SushiBLAS::Tensor> tensors) noexcept;

                /**
                 * @brief Writes the copy back over the tensors it was taken from and waits.
                 * @return Success, or what copy_from_host() refuses.
                 */
                [[nodiscard]] Status restore() const noexcept;

                /** @brief Returns how many tensors the snapshot holds. */
                [[nodiscard]] std::size_t tensor_count() const noexcept { return held_.size(); }

                /** @brief Returns how many bytes of host memory the copy takes. */
                [[nodiscard]] std::size_t byte_count() const noexcept;

            private:
                /** @brief Pairs a tensor with the bytes it held. */
                struct Held
                {
                    SushiBLAS::Tensor tensor;     /**< Shares the storage of the original. */
                    std::vector<std::byte> bytes; /**< Every element, in storage order. */
                };

                std::vector<Held> held_; /**< One per tensor, in the order given. */
        };
    } // namespace Train
} // namespace SushiAI
