/**************************************************************************/
/* tensor_snapshot.cpp                                                    */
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
 * @file tensor_snapshot.cpp
 * @brief Copies tensors to host memory and writes the copy back over them.
 * @author Mustafa Garip
 */

#include <SushiAI/train/tensor_snapshot.hpp>

#include <cstdint>
#include <utility>

#include <SushiAI/allocation/host_copy.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/seam/seam.hpp>

namespace SushiAI
{
    namespace Train
    {
        Result<TensorSnapshot> TensorSnapshot::take(
            SushiRuntime::span<const SushiBLAS::Tensor> tensors) noexcept
        {
            TensorSnapshot snapshot;

            SA_TRY(Detail::guard(Detail::SeamPhase::Allocate, [&]() -> Status
            {
                snapshot.held_.reserve(tensors.size());

                for (const SushiBLAS::Tensor& tensor : tensors)
                {
                    const std::size_t element = dtype_size(tensor.dtype);
                    const std::size_t elements =
                        tensor.num_elements > 0 ? static_cast<std::size_t>(tensor.num_elements)
                                                : 0;
                    Held held{tensor, std::vector<std::byte>(elements * element)};
                    SA_TRY(copy_to_host(tensor, 0, static_cast<std::int64_t>(elements), element,
                                        held.bytes.data()));
                    snapshot.held_.push_back(std::move(held));
                }

                return Status();
            }));

            return std::move(snapshot);
        }

        Status TensorSnapshot::restore() const noexcept
        {
            for (const Held& held : held_)
            {
                const std::size_t element = dtype_size(held.tensor.dtype);
                SA_TRY(copy_from_host(held.tensor, 0,
                                      static_cast<std::int64_t>(held.bytes.size() / element),
                                      element, held.bytes.data()));
            }

            return Status();
        }

        std::size_t TensorSnapshot::byte_count() const noexcept
        {
            std::size_t bytes = 0;

            for (const Held& held : held_)
                bytes += held.bytes.size();

            return bytes;
        }
    } // namespace Train
} // namespace SushiAI
