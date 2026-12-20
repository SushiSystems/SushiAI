/**************************************************************************/
/* scratch_arena.hpp                                                      */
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
 * @file scratch_arena.hpp
 * @brief Defines the one allocation a gradient transform carves its scratch tensors out of.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include <SushiBLAS/engine/engine.hpp>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiRuntime/core/sushi_ptr.hpp>

#include <SushiAI/allocation/allocation.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiAI/shape/shape.hpp>

namespace SushiAI
{
    namespace Optim
    {
        /** @brief Names one rank-1 tensor to carve out of an arena. */
        struct ScratchRequest
        {
            std::size_t elements; /**< @brief How many elements it holds; at least one. */
            DType dtype;          /**< @brief The type of its elements. */
        };

        /** @brief Holds one allocation and the tensors carved out of it, in request order. */
        struct ScratchArena
        {
            /** @brief Keeps the memory of every tensor. */
            SushiRuntime::sushi_ptr<SushiBLAS::Storage> storage;

            /** @brief Holds one tensor per request. */
            std::vector<SushiBLAS::Tensor> tensors;
        };

        /** @brief Returns the bytes @p request takes, padded so any element type follows it. */
        [[nodiscard]] inline std::size_t padded_bytes(const ScratchRequest& request) noexcept
        {
            constexpr std::size_t alignment = 8;
            const std::size_t bytes = request.elements * dtype_size(request.dtype);
            return (bytes + alignment - 1) / alignment * alignment;
        }

        /**
         * @brief Allocates one buffer and carves a tensor per request out of it.
         * @return The arena, one that holds nothing for no request, or the allocation's failure.
         */
        [[nodiscard]] inline Result<ScratchArena> carve_scratch(
            SushiBLAS::Engine& engine, const std::vector<ScratchRequest>& requests) noexcept
        {
            if (requests.empty())
                return ScratchArena{};

            std::size_t bytes = 0;
            for (const ScratchRequest& request : requests)
                bytes += padded_bytes(request);

            SA_TRY_ASSIGN(auto storage, allocate_arena(engine, bytes));

            return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate, [&]()
            {
                ScratchArena arena;
                arena.tensors.reserve(requests.size());

                std::size_t offset = 0;
                for (const ScratchRequest& request : requests)
                {
                    arena.tensors.push_back(
                        view_tensor(engine, storage, offset,
                                    Shape{static_cast<std::int64_t>(request.elements)},
                                    request.dtype));
                    offset += padded_bytes(request);
                }

                arena.storage = std::move(storage);
                return arena;
            });
        }
    } // namespace Optim
} // namespace SushiAI
