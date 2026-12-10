/**************************************************************************/
/* arena.hpp                                                              */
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
 * @file arena.hpp
 * @brief Declares the ArenaSet class for managing planned memory arenas.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <vector>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiRuntime/core/sushi_ptr.hpp>
#include <SushiAI/allocation/allocation.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/graph/memory_plan.hpp>

namespace SushiAI
{
    namespace Graph
    {
        /**
         * @class ArenaSet
         * @brief Owns one Storage per arena in a plan and hands out views into them.
         */
        class ArenaSet
        {
            public:
                /**
                 * @brief Allocates every arena requested by @p plan, or borrows it.
                 * @param engine The engine whose context owns the allocator.
                 * @param plan The memory plan to realise.
                 * @param lender Lends each arena of the same lifetime that is large enough.
                 * @return The arena set, or the OutOfMemory failure of the first arena the
                 *         allocator refuses.
                 */
                [[nodiscard]] static Result<ArenaSet> make(SushiBLAS::Engine& engine,
                                                           MemoryPlan plan,
                                                           const ArenaSet* lender = nullptr) noexcept;

                /** @brief The plan these arenas realise. */
                const MemoryPlan& plan() const noexcept { return plan_; }

                /** @brief Whether @p id's bytes live in one of these arenas. */
                bool holds(ValueID id) const noexcept { return plan_.is_packed(id); }

                /**
                 * @brief Returns a tensor view of the slot reserved for @p id.
                 * @return A tensor sharing the arena storage at the planned offset.
                 * @pre @p id is packed into an arena, and its bytes fit the planned slot; a
                 *      violation stops the process.
                 */
                SushiBLAS::Tensor view(ValueID id, const Shape& shape, DType dtype) const noexcept;

                /** @brief Whether the plan placed the scratch buffer of @p node and @p slot. */
                bool holds_scratch(NodeID node, int slot) const noexcept
                {
                    return plan_.scratch_placement(node, slot) != nullptr;
                }

                /**
                 * @brief Returns a tensor view of the slot reserved for a node's scratch buffer.
                 * @return A tensor sharing the arena storage at the planned offset.
                 * @pre holds_scratch() is true for the pair, and the view needs exactly the
                 *      planned bytes; a violation stops the process.
                 */
                SushiBLAS::Tensor scratch_view(NodeID node, int slot, const Shape& shape,
                                               DType dtype) const noexcept;

                /** @brief How many arenas were allocated. */
                std::size_t arena_count() const noexcept { return storages_.size(); }

                /** @brief Total bytes across every arena. */
                std::size_t bytes() const noexcept { return plan_.arena_bytes(); }

                /** @brief Total bytes of the arenas this set allocated and did not borrow. */
                std::size_t owned_bytes() const noexcept { return owned_bytes_; }

            private:
                /** @brief One owning handle per arena, in the order of the plan's arenas. */
                using Storages = std::vector<SushiRuntime::sushi_ptr<SushiBLAS::Storage>>;

                /**
                 * @brief Takes the arenas that make() has allocated.
                 * @param engine The engine whose context owns the allocator.
                 * @param plan The memory plan the storages realise.
                 * @param storages One storage per arena of @p plan, in the plan's order.
                 * @param owned_bytes The bytes of the storages that were allocated for this set.
                 */
                ArenaSet(SushiBLAS::Engine& engine, MemoryPlan plan, Storages storages,
                         std::size_t owned_bytes) noexcept;

                /** @brief Returns the storage @p lender holds for @p arena, or null. */
                static SushiRuntime::sushi_ptr<SushiBLAS::Storage> borrow(const ArenaSet* lender,
                                                                          const Arena& arena);

                SushiBLAS::Engine* engine_;
                MemoryPlan plan_;
                Storages storages_;
                std::size_t owned_bytes_ = 0;
        };

    } // namespace Graph
} // namespace SushiAI
