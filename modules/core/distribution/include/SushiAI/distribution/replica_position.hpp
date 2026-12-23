/**************************************************************************/
/* replica_position.hpp                                                   */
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
 * @file replica_position.hpp
 * @brief Declares ReplicaPosition, what a replica node reads of its step from a pack.
 * @author Mustafa Garip
 * @see modules/core/distribution/README.md
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <SushiRuntime/distributed/buffer_view.hpp>
#include <SushiAI/failure/result.hpp>

namespace SushiAI
{
    namespace Distribution
    {
        /** @brief Holds the bytes of a position pack: four 64-bit words, little-endian. */
        inline constexpr std::size_t K_REPLICA_POSITION_BYTES = 4 * sizeof(std::uint64_t);

        /**
         * @brief Names the batch a replica node of a compiled step serves on one replay.
         *
         * A node's parameters are fixed when it is recorded, so a node replayed every step
         * reads its step, epoch, batch and run length from a position pack the master rewrites
         * before each replay. Every seeded draw of the replica follows from the position, so a replica
         * started at any step draws what an uninterrupted run draws there.
         */
        struct ReplicaPosition
        {
            /** @brief The epoch, counted from 0. */
            std::uint64_t epoch = 0;

            /** @brief The batch of the epoch, counted from 0. */
            std::uint64_t batch_index = 0;

            /** @brief The step of the run, counted from 0 across epochs. */
            std::uint64_t step = 0;

            /** @brief The epochs the run ends after, counted from its first; 0 when unknown. */
            std::uint64_t run_epochs = 0;

            /**
             * @brief Returns the run index of micro-batch @p micro_batch of a replica that runs
             *        @p micro_batches a step: step × micro_batches + micro_batch.
             * @pre @p micro_batch is below @p micro_batches.
             */
            [[nodiscard]] std::uint64_t draw_index(std::uint64_t micro_batches,
                                                   std::uint64_t micro_batch) const noexcept;

            /**
             * @brief Returns the position of the step counted @p step from the first, of a run
             *        of unknown length.
             * @pre @p batches_per_epoch is at least 1.
             */
            [[nodiscard]] static ReplicaPosition at_step(std::uint64_t step,
                                                         std::uint64_t batches_per_epoch) noexcept;

            /**
             * @brief Reads a position from the first K_REPLICA_POSITION_BYTES of @p view.
             * @return The position, or InvalidDescription for a view with no memory or one
             *         smaller than K_REPLICA_POSITION_BYTES.
             */
            [[nodiscard]] static Result<ReplicaPosition> read(
                const SushiRuntime::Distributed::BufferView& view) noexcept;
        };

    } // namespace Distribution
} // namespace SushiAI
