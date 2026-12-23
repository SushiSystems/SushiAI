/**************************************************************************/
/* batch_transform.hpp                                                    */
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
 * @file batch_transform.hpp
 * @brief Declares a transform over whole collated batches.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/data/dataset.hpp>
#include <SushiAI/data/input.hpp>
#include <SushiAI/data/target.hpp>

namespace SushiAI
{
    namespace Data
    {
        /** @brief States which batch of which run a transform draws for. */
        struct BatchDraw
        {
            std::uint64_t seed = 0;     /**< Seed of the dataset. */
            std::int64_t epoch = 0;     /**< Epoch being read. */
            std::int64_t epochs = 0;    /**< Epochs of the run; 0 when not told. */
            std::size_t batch_index = 0; /**< Index of the batch within its epoch. */
        };

        /**
         * @brief Rewrites a whole collated batch, drawing from its BatchDraw alone.
         *
         * A transform holds no state between calls, so one object serves every loader thread
         * and a batch is the same however many threads read the epoch.
         */
        class BatchTransform
        {
            public:
                virtual ~BatchTransform() = default;

                /**
                 * @brief Returns the targets a batch holds after apply().
                 * @param input One sample's shape and element type before and after.
                 * @param targets The targets a batch holds before.
                 * @return The targets, InvalidDescription for one this transform cannot
                 *         rewrite, or Incompatible for inputs it cannot.
                 */
                [[nodiscard]] virtual Result<std::vector<TargetDescription>> describe(
                    const InputDescription& input,
                    const std::vector<TargetDescription>& targets) const noexcept = 0;

                /**
                 * @brief Writes the rewritten @p source into @p batch.
                 * @pre @p batch holds tensors of the layout describe() states, sharing no
                 *      memory with @p source.
                 */
                [[nodiscard]] virtual Status apply(const Batch& source, const BatchDraw& draw,
                                                   Batch& batch) const noexcept = 0;

                /** @brief Returns the name a training file gives this transform. */
                [[nodiscard]] virtual std::string_view name() const noexcept = 0;
        };
    } // namespace Data
} // namespace SushiAI
