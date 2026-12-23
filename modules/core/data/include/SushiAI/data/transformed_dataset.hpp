/**************************************************************************/
/* transformed_dataset.hpp                                                */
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
 * @file transformed_dataset.hpp
 * @brief Declares a dataset whose batches pass through a batch transform.
 * @author Mustafa Garip
 */

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string_view>
#include <vector>

#include <SushiBLAS/engine/engine.hpp>

#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/data/batch_transform.hpp>
#include <SushiAI/data/dataset.hpp>
#include <SushiAI/data/epoch.hpp>
#include <SushiAI/data/target.hpp>

namespace SushiAI
{
    namespace Data
    {
        /**
         * @brief Reads the inner batch and writes its transform into the caller's.
         *
         * read() may run on several threads at once, as a loader's workers do; each takes an
         * idle source batch of its own, so reads after the first allocate nothing.
         */
        class TransformedDataset final : public Dataset, public EpochAware
        {
            public:
                /**
                 * @brief Wraps @p inner.
                 * @param engine Allocates the published batches; it outlives the dataset.
                 * @param seed Seeds every draw of @p transform.
                 * @return The dataset, or what @p transform's describe() refuses.
                 */
                [[nodiscard]] static Result<std::unique_ptr<TransformedDataset>> make(
                    std::unique_ptr<Dataset> inner, std::unique_ptr<BatchTransform> transform,
                    SushiBLAS::Engine& engine, std::uint64_t seed) noexcept;

                int64_t batch_size() const noexcept override;
                Shape sample_shape() const override;
                DType sample_dtype() const noexcept override;
                const std::vector<TargetDescription>& targets() const noexcept override;
                std::size_t batch_count() const noexcept override;
                std::string_view name() const noexcept override;

                [[nodiscard]] Status read(std::size_t index, Batch& batch) const override;

                /** @brief Reads the whole batch, mixed as read() mixes it, and shares @p rows. */
                [[nodiscard]] Status read_rows(std::size_t index, RowRange rows,
                                               Batch& batch) const override;

                void begin_epoch(std::int64_t epoch) const noexcept override;

                void begin_run(std::int64_t epochs) const noexcept override;

            private:
                /** @brief Stores what make() built and checked. */
                TransformedDataset(std::unique_ptr<Dataset> inner,
                                   std::unique_ptr<BatchTransform> transform,
                                   std::vector<TargetDescription> targets,
                                   SushiBLAS::Engine& engine, std::uint64_t seed) noexcept;

                /// @brief Holds the dataset read.
                std::unique_ptr<Dataset> inner_;

                /// @brief Holds the rewrite of each batch.
                std::unique_ptr<BatchTransform> transform_;

                /// @brief Holds the published targets.
                std::vector<TargetDescription> targets_;

                /// @brief Holds the engine the published batches live on.
                SushiBLAS::Engine* engine_;

                /// @brief Holds the seed of the draws.
                std::uint64_t seed_;

                /// @brief Holds the epoch begin_epoch() last stated.
                mutable std::atomic<std::int64_t> epoch_{0};

                /// @brief Holds the run length begin_run() last stated; 0 before it.
                mutable std::atomic<std::int64_t> epochs_{0};

                /// @brief Guards idle_.
                mutable std::mutex mutex_;

                /// @brief Holds the source batches no read is using.
                mutable std::vector<std::unique_ptr<Batch>> idle_;
        };
    } // namespace Data
} // namespace SushiAI
