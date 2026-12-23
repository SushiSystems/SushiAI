/**************************************************************************/
/* mixture_dataset.hpp                                                    */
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
 * @file mixture_dataset.hpp
 * @brief Declares a dataset that draws each batch from one of several sources.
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

#include <SushiAI/config/value.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/data/dataset.hpp>
#include <SushiAI/data/dataset_registry.hpp>
#include <SushiAI/data/epoch.hpp>
#include <SushiAI/data/target.hpp>

namespace SushiAI
{
    namespace Data
    {
        class DatasetRegistry;
        class WeightedSampler;

        /** @brief Names the data type of a mixture in a training file. */
        inline constexpr std::string_view K_MIXTURE_TYPE = "mixture";

        /**
         * @brief Draws each batch from one source, sources in proportion to their weights.
         *
         * Within an epoch a source's picks count up through its batches, so each source is
         * read in its own order. Sources must publish one batch size, shape and targets, apart
         * from "sample_weight". Batches are copied out of a source's own batch, so sources that
         * share their tensors stay unwritten.
         */
        class MixtureDataset final : public Dataset, public EpochAware
        {
            public:
                /**
                 * @brief Builds the mixture of @p batches batches an epoch.
                 * @param weights One weight per source, at least 0 and not all 0.
                 * @param loss_weights A "sample_weight" scale per source, or empty; the role is
                 *        published when this is not empty or a source publishes it.
                 * @param engine Allocates the copied batches; it outlives the dataset.
                 * @return It, or InvalidDescription for sources that differ or refused weights.
                 */
                [[nodiscard]] static Result<std::unique_ptr<MixtureDataset>> make(
                    std::vector<std::unique_ptr<Dataset>> sources,
                    const std::vector<double>& weights, const std::vector<double>& loss_weights,
                    std::size_t batches, SushiBLAS::Engine& engine, std::uint64_t seed) noexcept;

                ~MixtureDataset() override;

                int64_t batch_size() const noexcept override;
                Shape sample_shape() const override;
                DType sample_dtype() const noexcept override;
                const std::vector<TargetDescription>& targets() const noexcept override;
                std::size_t batch_count() const noexcept override;
                std::string_view name() const noexcept override { return K_MIXTURE_TYPE; }

                [[nodiscard]] Status read(std::size_t index, Batch& batch) const override;
                [[nodiscard]] Status read_rows(std::size_t index, RowRange rows,
                                               Batch& batch) const override;

                void begin_epoch(std::int64_t epoch) const noexcept override;
                void begin_run(std::int64_t epochs) const noexcept override;

            private:
                /** @brief Stores what make() built and checked. */
                MixtureDataset(std::vector<std::unique_ptr<Dataset>> sources,
                               std::unique_ptr<const WeightedSampler> order,
                               std::vector<TargetDescription> targets, std::vector<float> scales,
                               SushiBLAS::Engine& engine) noexcept;

                /// @brief Holds the sources.
                std::vector<std::unique_ptr<Dataset>> sources_;

                /// @brief Holds the targets every batch of the mixture carries.
                std::vector<TargetDescription> targets_;

                /// @brief Holds the "sample_weight" scale of each source; empty without the role.
                std::vector<float> scales_;

                /// @brief Maps each batch of an epoch to a source and its pick of it.
                std::unique_ptr<const WeightedSampler> order_;

                /// @brief Holds the engine the copied batches live on.
                SushiBLAS::Engine* engine_;

                /// @brief Holds the epoch begin_epoch() last stated.
                mutable std::atomic<std::int64_t> epoch_{0};

                /// @brief Guards idle_.
                mutable std::mutex mutex_;

                /// @brief Holds the source batches no read is using, per source.
                mutable std::vector<std::vector<std::unique_ptr<Batch>>> idle_;
        };

        /**
         * @brief Lists the section of each source of a mixture section, as it is built.
         * @return The sections with the shared keys filled in; InvalidDescription for a
         *         "sources" that does not list dataset sections.
         */
        [[nodiscard]] Result<std::vector<DatasetSource>> list_mixture_sources(
            const Config::Value& attributes, std::string_view context) noexcept;

        /**
         * @brief Builds the mixture a data section states.
         *
         * Its "sources" state data sections with optional "weight" and "sample_weight"; a
         * share is weight times batches to the power "alpha". "batches" sets the epoch. Other
         * keys default into the sources, except those that wrap the mixture as a whole.
         */
        [[nodiscard]] Result<std::unique_ptr<Dataset>> make_mixture(
            const DatasetRegistry& registry, SushiBLAS::Engine& engine,
            const Config::Value& attributes, std::string_view context) noexcept;
    } // namespace Data
} // namespace SushiAI
