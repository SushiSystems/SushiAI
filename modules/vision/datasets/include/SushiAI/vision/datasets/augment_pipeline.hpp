/**************************************************************************/
/* augment_pipeline.hpp                                                   */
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
 * @file augment_pipeline.hpp
 * @brief Declares the pipeline that runs a transform chain on each training sample.
 * @author Mustafa Garip
 */

#pragma once

#include <atomic>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <string_view>
#include <vector>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/vision/datasets/byte_source.hpp>
#include <SushiAI/vision/datasets/chain_recipe.hpp>
#include <SushiAI/vision/datasets/sample_pipeline.hpp>
#include <SushiAI/vision/imaging/image.hpp>

/** @brief Holds the readers of the on-disk layouts vision datasets are kept in. */
namespace SushiAI::Vision::Datasets
{
    /** @brief Names the pipeline of the reference training transforms, in a data section. */
    inline constexpr std::string_view K_PIPELINE_DEFAULT = "default";

    /** @brief Holds what the caller chooses about the training transforms. */
    struct AugmentOptions
    {
        /** @brief Holds the input's height and width, each in [1, K_MAX_MOSAIC_IMAGE_SIZE]. */
        Imaging::ImageSize image_size{640, 640};

        /** @brief Holds the seed every sample's draws derive from, with its epoch and index. */
        std::uint64_t seed = 0;

        /** @brief Counts the first epochs that compose mosaics, for the default recipe. */
        std::int32_t mosaic_epochs = std::numeric_limits<std::int32_t>::max();

        /**
         * @brief Serves the files of the samples and of their partners; null reads the file
         *        system.
         * @pre The source, when given, outlives the pipeline.
         */
        const ByteSource* source = nullptr;

        /** @brief False leaves FittedSample::mask empty and opens no mask file. */
        bool decode_masks = true;

        /** @brief Builds the stages; null is the default recipe with mosaic_epochs. */
        std::shared_ptr<const ChainRecipe> recipe;
    };

    /**
     * @brief Loads each sample, runs a transform chain on it and fits it to the input size.
     *
     * A sample's draws come from Imaging::make_sample_random(seed, epoch, sample index) and
     * its partners from Imaging::DatasetPartners, so its result does not depend on the batch
     * it is in or on the thread that makes it. A mask takes the geometry of its image. Each
     * concurrent produce() call takes its own chain and buffers from a pool.
     */
    class AugmentPipeline final : public SamplePipeline
    {
        public:
            /**
             * @brief Builds the pipeline of one training size and one seed.
             * @return The pipeline, never null; InvalidDescription for a size or an epoch
             *         count outside its bounds, for mosaic_epochs beside a recipe, and for
             *         what the recipe refuses.
             */
            [[nodiscard]] static Result<std::unique_ptr<AugmentPipeline>> make(
                const AugmentOptions& options) noexcept;

            /** @brief Frees the pool; defined where the worker is complete. */
            ~AugmentPipeline() override;

            [[nodiscard]] std::string_view name() const noexcept override;

            /** @brief Keeps the run's length for stages that close near its end. */
            void begin_run(std::int64_t epochs) const noexcept override;

            [[nodiscard]] Status check_content(
                const Imaging::SampleContent& content) const noexcept override;

            /**
             * @brief Produces the three-channel training sample of each index.
             * @return What SamplePipeline::produce states; InvalidDescription for an epoch
             *         outside [0, the largest int32) and for a list of no sample.
             */
            [[nodiscard]] Status produce(const SampleList& list,
                                         SushiRuntime::span<const std::size_t> samples,
                                         std::int64_t epoch,
                                         SushiRuntime::span<FittedSample> fitted) const override;

            /** @brief Produces each copy with a draw keyed by the sample and the copy. */
            [[nodiscard]] Status produce_copies(
                const SampleList& list, SushiRuntime::span<const std::size_t> samples,
                SushiRuntime::span<const std::uint32_t> copies, std::int64_t epoch,
                SushiRuntime::span<FittedSample> fitted) const override;

        private:
            /** @brief Holds one chain and the buffers one thread works in. */
            struct Worker;

            /** @brief Holds a worker of the pool until it is destroyed. */
            class Lease;

            /** @brief Holds the settings make() checked. */
            AugmentPipeline(const AugmentOptions& options,
                            std::shared_ptr<const ChainRecipe> recipe) noexcept;

            /** @brief Builds a worker with a chain of the recipe. */
            [[nodiscard]] Result<std::unique_ptr<Worker>> make_worker() const noexcept;

            /// @brief Holds the output size.
            Imaging::ImageSize image_size_;

            /// @brief Holds the seed of every draw.
            std::uint64_t seed_;

            /// @brief Builds the chains.
            std::shared_ptr<const ChainRecipe> recipe_;

            /// @brief Points at the source the files are read through, never null.
            const ByteSource* source_;

            /// @brief Tells whether the mask of a sample that has one is made.
            bool decode_masks_;

            /// @brief Holds the epochs of the run; 0 while unknown.
            mutable std::atomic<std::int32_t> run_epochs_{0};

            /// @brief Guards idle_.
            mutable std::mutex mutex_;

            /// @brief Holds the workers no call uses.
            mutable std::vector<std::unique_ptr<Worker>> idle_;
    };
} // namespace SushiAI::Vision::Datasets
