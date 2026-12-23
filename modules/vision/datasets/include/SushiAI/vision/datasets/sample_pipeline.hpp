/**************************************************************************/
/* sample_pipeline.hpp                                                    */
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
 * @file sample_pipeline.hpp
 * @brief Declares the interface that turns the samples of one batch into fitted samples.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/failure/status.hpp>
#include <SushiAI/vision/datasets/fitted_sample.hpp>
#include <SushiAI/vision/datasets/sample.hpp>

/** @brief Holds the readers of the on-disk layouts vision datasets are kept in. */
namespace SushiAI::Vision::Imaging
{
    struct SampleContent;
} // namespace SushiAI::Vision::Imaging

namespace SushiAI::Vision::Datasets
{
    /**
     * @brief Loads the samples of one batch and gives each the input size and its labels.
     *
     * No state an implementer keeps between calls changes what a sample holds, so threads may
     * call produce() at once, each with its own fitted samples.
     * @see modules/vision/datasets/README.md, section "Pipelines".
     */
    class SamplePipeline
    {
        public:
            /** @brief Destroys the pipeline through the interface. */
            virtual ~SamplePipeline() = default;

            /** @brief Returns the name of the pipeline, as a data section spells it. */
            [[nodiscard]] virtual std::string_view name() const noexcept = 0;

            /**
             * @brief Checks that the pipeline takes samples that carry @p content.
             * @return Success; else why its produce() refuses such a sample.
             */
            [[nodiscard]] virtual Status check_content(
                const Imaging::SampleContent& content) const noexcept = 0;

            /**
             * @brief Tells the pipeline how many epochs the run has; 0 when unknown.
             *
             * Stages that close near the end of a run need it; a pipeline without them
             * ignores it.
             */
            virtual void begin_run(std::int64_t epochs) const noexcept
            {
                (void)epochs;
            }

            /**
             * @brief Produces one fitted sample per index of @p samples.
             * @param samples Indices into the samples of @p list, one per row of the batch.
             * @param epoch Counted from 0; what a pipeline draws depends on it.
             * @param fitted One entry per index, each as its constructor left it.
             * @return The failure of a load or of a transform, opening with the file.
             */
            [[nodiscard]] virtual Status produce(const SampleList& list,
                                                 SushiRuntime::span<const std::size_t> samples,
                                                 std::int64_t epoch,
                                                 SushiRuntime::span<FittedSample> fitted)
                const = 0;

            /**
             * @brief Produces copy @p copies[row] of each sample, as a sampler that draws one
             *        sample several times in an epoch asks.
             *
             * A pipeline that draws at random draws each copy above 0 anew; one that does not
             * repeats the sample.
             * @return What produce() states.
             */
            [[nodiscard]] virtual Status produce_copies(
                const SampleList& list, SushiRuntime::span<const std::size_t> samples,
                SushiRuntime::span<const std::uint32_t> copies, std::int64_t epoch,
                SushiRuntime::span<FittedSample> fitted) const = 0;
    };
} // namespace SushiAI::Vision::Datasets
