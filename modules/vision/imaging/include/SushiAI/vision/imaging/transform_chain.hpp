/**************************************************************************/
/* transform_chain.hpp                                                    */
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
 * @file transform_chain.hpp
 * @brief Declares the ordered, gated chain of transforms that makes one training sample.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <variant>
#include <vector>

#include <SushiAI/failure/status.hpp>
#include <SushiAI/vision/imaging/partner_transform.hpp>
#include <SushiAI/vision/imaging/pixel_transform.hpp>
#include <SushiAI/vision/imaging/sample_canvas.hpp>
#include <SushiAI/vision/imaging/spatial_transform.hpp>

namespace SushiAI::Vision::Imaging
{
    /** @brief Holds one transform of any of the three kinds. */
    using AnyTransform = std::variant<std::unique_ptr<PixelTransform>,
                                      std::unique_ptr<SpatialTransform>,
                                      std::unique_ptr<PartnerTransform>>;

    /** @brief Holds when a stage runs. */
    struct StageGate
    {
        /** @brief Holds the probability the stage runs, in [0, 1]. */
        float probability = 1.0f;

        /** @brief Holds the first epoch the stage runs in, not below 0. */
        std::int32_t start_epoch = 0;

        /** @brief Holds the first epoch the stage no longer runs in. */
        std::int32_t end_epoch = std::numeric_limits<std::int32_t>::max();

        /** @brief Counts the last epochs of the run without the stage; 0 closes none. */
        std::int32_t close_epochs = 0;
    };

    /** @brief Names how the stages of a chain draw their randomness. */
    enum class StreamPolicy : std::uint8_t
    {
        Shared,  /**< One generator per sample, consumed stage after stage. */
        PerStage /**< Stage k draws from make_sample_random(...).derive(k). */
    };

    /** @brief Names the sample a chain call makes, which seeds its draws. */
    struct SampleDraw
    {
        std::uint64_t seed = 0;      /**< The seed of the run. */
        std::int32_t epoch = 0;      /**< The zero-based epoch. */
        std::size_t index = 0;       /**< The sample, or its slot when an epoch repeats it. */
        std::int32_t run_epochs = 0; /**< The epochs of the run; 0 when unknown. */
    };

    /**
     * @brief Runs transforms in order, each behind its gate.
     *
     * A stage a gate skips makes no draw of its own. One chain serves one thread, because its
     * transforms keep scratch images.
     */
    class TransformChain final
    {
        public:
            /** @brief Constructs a chain of no stage. */
            explicit TransformChain(StreamPolicy streams) noexcept : streams_(streams)
            {

            }

            /**
             * @brief Appends a stage.
             * @return Success; InvalidDescription for a gate outside its ranges or a null
             *         transform.
             */
            [[nodiscard]] Status add(AnyTransform transform, const StageGate& gate = {}) noexcept;

            /** @brief Returns how many stages the chain holds. */
            [[nodiscard]] std::size_t size() const noexcept { return stages_.size(); }

            /** @brief Tells whether a stage needs a PartnerContext. */
            [[nodiscard]] bool needs_partners() const noexcept;

            /**
             * @brief Checks that every stage takes samples that carry @p content.
             * @return The first refusal of a stage.
             */
            [[nodiscard]] Status check_content(const SampleContent& content) const noexcept;

            /**
             * @brief Runs every stage whose gate is open on the canvas.
             * @param partners Where partner stages find partners; null without them.
             * @return Success; InvalidDescription for a partner stage without @p partners; the
             *         first failure of a stage.
             */
            [[nodiscard]] Status apply(SampleCanvas& canvas, const PartnerContext* partners,
                                       const SampleDraw& draw) noexcept;

        private:
            /** @brief Holds one transform and its gate. */
            struct Stage
            {
                AnyTransform transform; /**< The work. */
                StageGate gate;         /**< When it runs. */
            };

            /// @brief Holds how the stages draw.
            StreamPolicy streams_;

            /// @brief Holds the stages in the order they run.
            std::vector<Stage> stages_;
    };
} // namespace SushiAI::Vision::Imaging
