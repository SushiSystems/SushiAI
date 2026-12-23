/**************************************************************************/
/* gradient_accumulator.hpp                                               */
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
 * @file gradient_accumulator.hpp
 * @brief Declares GradientAccumulator, which sums gradients over replays for one update.
 * @author Mustafa Garip
 * @see modules/core/optim/README.md
 */

#pragma once

#include <cstddef>
#include <memory>
#include <vector>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/graph/step_recorder.hpp>
#include <SushiAI/graph/step_recording.hpp>
#include <SushiAI/optim/gradient_reduction.hpp>
#include <SushiAI/optim/optimizer.hpp>
#include <SushiAI/optim/step_scalars.hpp>

namespace SushiAI
{
    class ExecutionBackend;

    namespace Optim
    {
        /**
         * @class GradientAccumulator
         * @brief Sums the gradients of several replays and releases them for one update.
         */
        class GradientAccumulator final
        {
            public:
                /**
                 * @brief Allocates one zeroed sum per slot of @p slots.
                 * @param backend Runs the fill of the sums.
                 * @param slots The slots whose gradients are summed; at least one.
                 * @param reduction What a release makes of the sums.
                 * @return The accumulator; InvalidDescription for no slot or for slots that
                 *         validate_slots() refuses; or the failure of an allocation or the fill.
                 */
                [[nodiscard]] static Result<std::unique_ptr<GradientAccumulator>> make(
                    ExecutionBackend& backend,
                    SushiRuntime::span<const ParameterSlot> slots,
                    GradientReduction reduction = GradientReduction::Mean) noexcept;

                GradientAccumulator(const GradientAccumulator&) = delete;
                GradientAccumulator& operator=(const GradientAccumulator&) = delete;
                GradientAccumulator(GradientAccumulator&&) = delete;
                GradientAccumulator& operator=(GradientAccumulator&&) = delete;
                ~GradientAccumulator() = default;

                /**
                 * @brief Returns the recorder that adds each gradient to its sum.
                 * @pre One step records it, behind the work that writes the gradients.
                 */
                [[nodiscard]] Graph::StepRecorder& summing() noexcept { return summing_; }

                /**
                 * @brief Returns another summing recorder, for a second step that writes the
                 *        same gradients; its replays count with those of summing().
                 * @return The recorder, or the allocation's failure; this object outlives it.
                 */
                [[nodiscard]] Result<std::unique_ptr<Graph::StepRecorder>> make_summing()
                    noexcept;

                /**
                 * @brief Returns the recorder that writes each reduced sum over its gradient and
                 *        zeroes the sum.
                 * @pre One step records it, ahead of the work that reads the gradients, and
                 *      pending() is positive at each of its replays.
                 */
                [[nodiscard]] Graph::StepRecorder& releasing() noexcept { return releasing_; }

                /** @brief Returns how many replays have been summed since the last release. */
                [[nodiscard]] std::size_t pending() const noexcept { return pending_; }

                /** @brief Returns how many gradients are summed. */
                [[nodiscard]] std::size_t gradient_count() const noexcept
                {
                    return gradients_.size();
                }

            private:
                /** @brief Records the sums behind a step and counts its replays. */
                class Summing final : public Graph::StepRecorder
                {
                    public:
                        /** @brief Stores @p owner, which holds the tensors and the count. */
                        explicit Summing(GradientAccumulator& owner) noexcept : owner_(&owner)
                        {

                        }

                        /** @brief Records one sum task per gradient. */
                        [[nodiscard]] Result<std::size_t> record_into_step(
                            const Graph::StepRecording& recording) override;

                        /** @brief Counts the replay that has just been summed. */
                        void after_replay() override;

                    private:
                        /// @brief The accumulator this recorder belongs to; never null.
                        GradientAccumulator* owner_;
                        /// @brief Whether a step has recorded this recorder.
                        bool recorded_ = false;
                };

                /** @brief Records the release ahead of an update and resets the count. */
                class Releasing final : public Graph::StepRecorder
                {
                    public:
                        /** @brief Stores @p owner, which holds the tensors and the count. */
                        explicit Releasing(GradientAccumulator& owner) noexcept : owner_(&owner)
                        {

                        }

                        /** @brief Records one release task per gradient. */
                        [[nodiscard]] Result<std::size_t> record_into_step(
                            const Graph::StepRecording& recording) override;

                        /** @brief Writes the factor of the reduction where the tasks read it. */
                        void before_replay() override;

                        /** @brief Sets the count of summed replays back to zero. */
                        void after_replay() override;

                    private:
                        /// @brief The accumulator this recorder belongs to; never null.
                        GradientAccumulator* owner_;
                };

                /**
                 * @brief Takes the gradients, their zeroed sums and the buffer of the factor.
                 * @param sums One tensor per gradient, of its shape and element type.
                 * @param factor One float the release tasks read at every replay.
                 * @param reduction What the factor of a release is.
                 */
                GradientAccumulator(std::vector<SushiBLAS::Tensor> gradients,
                                    std::vector<SushiBLAS::Tensor> sums,
                                    StepScalars factor, GradientReduction reduction) noexcept;

                /// @brief The gradients the replays write, in slot order.
                std::vector<SushiBLAS::Tensor> gradients_;
                /// @brief The running sum of each gradient, zero after a release.
                std::vector<SushiBLAS::Tensor> sums_;
                /// @brief Holds 1 / pending_ for a mean or 1 for a sum, written before a release.
                StepScalars factor_;
                /// @brief What a release makes of the sums.
                GradientReduction reduction_;
                /// @brief The replays summed since the last release.
                std::size_t pending_ = 0;
                /// @brief Whether a step has recorded releasing_.
                bool is_releasing_recorded_ = false;
                /// @brief The recorder of the sums.
                Summing summing_;
                /// @brief The recorder of the release.
                Releasing releasing_;
        };
    } // namespace Optim
} // namespace SushiAI
