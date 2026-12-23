/**************************************************************************/
/* scheduled_term_weights.hpp                                             */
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
 * @file scheduled_term_weights.hpp
 * @brief Declares the term weights that ramp over epochs through step leaves.
 * @author Mustafa Garip
 */

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <SushiAI/data/epoch.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/train/term_weights.hpp>

namespace SushiAI
{
    namespace Train
    {
        /** @brief Holds the weight of one term before and after its ramp. */
        struct WeightRamp
        {
            double from = 1.0; /**< The weight up to the ramp's first epoch. */
            double to = 1.0;   /**< The weight from the ramp's last epoch on. */
        };

        /**
         * @brief Weights that move linearly from WeightRamp::from to WeightRamp::to between
         *        two epochs.
         *
         * Each term reads its weight from a [1] leaf that feed() writes, so a new weight costs
         * no recompile. begin_epoch() states the epoch the next steps belong to.
         */
        class ScheduledTermWeights final : public TermWeights, public Data::EpochAware
        {
            public:
                /**
                 * @brief Builds the weights of @p ramps.
                 * @param ramps One per term, each weight finite and at least 0.
                 * @param ramp_start The epoch the ramp leaves WeightRamp::from after; at least 0.
                 * @param ramp_epochs The epochs the ramp spans; at least 1.
                 * @return The weights, or InvalidDescription for a value out of range.
                 */
                [[nodiscard]] static Result<std::unique_ptr<const TermWeights>> make(
                    std::vector<WeightRamp> ramps, std::int64_t ramp_start,
                    std::int64_t ramp_epochs) noexcept;

                void declare(const Graph::GraphBuilder& builder,
                             ObjectiveLeaves& leaves) const override;

                [[nodiscard]] Graph::Traced weigh(
                    const Graph::GraphBuilder& builder, const Graph::Graph& graph,
                    Graph::ValueID loss, std::size_t index,
                    const ObjectiveLeaves& leaves) const noexcept override;

                [[nodiscard]] Status feed(const ObjectiveLeaves& leaves,
                                          Graph::TensorPool& pool) const override;

                void begin_epoch(std::int64_t epoch) const noexcept override;

                /** @brief Returns the weight of term @p index in epoch @p epoch. */
                [[nodiscard]] double weight_at(std::size_t index,
                                               std::int64_t epoch) const noexcept;

            private:
                ScheduledTermWeights(std::vector<WeightRamp> ramps, std::int64_t ramp_start,
                                     std::int64_t ramp_epochs);

                std::vector<WeightRamp> ramps_;
                std::vector<std::string> leaf_names_;
                std::int64_t ramp_start_ = 0;
                std::int64_t ramp_epochs_ = 1;

                /// @brief The epoch the steps run in; a loader thread may read it.
                mutable std::atomic<std::int64_t> epoch_{0};
        };

    } // namespace Train
} // namespace SushiAI
