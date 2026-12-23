/**************************************************************************/
/* scheduled_term_weights.cpp                                             */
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
 * @file scheduled_term_weights.cpp
 * @brief Implements the linearly ramped term weights and their leaves.
 * @author Mustafa Garip
 */

#include <SushiAI/train/scheduled_term_weights.hpp>

#include <algorithm>
#include <cmath>
#include <utility>

#include <SushiRuntime/core/span.hpp>
#include <SushiAI/allocation/host_copy.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiAI/shape/shape.hpp>

namespace SushiAI
{
    namespace Train
    {
        namespace
        {
            /** @brief The label every weight leaf carries in the graph. */
            constexpr std::string_view K_WEIGHT_LEAF_LABEL = "term_weight";

            /** @brief Returns whether @p weight is finite and at least 0. */
            [[nodiscard]] bool is_weight(double weight) noexcept
            {
                return std::isfinite(weight) && weight >= 0.0;
            }
        } // namespace

        Result<std::unique_ptr<const TermWeights>> ScheduledTermWeights::make(
            std::vector<WeightRamp> ramps, std::int64_t ramp_start,
            std::int64_t ramp_epochs) noexcept
        {
            SA_FAIL_IF(ramp_start < 0 || ramp_epochs < 1, StatusCode::InvalidDescription,
                       "A weight ramp starts at epoch 0 or later and spans at least one epoch; "
                       "got a start of {} and {} epochs",
                       ramp_start, ramp_epochs);
            for (std::size_t index = 0; index < ramps.size(); ++index)
                SA_FAIL_IF(!is_weight(ramps[index].from) || !is_weight(ramps[index].to),
                           StatusCode::InvalidDescription,
                           "Term {} ramps its weight from {} to {}; a weight is finite and at "
                           "least 0",
                           index, ramps[index].from, ramps[index].to);

            return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate, [&]()
            {
                return std::unique_ptr<const TermWeights>(
                    new ScheduledTermWeights(std::move(ramps), ramp_start, ramp_epochs));
            });
        }

        ScheduledTermWeights::ScheduledTermWeights(std::vector<WeightRamp> ramps,
                                                   std::int64_t ramp_start,
                                                   std::int64_t ramp_epochs)
            : ramps_(std::move(ramps)), ramp_start_(ramp_start), ramp_epochs_(ramp_epochs)
        {
            leaf_names_.reserve(ramps_.size());
            for (std::size_t index = 0; index < ramps_.size(); ++index)
                leaf_names_.push_back("term_weight." + std::to_string(index));
        }

        void ScheduledTermWeights::declare(const Graph::GraphBuilder& builder,
                                           ObjectiveLeaves& leaves) const
        {
            for (const std::string& name : leaf_names_)
                leaves.add(name, builder.input(Shape{1}, K_WEIGHT_LEAF_LABEL, DType::Float32));
        }

        Graph::Traced ScheduledTermWeights::weigh(
            const Graph::GraphBuilder& builder, const Graph::Graph& graph, Graph::ValueID loss,
            std::size_t index, const ObjectiveLeaves& leaves) const noexcept
        {
            const DType dtype = graph.value(loss).dtype;
            Graph::Traced factor = leaves.at(leaf_names_[index]);
            if (dtype != DType::Float32)
                factor = builder.cast(factor, dtype);

            return builder.dynamic_scale(loss, factor);
        }

        Status ScheduledTermWeights::feed(const ObjectiveLeaves& leaves,
                                          Graph::TensorPool& pool) const
        {
            const std::int64_t epoch = epoch_.load();
            for (std::size_t index = 0; index < ramps_.size(); ++index)
            {
                SA_TRY_ASSIGN(SushiBLAS::Tensor* const leaf,
                              find_leaf_tensor(leaves, leaf_names_[index], pool));
                const double weight = weight_at(index, epoch);
                SA_TRY(write_reals(*leaf, SushiRuntime::span<const double>(&weight, 1)));
            }

            return Status();
        }

        void ScheduledTermWeights::begin_epoch(std::int64_t epoch) const noexcept
        {
            epoch_.store(epoch);
        }

        double ScheduledTermWeights::weight_at(std::size_t index,
                                               std::int64_t epoch) const noexcept
        {
            const WeightRamp& ramp = ramps_[index];
            const double progress = std::clamp(
                static_cast<double>(epoch - ramp_start_) / static_cast<double>(ramp_epochs_),
                0.0, 1.0);

            return ramp.from + (ramp.to - ramp.from) * progress;
        }

    } // namespace Train
} // namespace SushiAI
