/**************************************************************************/
/* batch_step_factory.hpp                                                 */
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
 * @file batch_step_factory.hpp
 * @brief Declares make_batch_step, which builds the step of one update over its batches.
 * @author Mustafa Garip
 * @see modules/layers/train/README.md
 */

#pragma once

#include <cstddef>
#include <memory>
#include <optional>
#include <vector>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/optim/gradient_accumulator.hpp>
#include <SushiAI/optim/optimizer.hpp>
#include <SushiAI/optim/sharpness_perturbation.hpp>
#include <SushiAI/train/buffer_update_recorder.hpp>
#include <SushiAI/train/staged_batch_step.hpp>
#include <SushiAI/train/training_step.hpp>
#include <SushiAI/train/update_plan.hpp>

namespace SushiAI
{
    class ExecutionBackend;

    namespace Train
    {
        /** @brief States how make_batch_step() builds the step of a training run. */
        struct BatchStepOptions
        {
            /** @brief Counts the batches one update reads; at 1 every run() updates. */
            std::size_t batches_per_update = 1;
            /** @brief States what an update makes of the gradients of several batches. */
            Optim::GradientReduction reduction = Optim::GradientReduction::Mean;
            /** @brief States how the step of one batch is compiled. */
            TrainingStepOptions step{};
            /**
             * @brief The update plan the step sums into, shared with the steps of other input
             *        sizes; the caller then calls update() after each batches_per_update
             *        runs, at 1 too. Null gives the step an update of its own.
             */
            std::shared_ptr<UpdatePlan> update{};
            /** @brief Makes the step a SamStep; only for one batch per update of its own. */
            std::optional<Optim::SharpnessOptions> sharpness{};
        };

        /** @brief Tells whether the step of @p options can sum into a shared update plan. */
        [[nodiscard]] bool can_share_update(const BatchStepOptions& options) noexcept;

        /**
         * @brief Builds a SamStep when the options ask for one, else a TrainingStep for one
         *        batch per update, else a MicroBatchStep.
         * @param backend Must outlive the step, as must @p pool and @p optimizer.
         * @param updates The buffer updates to blend on every batch; may be empty.
         * @return The step; InvalidDescription for 0 batches per update, for several beside a
         *         placement other than InPlan or beside "sharpness", or what make() refuses.
         */
        [[nodiscard]] Result<std::unique_ptr<StagedBatchStep>> make_batch_step(
            ExecutionBackend& backend, const Graph::Graph& graph, Graph::TensorPool& pool,
            Optim::Optimizer& optimizer, std::vector<BufferUpdateSlot> updates,
            BatchStepOptions options = {}) noexcept;
    } // namespace Train
} // namespace SushiAI
