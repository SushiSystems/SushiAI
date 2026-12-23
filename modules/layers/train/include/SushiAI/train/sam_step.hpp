/**************************************************************************/
/* sam_step.hpp                                                           */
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
 * @file sam_step.hpp
 * @brief Declares SamStep, a step of two passes that updates from the gradient at theta + eps.
 * @author Mustafa Garip
 * @see docs/design/TRAINING_ENGINE/OPTIMIZERS_AND_SCHEDULES.md
 */

#pragma once

#include <cstddef>
#include <functional>
#include <memory>
#include <vector>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/graph/compiled_step.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/graph/step_recorder.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/optim/optimizer.hpp>
#include <SushiAI/optim/sharpness_perturbation.hpp>
#include <SushiAI/train/buffer_update_recorder.hpp>
#include <SushiAI/train/staged_batch_step.hpp>
#include <SushiAI/train/training_step.hpp>

namespace SushiAI
{
    class ExecutionBackend;

    namespace Train
    {
        /**
         * @class SamStep
         * @brief Runs SAM: a pass at theta that perturbs, and a pass at theta + eps that
         *        restores and updates.
         *
         * Each pass is a plan compiled once. The buffer updates run in the first pass; the loss
         * and outputs a run leaves are those of the second.
         */
        class SamStep final : public StagedBatchStep
        {
            public:
                /**
                 * @brief Compiles both plans of @p graph over @p pool.
                 * @param optimizer Replay invariant; it updates in the second plan.
                 * @param options Its host stage runs in both passes; its placement is InPlan.
                 * @return The step; InvalidDescription for another placement; or a make() failure.
                 */
                [[nodiscard]] static Result<std::unique_ptr<SamStep>> make(
                    ExecutionBackend& backend, const Graph::Graph& graph, Graph::TensorPool& pool,
                    Optim::Optimizer& optimizer, std::vector<BufferUpdateSlot> updates,
                    TrainingStepOptions options, Optim::SharpnessOptions sharpness) noexcept;

                SamStep(const SamStep&) = delete;
                SamStep& operator=(const SamStep&) = delete;
                SamStep(SamStep&&) = delete;
                SamStep& operator=(SamStep&&) = delete;
                ~SamStep() override = default;

                [[nodiscard]] Status run() noexcept override;

                [[nodiscard]] Status run_staged(
                    const std::function<Status()>& host_work) noexcept override;

                [[nodiscard]] Status update() noexcept override { return descent_->update(); }

                [[nodiscard]] std::size_t pending() const noexcept override { return 0; }

                /** @brief Returns the plan of the second pass, which holds the update. */
                [[nodiscard]] const Graph::CompiledStep& step() const noexcept override
                {
                    return descent_->step();
                }

                /** @brief Returns the plan of the first pass, which perturbs the weights. */
                [[nodiscard]] const Graph::CompiledStep& ascent_step() const noexcept
                {
                    return ascent_->step();
                }

                [[nodiscard]] const Graph::CompiledStep* lead() const noexcept override
                {
                    return descent_->lead();
                }

                [[nodiscard]] Status restore_run_count(std::size_t count) noexcept override;

                [[nodiscard]] bool optimizer_is_in_plan() const noexcept override { return true; }

            private:
                /** @brief Holds the backend that restores after a second pass that failed. */
                explicit SamStep(ExecutionBackend& backend) noexcept : backend_(&backend) {}

                /**
                 * @brief Runs @p pass; a failure of the second pass puts the weights back.
                 */
                [[nodiscard]] Status run_passes(
                    const std::function<Status(TrainingStep&)>& pass) noexcept;

                ExecutionBackend* backend_;
                std::unique_ptr<Optim::SharpnessPerturbation> perturbation_;
                /** @brief Seeds the first pass's backward with the loss scale. */
                std::unique_ptr<Graph::StepRecorder> scale_feed_;
                /** @brief The scale feed and the perturbation of the first pass. */
                Graph::StepRecorderList ascent_leads_;
                /** @brief The restore ahead of what the caller records before the update. */
                Graph::StepRecorderList descent_leads_;
                std::unique_ptr<TrainingStep> ascent_;
                std::unique_ptr<TrainingStep> descent_;
        };
    } // namespace Train
} // namespace SushiAI
