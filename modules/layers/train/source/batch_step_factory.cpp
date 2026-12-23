/**************************************************************************/
/* batch_step_factory.cpp                                                 */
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
 * @file batch_step_factory.cpp
 * @brief Implements make_batch_step.
 * @author Mustafa Garip
 */

#include <SushiAI/train/batch_step_factory.hpp>

#include <utility>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/train/micro_batch_step.hpp>
#include <SushiAI/train/sam_step.hpp>
#include <SushiAI/train/update_cycle.hpp>

namespace SushiAI
{
    namespace Train
    {
        bool can_share_update(const BatchStepOptions& options) noexcept
        {
            return !options.sharpness.has_value();
        }

        Result<std::unique_ptr<StagedBatchStep>> make_batch_step(
            ExecutionBackend& backend, const Graph::Graph& graph, Graph::TensorPool& pool,
            Optim::Optimizer& optimizer, std::vector<BufferUpdateSlot> updates,
            BatchStepOptions options) noexcept
        {
            SA_TRY(check_batches_per_update(options.batches_per_update));

            if (options.sharpness)
            {
                SA_FAIL_IF(options.batches_per_update != 1 || options.update,
                           StatusCode::InvalidDescription,
                           "SAM takes its perturbation from one batch, so it cannot run beside "
                           "{} batches per update",
                           options.batches_per_update);
                SA_TRY_ASSIGN(std::unique_ptr<SamStep> step,
                              SamStep::make(backend, graph, pool, optimizer, std::move(updates),
                                            std::move(options.step), *options.sharpness));
                return std::unique_ptr<StagedBatchStep>(std::move(step));
            }

            if (options.batches_per_update == 1 && !options.update)
            {
                SA_TRY_ASSIGN(std::unique_ptr<TrainingStep> step,
                              TrainingStep::make(backend, graph, pool, optimizer,
                                                 std::move(updates), std::move(options.step)));
                return std::unique_ptr<StagedBatchStep>(std::move(step));
            }

            SA_FAIL_IF(options.step.optimizer_placement != OptimizerPlacement::InPlan,
                       StatusCode::InvalidDescription,
                       "A step of {} batches per update compiles the update as a plan of its "
                       "own, so its options must ask for OptimizerPlacement::InPlan",
                       options.batches_per_update);

            MicroBatchStepOptions micro;
            micro.reduction = options.reduction;
            micro.fusion_selector = options.step.fusion_selector;
            micro.host_stage = std::move(options.step.host_stage);
            micro.before_update = options.step.before_update;
            micro.after_update = options.step.after_update;
            micro.update = std::move(options.update);
            SA_TRY_ASSIGN(std::unique_ptr<MicroBatchStep> step,
                          MicroBatchStep::make(backend, graph, pool, optimizer,
                                               std::move(updates), std::move(micro)));
            return std::unique_ptr<StagedBatchStep>(std::move(step));
        }
    } // namespace Train
} // namespace SushiAI
