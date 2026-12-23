/**************************************************************************/
/* micro_batch_step.cpp                                                   */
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
 * @file micro_batch_step.cpp
 * @brief Implements MicroBatchStep.
 * @author Mustafa Garip
 */

#include <SushiAI/train/micro_batch_step.hpp>

#include <utility>

#include <SushiAI/seam/seam.hpp>

#include "loss_scale_feed.hpp"

namespace SushiAI
{
    namespace Train
    {
        namespace
        {
            /**
             * @brief Returns the shared plan of @p options, or one compiled from its reduction
             *        and recorders.
             * @return InvalidDescription for a shared plan given with a recorder of the update,
             *         or what UpdatePlan::make() refuses.
             */
            [[nodiscard]] Result<std::shared_ptr<UpdatePlan>> update_of(
                ExecutionBackend& backend, const Graph::Graph& graph, Graph::TensorPool& pool,
                Optim::Optimizer& optimizer, const MicroBatchStepOptions& options)
            {
                if (options.update)
                {
                    SA_FAIL_IF(options.before_update != nullptr
                                   || options.after_update != nullptr,
                               StatusCode::InvalidDescription,
                               "A step that sums into a shared update plan records nothing "
                               "into the update; state before_update and after_update on "
                               "that plan");
                    return std::shared_ptr<UpdatePlan>(options.update);
                }

                UpdatePlanOptions update;
                update.reduction = options.reduction;
                update.fusion_selector = options.fusion_selector;
                update.before_update = options.before_update;
                update.after_update = options.after_update;
                return UpdatePlan::make(backend, graph, pool, optimizer, update);
            }
        } // namespace

        MicroBatchStep::MicroBatchStep(std::shared_ptr<UpdatePlan> update,
                                       std::unique_ptr<Graph::StepRecorder> scale_feed,
                                       std::unique_ptr<Graph::StepRecorder> summing) noexcept
            : update_(std::move(update)),
              scale_feed_(std::move(scale_feed)),
              summing_(std::move(summing)),
              batch_recorders_(),
              batch_()
        {

        }

        Result<std::unique_ptr<MicroBatchStep>> MicroBatchStep::make(
            ExecutionBackend& backend, const Graph::Graph& graph, Graph::TensorPool& pool,
            Optim::Optimizer& optimizer, std::vector<BufferUpdateSlot> updates,
            MicroBatchStepOptions options) noexcept
        {
            SA_TRY_ASSIGN(std::shared_ptr<UpdatePlan> update,
                          update_of(backend, graph, pool, optimizer, options));
            SA_TRY_ASSIGN(std::unique_ptr<Graph::StepRecorder> summing, update->make_summing());

            SA_TRY_ASSIGN(std::unique_ptr<MicroBatchStep> step,
                          ::SushiAI::Detail::guard_value(::SushiAI::Detail::SeamPhase::Allocate,
                                                         [&]()
            {
                std::unique_ptr<Graph::StepRecorder> feed(new LossScaleFeed(optimizer));
                return std::unique_ptr<MicroBatchStep>(new MicroBatchStep(
                    std::move(update), std::move(feed), std::move(summing)));
            }));

            // The scale is written before the sums are recorded, so it leads the batch's work.
            SA_TRY(step->batch_recorders_.add(*step->scale_feed_));
            SA_TRY(step->batch_recorders_.add(*step->summing_));

            TrainingStepOptions batch_options;
            batch_options.optimizer_placement = OptimizerPlacement::Deferred;
            batch_options.fusion_selector = options.fusion_selector;
            batch_options.host_stage = std::move(options.host_stage);
            batch_options.before_update = &step->batch_recorders_;
            SA_TRY_ASSIGN(std::unique_ptr<TrainingStep> batch,
                          TrainingStep::make(backend, graph, pool, optimizer,
                                             std::move(updates), std::move(batch_options)));
            step->batch_ = std::move(batch);

            return std::move(step);
        }

        Status MicroBatchStep::run() noexcept
        {
            return batch_->run();
        }

        Status MicroBatchStep::update() noexcept
        {
            return update_->run();
        }
    } // namespace Train
} // namespace SushiAI
