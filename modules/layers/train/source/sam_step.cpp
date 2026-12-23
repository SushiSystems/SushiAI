/**************************************************************************/
/* sam_step.cpp                                                           */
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
 * @file sam_step.cpp
 * @brief Implements SamStep, a step of two passes that updates from the gradient at theta + eps.
 * @author Mustafa Garip
 */

#include <SushiAI/train/sam_step.hpp>

#include <utility>
#include <SushiAI/execution/execution_backend.hpp>
#include <SushiAI/seam/seam.hpp>

#include "loss_scale_feed.hpp"

namespace SushiAI
{
    namespace Train
    {
        Result<std::unique_ptr<SamStep>> SamStep::make(
            ExecutionBackend& backend, const Graph::Graph& graph, Graph::TensorPool& pool,
            Optim::Optimizer& optimizer, std::vector<BufferUpdateSlot> updates,
            TrainingStepOptions options, Optim::SharpnessOptions sharpness) noexcept
        {
            SA_FAIL_IF(options.optimizer_placement != OptimizerPlacement::InPlan,
                       StatusCode::InvalidDescription,
                       "SAM records its update in the second plan, so its options must ask for "
                       "OptimizerPlacement::InPlan");

            SA_TRY_ASSIGN(std::unique_ptr<SamStep> step,
                          Detail::guard_value(Detail::SeamPhase::Allocate, [&]()
            {
                return std::unique_ptr<SamStep>(new SamStep(backend));
            }));
            SA_TRY_ASSIGN(step->perturbation_,
                          Optim::SharpnessPerturbation::make(backend, optimizer.parameters(),
                                                             sharpness));

            SA_TRY_ASSIGN(TrainingStepOptions first,
                          Detail::guard_value(Detail::SeamPhase::Allocate, [&]()
            {
                TrainingStepOptions made;
                made.optimizer_placement = OptimizerPlacement::Deferred;
                made.fusion_selector = options.fusion_selector;
                made.host_stage = options.host_stage;
                return made;
            }));
            SA_TRY(Detail::guard(Detail::SeamPhase::Allocate, [&]()
            {
                step->scale_feed_ = std::make_unique<LossScaleFeed>(optimizer);
                return Status();
            }));
            SA_TRY(step->ascent_leads_.add(*step->scale_feed_));
            SA_TRY(step->ascent_leads_.add(step->perturbation_->ascent()));
            first.before_update = &step->ascent_leads_;
            SA_TRY_ASSIGN(step->ascent_,
                          TrainingStep::make(backend, graph, pool, optimizer, std::move(updates),
                                             std::move(first)));

            SA_TRY(step->descent_leads_.add(step->perturbation_->restore()));
            if (options.before_update != nullptr)
                SA_TRY(step->descent_leads_.add(*options.before_update));
            options.before_update = &step->descent_leads_;
            SA_TRY_ASSIGN(step->descent_,
                          TrainingStep::make(backend, graph, pool, optimizer, {},
                                             std::move(options)));
            return std::move(step);
        }

        Status SamStep::run() noexcept
        {
            return run_passes([](TrainingStep& pass) { return pass.run(); });
        }

        Status SamStep::run_staged(const std::function<Status()>& host_work) noexcept
        {
            return run_passes([&host_work](TrainingStep& pass)
            {
                return pass.run_staged(host_work);
            });
        }

        Status SamStep::run_passes(const std::function<Status(TrainingStep&)>& pass) noexcept
        {
            SA_TRY(pass(*ascent_));
            const Status descended = pass(*descent_);
            if (descended.is_ok())
                return descended;

            // The second pass may have stopped ahead of its restore.
            SA_TRY(perturbation_->restore_now(*backend_));
            return descended;
        }

        Status SamStep::restore_run_count(std::size_t count) noexcept
        {
            SA_TRY(ascent_->restore_run_count(count));
            return descent_->restore_run_count(count);
        }
    } // namespace Train
} // namespace SushiAI
