/**************************************************************************/
/* update_plan.cpp                                                        */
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
 * @file update_plan.cpp
 * @brief Implements UpdatePlan.
 * @author Mustafa Garip
 */

#include <SushiAI/train/update_plan.hpp>

#include <string_view>
#include <utility>
#include <vector>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/graph/node_range.hpp>
#include <SushiAI/seam/seam.hpp>

namespace SushiAI
{
    namespace Train
    {
        namespace
        {
            /** @brief Holds the label of the plan that applies the update. */
            constexpr std::string_view K_UPDATE_LABEL = "train.update";
        } // namespace

        UpdatePlan::UpdatePlan(std::unique_ptr<Optim::GradientAccumulator> accumulator) noexcept
            : accumulator_(std::move(accumulator)), recorders_(), plan_()
        {

        }

        Result<std::shared_ptr<UpdatePlan>> UpdatePlan::make(ExecutionBackend& backend,
                                                             const Graph::Graph& graph,
                                                             Graph::TensorPool& pool,
                                                             Optim::Optimizer& optimizer,
                                                             UpdatePlanOptions options) noexcept
        {
            SA_FAIL_IF(!optimizer.is_replay_invariant(), StatusCode::InvalidDescription,
                       "This optimizer's update is recorded as separate operations whose "
                       "scalars are baked in at record time, so it cannot be the update "
                       "plan of a micro-batch step. Use Optim::UpdateKernel::Fused.");

            const std::vector<Optim::ParameterSlot>& slots = optimizer.parameters();
            SA_TRY_ASSIGN(std::unique_ptr<Optim::GradientAccumulator> accumulator,
                          Optim::GradientAccumulator::make(
                              backend,
                              SushiRuntime::span<const Optim::ParameterSlot>(slots.data(),
                                                                             slots.size()),
                              options.reduction));

            SA_TRY_ASSIGN(std::shared_ptr<UpdatePlan> update,
                          ::SushiAI::Detail::guard_value(::SushiAI::Detail::SeamPhase::Allocate,
                                                         [&]()
            {
                return std::shared_ptr<UpdatePlan>(new UpdatePlan(std::move(accumulator)));
            }));

            // The release leads, so every later member reads the reduced gradients.
            SA_TRY(update->recorders_.add(update->accumulator_->releasing()));
            if (options.before_update != nullptr)
                SA_TRY(update->recorders_.add(*options.before_update));
            SA_TRY(update->recorders_.add(optimizer));
            if (options.after_update != nullptr)
                SA_TRY(update->recorders_.add(*options.after_update));

            // The update lowers no node: its plan holds the trailing work alone.
            const Graph::NodeRange no_nodes{static_cast<Graph::NodeID>(graph.node_count()),
                                            Graph::K_NO_NODE};
            SA_TRY_ASSIGN(std::unique_ptr<Graph::CompiledStep> plan,
                          Graph::CompiledStep::compile(backend, graph, pool, &update->recorders_,
                                                       options.fusion_selector, no_nodes,
                                                       K_UPDATE_LABEL));
            update->plan_ = std::move(plan);

            return std::move(update);
        }

        Result<std::unique_ptr<Graph::StepRecorder>> UpdatePlan::make_summing() noexcept
        {
            return accumulator_->make_summing();
        }

        Status UpdatePlan::run() noexcept
        {
            SA_FAIL_IF(accumulator_->pending() == 0, StatusCode::InvalidDescription,
                       "No batch has run since the last update, so the micro-batch step has "
                       "no gradient to apply");
            return plan_->run();
        }
    } // namespace Train
} // namespace SushiAI
