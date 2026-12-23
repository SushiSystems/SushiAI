/**************************************************************************/
/* update_plan.hpp                                                        */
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
 * @file update_plan.hpp
 * @brief Declares the plan that applies one update from the gradients several steps summed.
 * @author Mustafa Garip
 * @see modules/layers/train/README.md
 */

#pragma once

#include <cstddef>
#include <memory>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/graph/compiled_step.hpp>
#include <SushiAI/graph/fusion_selector.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/graph/step_recorder.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/optim/gradient_accumulator.hpp>
#include <SushiAI/optim/optimizer.hpp>

namespace SushiAI
{
    class ExecutionBackend;

    namespace Train
    {
        /**
         * @struct UpdatePlanOptions
         * @brief Holds what an UpdatePlan is compiled with.
         */
        struct UpdatePlanOptions
        {
            /** @brief States whether an update applies the mean or the sum of the batches. */
            Optim::GradientReduction reduction = Optim::GradientReduction::Mean;
            /** @brief Selects the fusions of the plan; null takes every one. */
            const Graph::FusionSelector* fusion_selector = nullptr;
            /** @brief Recorded into the plan before the optimizer; may be null. */
            Graph::StepRecorder* before_update = nullptr;
            /** @brief Recorded into the plan behind the optimizer; may be null. */
            Graph::StepRecorder* after_update = nullptr;
        };

        /**
         * @class UpdatePlan
         * @brief Owns the sums of the gradients and the compiled plan that applies them, so
         *        steps over graphs of several input sizes share one update.
         */
        class UpdatePlan final
        {
            public:
                /**
                 * @brief Compiles the update of @p optimizer over @p graph and @p pool.
                 * @param backend Must outlive the plan, as must @p pool and @p optimizer.
                 * @return The plan; InvalidDescription for an optimizer that is not replay
                 *         invariant or has no parameter; or the failure of a compilation.
                 */
                [[nodiscard]] static Result<std::shared_ptr<UpdatePlan>> make(
                    ExecutionBackend& backend, const Graph::Graph& graph, Graph::TensorPool& pool,
                    Optim::Optimizer& optimizer, UpdatePlanOptions options = {}) noexcept;

                UpdatePlan(const UpdatePlan&) = delete;
                UpdatePlan& operator=(const UpdatePlan&) = delete;
                UpdatePlan(UpdatePlan&&) = delete;
                UpdatePlan& operator=(UpdatePlan&&) = delete;
                ~UpdatePlan() = default;

                /**
                 * @brief Returns a recorder one step records behind its backward pass, which
                 *        adds that step's gradients to the sums.
                 * @return The recorder, or the allocation's failure; this plan outlives it.
                 */
                [[nodiscard]] Result<std::unique_ptr<Graph::StepRecorder>> make_summing()
                    noexcept;

                /**
                 * @brief Applies one update from the batches summed since the last.
                 * @return Success, InvalidDescription when no batch has been summed, or the
                 *         failure of the replay.
                 */
                [[nodiscard]] Status run() noexcept;

                /** @brief Returns how many batches have been summed since the last update. */
                [[nodiscard]] std::size_t pending() const noexcept
                {
                    return accumulator_->pending();
                }

                /** @brief Returns the compiled plan of the update. */
                [[nodiscard]] const Graph::CompiledStep& step() const noexcept
                {
                    return *plan_;
                }

            private:
                /** @brief Takes the sums; make() compiles the plan. */
                explicit UpdatePlan(std::unique_ptr<Optim::GradientAccumulator> accumulator)
                    noexcept;

                /// @brief Sums the gradients and releases them for the update.
                std::unique_ptr<Optim::GradientAccumulator> accumulator_;
                /// @brief The work of an update: release, before_update, optimizer, after_update.
                Graph::StepRecorderList recorders_;
                /// @brief The plan of the update, declared last so it dies first.
                std::unique_ptr<Graph::CompiledStep> plan_;
        };
    } // namespace Train
} // namespace SushiAI
