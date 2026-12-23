/**************************************************************************/
/* objective_validation_pass.cpp                                          */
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
 * @file objective_validation_pass.cpp
 * @brief Implements the validation pass over the objective's evaluation graph.
 * @author Mustafa Garip
 */

#include "objective_validation_pass.hpp"

#include <memory>
#include <optional>
#include <utility>

#include <SushiAI/failure/status.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/train/evaluation_step.hpp>
#include <SushiAI/train/role_match.hpp>
#include <SushiAI/train/steps.hpp>
#include <SushiAI/train/validation_runner.hpp>

#include "training_setup.hpp"
#include "validation_pass.hpp"

namespace SushiAI
{
    namespace Apps
    {
        namespace
        {
            /** @brief Runs the objective's evaluation graph over the validation batches. */
            class ObjectiveValidationPass final : public ValidationPass
            {
                public:
                    /**
                     * @brief Builds the pass over the state of the context's setup.
                     * @return The pass; InvalidDescription for data of another batch size or
                     *         roles than the training reads; or a trace's failure.
                     */
                    [[nodiscard]] static Result<std::unique_ptr<ValidationPass>> make(
                        const ValidationContext& context)
                    {
                        SA_TRY_ASSIGN(std::unique_ptr<Data::Dataset> dataset,
                                      make_validation_dataset(context));

                        TrainingSetup& setup = context.setup;
                        SA_TRY_ASSIGN(dataset, setup.annotate_with_teacher(std::move(dataset)));
                        const std::int64_t rows = dataset->batch_size();
                        SA_FAIL_IF(rows != setup.dataset().batch_size(),
                                   StatusCode::InvalidDescription,
                                   "the data of 'validation' reads batches of {}, but the "
                                   "training data reads batches of {}; state the same "
                                   "'batch_size' in both blocks",
                                   rows, setup.dataset().batch_size());
                        SA_TRY(SA_ANNOTATE(
                            Train::match_roles(setup.built().leaves, *dataset),
                            "the data of 'validation'"));

                        std::unique_ptr<ObjectiveValidationPass> pass(
                            new ObjectiveValidationPass(context, std::move(dataset)));

                        SA_TRY_ASSIGN(const Shape batch_shape,
                                      Train::batch_shape(rows, pass->dataset_->sample_shape()));
                        SA_TRY_ASSIGN(Train::TracedStep traced,
                                      setup.trace_evaluation(batch_shape));
                        pass->traced_.emplace(std::move(traced));

                        SA_TRY_ASSIGN(pass->step_,
                                      Train::EvaluationStep::make(context.backend, *pass->traced_,
                                                                  setup.state(), pass->pool_));
                        SA_TRY_ASSIGN(pass->runner_,
                                      Train::ValidationRunner::make(*pass->step_, *pass->traced_,
                                                                    setup.objective(),
                                                                    *pass->dataset_));

                        return std::unique_ptr<ValidationPass>(std::move(pass));
                    }

                private:
                    /** @brief Holds the parts that need no trace; make() fills the others. */
                    ObjectiveValidationPass(const ValidationContext& context,
                                            std::unique_ptr<Data::Dataset> dataset) noexcept
                        : ValidationPass(context),
                          dataset_(std::move(dataset)),
                          pool_(context.backend.engine())
                    {

                    }

                    /** @brief Returns the mean of each metric over the batches. */
                    [[nodiscard]] Result<Train::Metrics> measure() override
                    {
                        return runner_->run();
                    }

                    /// @brief The batches measured.
                    std::unique_ptr<Data::Dataset> dataset_;

                    /// @brief The evaluation graph over the validation batch.
                    std::optional<Train::TracedStep> traced_;

                    /// @brief The pool that holds the tensors of the evaluation graph.
                    Graph::TensorPool pool_;

                    /// @brief The compiled evaluation step.
                    std::unique_ptr<Train::EvaluationStep> step_;

                    /// @brief What runs the batches through the step and averages the metrics.
                    std::unique_ptr<Train::ValidationRunner> runner_;
            };

            /** @brief Returns the metrics of the objective, which the runner reports. */
            [[nodiscard]] SushiRuntime::span<const std::string_view> objective_metric_names(
                const Train::Objective& objective)
            {
                return objective.metric_names();
            }
        } // namespace

        ValidationForm objective_validation_form() noexcept
        {
            return ValidationForm{&objective_metric_names, &ObjectiveValidationPass::make};
        }
    } // namespace Apps
} // namespace SushiAI
