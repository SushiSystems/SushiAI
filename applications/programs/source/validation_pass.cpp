/**************************************************************************/
/* validation_pass.cpp                                                    */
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
 * @file validation_pass.cpp
 * @brief Builds and runs the evaluation a training run makes of its validation data.
 * @author Mustafa Garip
 * @see applications/programs/README.md, "The life of a run".
 */

#include "validation_pass.hpp"

#include <utility>

#include <SushiLog/text/text_format.hpp>

#include <SushiAI/config/data_adapt.hpp>
#include <SushiAI/data/dataset_registry.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/train/role_match.hpp>

namespace SushiAI
{
    namespace Apps
    {
        ValidationPass::ValidationPass(ExecutionBackend& backend,
                                       std::unique_ptr<Data::Dataset> dataset,
                                       Optim::EvaluationWeights* weights,
                                       std::int64_t every_epochs) noexcept
            : backend_(&backend),
              dataset_(std::move(dataset)),
              weights_(weights),
              every_epochs_(every_epochs),
              pool_(backend.engine())
        {

        }

        Result<std::unique_ptr<ValidationPass>> ValidationPass::make(
            const Registries& registries, const Config::ValidationSpec& validation,
            const Config::TrainSpec& spec, const Config::ModelSpec& model_spec,
            ExecutionBackend& backend, TrainingSetup& setup, Optim::EvaluationWeights* weights)
        {
            SA_TRY_ASSIGN(const Config::Value data_block,
                          Config::adapt_data_to_model(validation.data.attributes, model_spec,
                                                      spec.model_path.string()));
            SA_TRY_ASSIGN(std::unique_ptr<Data::Dataset> dataset,
                          Data::make_dataset(registries.datasets, backend.engine(),
                                             validation.data.type, data_block,
                                             "the data block of 'validation'"));

            const Shape sample_shape = dataset->sample_shape();
            SA_TRY(check_input_shape(spec.model_path.string(), model_spec.input_shape,
                                     dataset->name(), sample_shape));

            const std::int64_t rows = dataset->batch_size();
            SA_FAIL_IF(rows != setup.dataset().batch_size(), StatusCode::InvalidDescription,
                       "the data of 'validation' reads batches of {}, but the training data "
                       "reads batches of {}; state the same 'batch_size' in both blocks",
                       rows, setup.dataset().batch_size());
            SA_TRY(SA_ANNOTATE(Train::match_roles(setup.built().leaves.required(), *dataset),
                               "the data of 'validation'"));

            std::unique_ptr<ValidationPass> pass(new ValidationPass(
                backend, std::move(dataset), weights, validation.every_epochs));

            SA_TRY_ASSIGN(const Shape batch_shape, Train::batch_shape(rows, sample_shape));
            SA_TRY_ASSIGN(Train::TracedStep traced, setup.trace_evaluation(batch_shape));
            pass->traced_.emplace(std::move(traced));

            SA_TRY_ASSIGN(pass->step_,
                          Train::EvaluationStep::make(backend, *pass->traced_, setup.state(),
                                                      pass->pool_));
            SA_TRY_ASSIGN(pass->runner_,
                          Train::ValidationRunner::make(*pass->step_, *pass->traced_,
                                                        setup.objective(), *pass->dataset_));

            return std::move(pass);
        }

        bool ValidationPass::is_due(std::int64_t epoch) const noexcept
        {
            return epoch % every_epochs_ == 0;
        }

        Result<Train::Metrics> ValidationPass::run()
        {
            Train::Metrics measured;
            SA_TRY(Optim::with_evaluation_weights(weights_, *backend_, [&]() -> Status
            {
                SA_TRY_ASSIGN(measured, runner_->run());
                return Status();
            }));

            return measured;
        }
    } // namespace Apps
} // namespace SushiAI
