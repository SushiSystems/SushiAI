/**************************************************************************/
/* validation_pass.hpp                                                    */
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
 * @file validation_pass.hpp
 * @brief Declares the evaluation a training run makes of its validation data.
 * @author Mustafa Garip
 * @see applications/programs/README.md, "The life of a run".
 */

#pragma once

#include <cstdint>
#include <memory>
#include <optional>

#include <SushiAI/config/model_config.hpp>
#include <SushiAI/config/train_config.hpp>
#include <SushiAI/data/dataset.hpp>
#include <SushiAI/execution/execution_backend.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/optim/evaluation_weights.hpp>
#include <SushiAI/train/evaluation_step.hpp>
#include <SushiAI/train/metrics.hpp>
#include <SushiAI/train/steps.hpp>
#include <SushiAI/train/validation_runner.hpp>

#include "registries.hpp"
#include "training_setup.hpp"

namespace SushiAI
{
    namespace Apps
    {
        /**
         * @class ValidationPass
         * @brief Owns the data, the evaluation graph and the step of a "validation" object,
         *        and evaluates them over the state of the training setup.
         */
        class ValidationPass final
        {
            public:
                /**
                 * @brief Builds the pass over the state of @p setup.
                 * @param backend Outlives the pass, as does @p setup.
                 * @param weights What puts the averaged weights in for the evaluation; null
                 *        evaluates the trained ones.
                 * @return The pass; InvalidDescription for data of another sample shape,
                 *         batch size or roles than the training reads; or a trace's failure.
                 */
                [[nodiscard]] static Result<std::unique_ptr<ValidationPass>> make(
                    const Registries& registries, const Config::ValidationSpec& validation,
                    const Config::TrainSpec& spec, const Config::ModelSpec& model_spec,
                    ExecutionBackend& backend, TrainingSetup& setup,
                    Optim::EvaluationWeights* weights);

                ValidationPass(const ValidationPass&) = delete;
                ValidationPass& operator=(const ValidationPass&) = delete;
                ValidationPass(ValidationPass&&) = delete;
                ValidationPass& operator=(ValidationPass&&) = delete;
                ~ValidationPass() = default;

                /** @brief Returns whether epoch @p epoch of the run, from 1, ends with a pass. */
                [[nodiscard]] bool is_due(std::int64_t epoch) const noexcept;

                /**
                 * @brief Evaluates every batch of the data and averages the metrics.
                 * @pre The engine holds no recorded task.
                 * @return The mean of each metric, or the first failure of the weights, of a
                 *         read or of the step.
                 */
                [[nodiscard]] Result<Train::Metrics> run();

            private:
                /** @brief Holds the parts that need no trace; make() fills the others. */
                ValidationPass(ExecutionBackend& backend, std::unique_ptr<Data::Dataset> dataset,
                               Optim::EvaluationWeights* weights,
                               std::int64_t every_epochs) noexcept;

                /// @brief The backend the pass runs on; not owned.
                ExecutionBackend* backend_;

                /// @brief The batches evaluated.
                std::unique_ptr<Data::Dataset> dataset_;

                /// @brief What puts the averaged weights in; null evaluates the trained ones.
                Optim::EvaluationWeights* weights_;

                /// @brief How many epochs pass between two evaluations.
                std::int64_t every_epochs_;

                /// @brief The evaluation graph over the validation batch.
                std::optional<Train::TracedStep> traced_;

                /// @brief The pool that holds the tensors of the evaluation graph.
                Graph::TensorPool pool_;

                /// @brief The compiled evaluation step.
                std::unique_ptr<Train::EvaluationStep> step_;

                /// @brief What runs the batches through the step and averages the metrics.
                std::unique_ptr<Train::ValidationRunner> runner_;
        };
    } // namespace Apps
} // namespace SushiAI
