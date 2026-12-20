/**************************************************************************/
/* validation_runner.hpp                                                  */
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
 * @file validation_runner.hpp
 * @brief Declares the pass that evaluates a model over a dataset and averages its metrics.
 * @author Mustafa Garip
 */

#pragma once

#include <memory>
#include <vector>

#include <SushiAI/data/dataset.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/train/metrics.hpp>
#include <SushiAI/train/step_view.hpp>

namespace SushiAI
{
    namespace Train
    {
        class EvaluationStep;
        class Objective;
        struct TracedStep;

        /**
         * @class ValidationRunner
         * @brief Runs every batch of a dataset through one evaluation step and returns the
         *        mean of each metric the objective measures; it computes no loss.
         */
        class ValidationRunner final
        {
            public:
                /**
                 * @brief Binds the step, the objective and the data, none of which it owns.
                 * @param step Compiled from @p traced, which was built with @p objective.
                 * @param traced Read during the call only.
                 * @param dataset Its batch size is the one @p traced was built over.
                 * @return The runner, or InvalidDescription for a dataset with no batch.
                 */
                [[nodiscard]] static Result<std::unique_ptr<ValidationRunner>> make(
                    EvaluationStep& step, const TracedStep& traced, const Objective& objective,
                    const Data::Dataset& dataset) noexcept;

                /**
                 * @brief Evaluates every batch and averages what the objective measures.
                 * @pre The engine holds no recorded task.
                 * @return The mean of each metric over the batches, or the first failure of a
                 *         read, of the step or of the objective.
                 */
                [[nodiscard]] Result<Metrics> run() noexcept;

            private:
                /** @brief Takes the parts make() gathered. */
                ValidationRunner(EvaluationStep& step, const Objective& objective,
                                 const Data::Dataset& dataset, std::vector<StepOutput> outputs,
                                 std::vector<StepOutput> values) noexcept;

                /** @brief Holds the step every batch runs through; not owned. */
                EvaluationStep* step_;

                /** @brief Holds the objective that measures a batch; not owned. */
                const Objective* objective_;

                /** @brief Holds the batches evaluated; not owned. */
                const Data::Dataset* dataset_;

                /** @brief Holds the outputs the step publishes, in published order. */
                std::vector<StepOutput> outputs_;

                /** @brief Holds the values the objective declared, in declared order. */
                std::vector<StepOutput> values_;

                /** @brief Holds the batch being evaluated, kept between runs. */
                Data::Batch batch_;
        };
    } // namespace Train
} // namespace SushiAI
