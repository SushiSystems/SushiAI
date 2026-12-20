/**************************************************************************/
/* validation_runner.cpp                                                  */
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
 * @file validation_runner.cpp
 * @brief Evaluates a model over a dataset and averages what its objective measures.
 * @author Mustafa Garip
 */

#include <SushiAI/train/validation_runner.hpp>

#include <cstddef>
#include <limits>
#include <utility>

#include <SushiLog/text/text_format.hpp>

#include <SushiAI/failure/status.hpp>
#include <SushiAI/nn/model_outputs.hpp>
#include <SushiAI/profile/profile.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiAI/train/evaluation_step.hpp>
#include <SushiAI/train/metric_mean.hpp>
#include <SushiAI/train/objective.hpp>
#include <SushiAI/train/steps.hpp>

namespace SushiAI
{
    namespace Train
    {
        ValidationRunner::ValidationRunner(EvaluationStep& step, const Objective& objective,
                                           const Data::Dataset& dataset,
                                           std::vector<StepOutput> outputs,
                                           std::vector<StepOutput> values) noexcept
            : step_(&step),
              objective_(&objective),
              dataset_(&dataset),
              outputs_(std::move(outputs)),
              values_(std::move(values))
        {

        }

        Result<std::unique_ptr<ValidationRunner>> ValidationRunner::make(
            EvaluationStep& step, const TracedStep& traced, const Objective& objective,
            const Data::Dataset& dataset) noexcept
        {
            SA_FAIL_IF(dataset.batch_count() == 0, StatusCode::InvalidDescription,
                       "the '{}' data of the validation holds no batch", dataset.name());

            return ::SushiAI::Detail::guard_value(
                ::SushiAI::Detail::SeamPhase::Allocate,
                [&]() -> Result<std::unique_ptr<ValidationRunner>>
            {
                std::vector<StepOutput> outputs;
                outputs.reserve(traced.outputs.all().size());
                for (const NN::ModelOutputs::Entry& entry : traced.outputs.all())
                {
                    SA_TRY_ASSIGN(const SushiBLAS::Tensor* const tensor,
                                  step.output(entry.first));
                    outputs.push_back(StepOutput{entry.first, tensor});
                }

                std::vector<StepOutput> values;
                values.reserve(traced.metric_values.all().size());
                for (const NN::ModelOutputs::Entry& entry : traced.metric_values.all())
                {
                    SA_TRY_ASSIGN(const SushiBLAS::Tensor* const tensor,
                                  step.metric_value(entry.first));
                    values.push_back(StepOutput{entry.first, tensor});
                }

                return std::unique_ptr<ValidationRunner>(
                    new ValidationRunner(step, objective, dataset, std::move(outputs),
                                         std::move(values)));
            });
        }

        Result<Metrics> ValidationRunner::run() noexcept
        {
            SA_ZONE("train", "validation");

            return ::SushiAI::Detail::guard_value(::SushiAI::Detail::SeamPhase::Execute,
                                                  [&]() -> Result<Metrics>
            {
                MetricMean mean;
                SA_TRY(step_->reset());

                for (std::size_t index = 0; index < dataset_->batch_count(); ++index)
                {
                    SA_TRY(dataset_->read(index, batch_));
                    SA_TRY(step_->run_batch(batch_));

                    // An evaluation graph has no loss, so the view carries none.
                    const StepView view{
                        batch_, std::numeric_limits<double>::quiet_NaN(),
                        SushiRuntime::span<const StepOutput>(outputs_.data(), outputs_.size()),
                        SushiRuntime::span<const StepOutput>(values_.data(), values_.size())};

                    Metrics measured;
                    SA_TRY(objective_->measure(view, measured));
                    SA_TRY(mean.add(0.0, measured));
                }

                return mean.metrics();
            });
        }
    } // namespace Train
} // namespace SushiAI
