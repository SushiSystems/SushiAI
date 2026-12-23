/**************************************************************************/
/* step_image_runner.cpp                                                  */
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
 * @file step_image_runner.cpp
 * @brief Implements the compiled forward pass of a model at one input size.
 * @author Mustafa Garip
 * @see modules/vision/inference/README.md
 */

#include "step_image_runner.hpp"

#include <algorithm>
#include <cstdint>
#include <utility>

#include <SushiAI/allocation/allocation.hpp>
#include <SushiAI/nn/norm_fold.hpp>

namespace SushiAI
{
    namespace Vision::Inference::Detail
    {
        Result<std::unique_ptr<StepImageRunner>> StepImageRunner::trace(
            ExecutionBackend& backend, NN::ModelGraph& graph, const Shape& batch,
            const Train::GraphOptions& options)
        {
            std::unique_ptr<StepImageRunner> made(
                new StepImageRunner(backend, batch, options.dtype));
            SA_TRY_ASSIGN(Train::TracedStep traced,
                          Train::build_evaluation_graph(graph, batch, options));
            made->traced_.emplace(std::move(traced));
            return std::move(made);
        }

        StepImageRunner::StepImageRunner(ExecutionBackend& backend, const Shape& batch,
                                         DType dtype)
            : backend_(backend), batch_(batch), dtype_(dtype), pool_(backend.engine())
        {

        }

        Status StepImageRunner::apply_folds(NN::ModelState& state) const
        {
            return NN::apply_norm_folds(state, traced_->folds.folds());
        }

        Status StepImageRunner::compile(const NN::ModelState& state)
        {
            SA_TRY_ASSIGN(step_,
                          Train::EvaluationStep::make(backend_, *traced_, state, pool_));
            SA_TRY_ASSIGN(input_, allocate_tensor(backend_.engine(), batch_, dtype_,
                                                  TensorAccess::Host));
            return Status();
        }

        SushiRuntime::span<float> StepImageRunner::input() noexcept
        {
            return SushiRuntime::span<float>(input_.data_as<float>(),
                                             static_cast<std::size_t>(input_.num_elements));
        }

        Status StepImageRunner::run()
        {
            return step_->run(input_);
        }

        Status StepImageRunner::run(SushiRuntime::span<const float> images)
        {
            SA_FAIL_IF(static_cast<std::int64_t>(images.size()) != input_.num_elements,
                       StatusCode::InvalidDescription,
                       "a view reads {} values; got {}", input_.num_elements, images.size());
            std::copy(images.begin(), images.end(), input_.data_as<float>());
            return run();
        }

        const std::vector<NN::ModelOutputs::Entry>& StepImageRunner::outputs() const noexcept
        {
            return traced_->outputs.all();
        }

        const Train::EvaluationStep& StepImageRunner::step() const noexcept
        {
            return *step_;
        }

    } // namespace Vision::Inference::Detail
} // namespace SushiAI
