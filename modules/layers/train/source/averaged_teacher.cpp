/**************************************************************************/
/* averaged_teacher.cpp                                                   */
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
 * @file averaged_teacher.cpp
 * @brief Runs a teacher while the model holds its averaged weights.
 * @author Mustafa Garip
 */

#include <SushiAI/train/averaged_teacher.hpp>

#include <SushiAI/execution/execution_backend.hpp>
#include <SushiAI/optim/evaluation_weights.hpp>

namespace SushiAI
{
    namespace Train
    {
        void AveragedTeacher::bind(Teacher& teacher, Optim::EvaluationWeights& weights,
                                   ExecutionBackend& backend) noexcept
        {
            teacher_ = &teacher;
            weights_ = &weights;
            backend_ = &backend;
        }

        Status AveragedTeacher::fill(const SushiBLAS::Tensor& inputs,
                                     std::vector<Data::BatchTarget>& batch_targets) noexcept
        {
            SA_FAIL_IF(teacher_ == nullptr, StatusCode::InvalidDescription,
                       "the averaged teacher reads the run's average, which this run has none "
                       "of; state 'ema' and train in one process");

            return Optim::with_evaluation_weights(weights_, *backend_, [&]()
            {
                return teacher_->fill(inputs, batch_targets);
            });
        }
    } // namespace Train
} // namespace SushiAI
