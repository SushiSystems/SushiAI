/**************************************************************************/
/* averaged_teacher.hpp                                                   */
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
 * @file averaged_teacher.hpp
 * @brief Declares a teacher that runs over the averaged weights of the model it teaches.
 * @author Mustafa Garip
 */

#pragma once

#include <utility>
#include <vector>

#include <SushiAI/train/teacher.hpp>

namespace SushiAI
{
    class ExecutionBackend;

    namespace Optim
    {
        class EvaluationWeights;
    }

    namespace Train
    {
        /**
         * @brief Runs another teacher while the tensors it reads hold their averages (an EMA
         *        teacher). Its roles are stated first; the teacher is bound once the average
         *        exists.
         */
        class AveragedTeacher final : public Teacher
        {
            public:
                /** @brief States the roles the bound teacher fills. */
                explicit AveragedTeacher(std::vector<Data::TargetDescription> targets) noexcept
                    : targets_(std::move(targets))
                {

                }

                /**
                 * @brief Binds the teacher over the model and the average it runs under.
                 * @param teacher Fills the roles of targets(); it and @p weights outlive this.
                 * @param backend Exchanges the weights.
                 */
                void bind(Teacher& teacher, Optim::EvaluationWeights& weights,
                          ExecutionBackend& backend) noexcept;

                [[nodiscard]] const std::vector<Data::TargetDescription>& targets()
                    const noexcept override
                {
                    return targets_;
                }

                [[nodiscard]] Status fill(
                    const SushiBLAS::Tensor& inputs,
                    std::vector<Data::BatchTarget>& batch_targets) noexcept override;

            private:
                /// @brief Holds the role descriptions.
                std::vector<Data::TargetDescription> targets_;

                /// @brief Holds the teacher over the model; null until bind().
                Teacher* teacher_ = nullptr;

                /// @brief Holds the average; null until bind().
                Optim::EvaluationWeights* weights_ = nullptr;

                /// @brief Holds the backend of the exchange; null until bind().
                ExecutionBackend* backend_ = nullptr;
        };
    } // namespace Train
} // namespace SushiAI
