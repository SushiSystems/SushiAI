/**************************************************************************/
/* evaluation_teacher.hpp                                                 */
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
 * @file evaluation_teacher.hpp
 * @brief Declares a teacher that is an evaluation step's published outputs.
 * @author Mustafa Garip
 */

#pragma once

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/nn/model_outputs.hpp>
#include <SushiAI/train/teacher.hpp>

namespace SushiAI
{
    namespace Train
    {
        class EvaluationStep;

        /** @brief Names a batch role and the output of the teacher that fills it. */
        using TeacherRole = std::pair<std::string, std::string>;

        /** @brief Runs an evaluation step over the inputs and copies outputs into the roles. */
        class EvaluationTeacher final : public Teacher
        {
            public:
                /**
                 * @brief Builds the teacher over @p step.
                 * @param step Outlives the teacher.
                 * @param published The outputs @p step was traced with.
                 * @param roles Each role and its output; an empty output is the only one.
                 * @return It, or InvalidDescription for an output the step does not publish.
                 */
                [[nodiscard]] static Result<std::unique_ptr<EvaluationTeacher>> make(
                    EvaluationStep& step, const NN::ModelOutputs& published,
                    const std::vector<TeacherRole>& roles) noexcept;

                [[nodiscard]] const std::vector<Data::TargetDescription>& targets()
                    const noexcept override
                {
                    return targets_;
                }

                [[nodiscard]] Status fill(
                    const SushiBLAS::Tensor& inputs,
                    std::vector<Data::BatchTarget>& batch_targets) noexcept override;

            private:
                /** @brief Stores the parts make() has resolved. */
                EvaluationTeacher(EvaluationStep& step,
                                  std::vector<Data::TargetDescription> targets,
                                  std::vector<const SushiBLAS::Tensor*> published) noexcept;

                /// @brief Holds the step that runs.
                EvaluationStep* step_;

                /// @brief Holds the role descriptions.
                std::vector<Data::TargetDescription> targets_;

                /// @brief Holds the output tensor of each role, in the order of targets_.
                std::vector<const SushiBLAS::Tensor*> published_;
        };
    } // namespace Train
} // namespace SushiAI
