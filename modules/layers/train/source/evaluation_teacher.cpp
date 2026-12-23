/**************************************************************************/
/* evaluation_teacher.cpp                                                 */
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
 * @file evaluation_teacher.cpp
 * @brief Copies an evaluation step's outputs into the teacher's roles.
 * @author Mustafa Garip
 */

#include <SushiAI/train/evaluation_teacher.hpp>

#include <cstdint>

#include <SushiAI/allocation/host_copy.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/shape/tensor_shape.hpp>
#include <SushiAI/train/evaluation_step.hpp>

namespace SushiAI
{
    namespace Train
    {
        namespace
        {
            /** @brief Returns the extents of one sample of the [N, ...] tensor @p tensor. */
            [[nodiscard]] Shape sample_of(const SushiBLAS::Tensor& tensor)
            {
                const Shape shape = shape_of(tensor);
                return Shape(SushiRuntime::span<const std::int64_t>(
                    shape.data() + 1, static_cast<std::size_t>(shape.rank() - 1)));
            }
        } // namespace

        Result<std::unique_ptr<EvaluationTeacher>> EvaluationTeacher::make(
            EvaluationStep& step, const NN::ModelOutputs& published,
            const std::vector<TeacherRole>& roles) noexcept
        {
            return SushiAI::Detail::guard_value(
                SushiAI::Detail::SeamPhase::Allocate,
                [&]() -> Result<std::unique_ptr<EvaluationTeacher>>
            {
                std::vector<Data::TargetDescription> targets;
                std::vector<const SushiBLAS::Tensor*> tensors;
                for (const TeacherRole& role : roles)
                {
                    SA_FAIL_IF(role.second.empty() && published.all().size() != 1,
                               StatusCode::InvalidDescription,
                               "the teacher publishes {} outputs; its 'outputs' must name the "
                               "one that fills '{}'",
                               published.all().size(), role.first);
                    const std::string& name =
                        role.second.empty() ? published.all().front().first : role.second;
                    SA_TRY_ASSIGN(const SushiBLAS::Tensor* const tensor, step.output(name));
                    targets.push_back(Data::TargetDescription{role.first, sample_of(*tensor),
                                                              DType::Float32, 0});
                    tensors.push_back(tensor);
                }

                return std::unique_ptr<EvaluationTeacher>(new EvaluationTeacher(
                    step, std::move(targets), std::move(tensors)));
            });
        }

        EvaluationTeacher::EvaluationTeacher(
            EvaluationStep& step, std::vector<Data::TargetDescription> targets,
            std::vector<const SushiBLAS::Tensor*> published) noexcept
            : step_(&step), targets_(std::move(targets)), published_(std::move(published))
        {

        }

        Status EvaluationTeacher::fill(const SushiBLAS::Tensor& inputs,
                                       std::vector<Data::BatchTarget>& batch_targets) noexcept
        {
            SA_TRY(step_->run(inputs));
            for (std::size_t i = 0; i < targets_.size(); ++i)
            {
                const Data::BatchTarget* const target =
                    Data::find_target(batch_targets, targets_[i].role);
                SA_FAIL_IF(target == nullptr, StatusCode::Incompatible,
                           "the batch holds no '{}' for the teacher to fill", targets_[i].role);
                SA_TRY_ASSIGN(const std::vector<double> values, read_reals(*published_[i]));
                SA_TRY(write_reals(target->values, SushiRuntime::span<const double>(
                                                       values.data(), values.size())));
            }

            return Status();
        }
    } // namespace Train
} // namespace SushiAI
