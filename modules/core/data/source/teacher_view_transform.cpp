/**************************************************************************/
/* teacher_view_transform.cpp                                             */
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
 * @file teacher_view_transform.cpp
 * @brief Keeps the teacher's view of a batch beside the student's.
 * @author Mustafa Garip
 */

#include <SushiAI/data/teacher_view_transform.hpp>

#include <algorithm>
#include <cstring>
#include <string>
#include <utility>

#include <SushiAI/data/dataset.hpp>
#include <SushiAI/data/roles.hpp>
#include <SushiAI/seam/seam.hpp>

namespace SushiAI::Data
{
    Result<std::unique_ptr<TeacherViewTransform>> TeacherViewTransform::make(
        std::unique_ptr<BatchTransform> student) noexcept
    {
        SA_FAIL_IF(student == nullptr, StatusCode::InvalidDescription,
                   "teacher_view needs the transform of the student's view");

        return SushiAI::Detail::guard_value(SushiAI::Detail::SeamPhase::Allocate, [&]()
        {
            return std::unique_ptr<TeacherViewTransform>(
                new TeacherViewTransform(std::move(student)));
        });
    }

    TeacherViewTransform::TeacherViewTransform(std::unique_ptr<BatchTransform> student) noexcept
        : student_(std::move(student))
    {

    }

    Result<std::vector<TargetDescription>> TeacherViewTransform::describe(
        const InputDescription& input,
        const std::vector<TargetDescription>& targets) const noexcept
    {
        SA_FAIL_IF(input.dtype != DType::Float32, StatusCode::Incompatible,
                   "teacher_view: inputs of {} cannot be viewed twice; they are float32",
                   dtype_name(input.dtype));
        SA_TRY_ASSIGN(std::vector<TargetDescription> published,
                      student_->describe(input, targets));
        SA_FAIL_IF(find_target(published, K_ROLE_TEACHER_INPUTS) != nullptr,
                   StatusCode::InvalidDescription,
                   "teacher_view: the batch already holds 'teacher_inputs'");

        return SushiAI::Detail::guard_value(
            SushiAI::Detail::SeamPhase::Allocate,
            [&]() -> Result<std::vector<TargetDescription>>
        {
            published.push_back(TargetDescription{std::string(K_ROLE_TEACHER_INPUTS),
                                                  input.sample_shape, input.dtype, 0});
            return Result<std::vector<TargetDescription>>(std::move(published));
        });
    }

    Status TeacherViewTransform::apply(const Batch& source, const BatchDraw& draw,
                                       Batch& batch) const noexcept
    {
        const auto found = std::find_if(batch.targets.begin(), batch.targets.end(),
                                        [](const BatchTarget& target)
        {
            return target.role == K_ROLE_TEACHER_INPUTS;
        });
        SA_FAIL_IF(found == batch.targets.end(), StatusCode::Incompatible,
                   "teacher_view: the batch holds no 'teacher_inputs'");

        // The student's transform writes every other role, so it must not see this one.
        BatchTarget view = std::move(*found);
        batch.targets.erase(found);
        const Status applied = student_->apply(source, draw, batch);
        batch.targets.push_back(std::move(view));
        SA_TRY(applied);

        const std::size_t bytes =
            static_cast<std::size_t>(source.inputs.num_elements) * sizeof(float);
        std::memcpy(batch.targets.back().values.data_as<float>(), source.inputs.data_as<float>(),
                    bytes);
        return Status();
    }
} // namespace SushiAI::Data
