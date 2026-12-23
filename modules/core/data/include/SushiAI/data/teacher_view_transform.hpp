/**************************************************************************/
/* teacher_view_transform.hpp                                             */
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
 * @file teacher_view_transform.hpp
 * @brief Declares the batch transform that keeps a weak view for a teacher.
 * @author Mustafa Garip
 */

#pragma once

#include <memory>
#include <string_view>
#include <vector>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/data/batch_transform.hpp>

namespace SushiAI
{
    namespace Data
    {
        /**
         * @brief Gives the student the batch of another transform and keeps the batch as it was
         *        for the teacher, under the role "teacher_inputs".
         */
        class TeacherViewTransform final : public BatchTransform
        {
            public:
                /**
                 * @brief Builds the transform around the student's @p student.
                 * @return It, or InvalidDescription for a null transform.
                 */
                [[nodiscard]] static Result<std::unique_ptr<TeacherViewTransform>> make(
                    std::unique_ptr<BatchTransform> student) noexcept;

                [[nodiscard]] Result<std::vector<TargetDescription>> describe(
                    const InputDescription& input,
                    const std::vector<TargetDescription>& targets) const noexcept override;

                [[nodiscard]] Status apply(const Batch& source, const BatchDraw& draw,
                                           Batch& batch) const noexcept override;

                [[nodiscard]] std::string_view name() const noexcept override
                {
                    return "teacher_view";
                }

            private:
                /** @brief Stores a transform that make() has checked. */
                explicit TeacherViewTransform(std::unique_ptr<BatchTransform> student) noexcept;

                /// @brief Holds the transform of the student's view.
                std::unique_ptr<BatchTransform> student_;
        };
    } // namespace Data
} // namespace SushiAI
