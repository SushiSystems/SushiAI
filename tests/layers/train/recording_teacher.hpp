/**************************************************************************/
/* recording_teacher.hpp                                                  */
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
 * @file recording_teacher.hpp
 * @brief Declares a teacher that doubles its inputs and writes down each call.
 * @author Mustafa Garip
 */

#pragma once

#include <string>
#include <vector>

#include <SushiAI/data/target.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/failure/check.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/train/teacher.hpp>

namespace SushiAI::Test
{
    /** @brief Writes twice the float32 [N, 2] inputs into "teacher_logits". */
    class RecordingTeacher final : public Train::Teacher
    {
        public:
            /** @brief Stores the trace each fill() appends "fill;" to, or null. */
            explicit RecordingTeacher(std::string* trace = nullptr) noexcept : trace_(trace)
            {

            }

            /** @brief Returns the one role, two float32 values per sample. */
            [[nodiscard]] const std::vector<Data::TargetDescription>& targets()
                const noexcept override
            {
                return targets_;
            }

            /** @brief Doubles @p inputs into the role of @p batch_targets. */
            [[nodiscard]] Status fill(
                const SushiBLAS::Tensor& inputs,
                std::vector<Data::BatchTarget>& batch_targets) noexcept override
            {
                if (trace_ != nullptr)
                    trace_->append("fill;");
                const Data::BatchTarget* const target =
                    Data::find_target(batch_targets, "teacher_logits");
                SA_FAIL_IF(target == nullptr, StatusCode::Incompatible, "no 'teacher_logits'");

                const float* const in = inputs.data_as<float>();
                float* const out = const_cast<float*>(target->values.data_as<float>());
                for (std::int64_t i = 0; i < inputs.num_elements; ++i)
                    out[i] = 2.0f * in[i];

                return Status();
            }

        private:
            /// @brief The trace appended to; may be null.
            std::string* trace_;

            /// @brief The one role.
            std::vector<Data::TargetDescription> targets_{
                Data::TargetDescription{"teacher_logits", Shape{2}, DType::Float32, 0}};
    };
} // namespace SushiAI::Test
