/**************************************************************************/
/* teacher_build.hpp                                                      */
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
 * @file teacher_build.hpp
 * @brief Declares the teachers a training run builds: a frozen model and the averaged student.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <SushiAI/config/train_config.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/nn/model_graph.hpp>
#include <SushiAI/nn/model_state.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/train/averaged_teacher.hpp>
#include <SushiAI/train/evaluation_step.hpp>
#include <SushiAI/train/evaluation_teacher.hpp>
#include <SushiAI/train/steps.hpp>

#include "registries.hpp"

namespace SushiAI
{
    class ExecutionBackend;

    namespace Apps
    {
        /**
         * @brief Builds the frozen teacher of @p spec over batches of @p batch_shape.
         * @param batch_shape The input of the student, batch first; the teacher reads the same.
         * @return The teacher, which owns its model, weights and step; or the failure of the
         *         model file, the weights, the trace or an output.
         */
        [[nodiscard]] Result<std::shared_ptr<Train::Teacher>> make_frozen_teacher(
            const Registries& registries, const Config::TeacherSpec& spec,
            ExecutionBackend& backend, const Shape& batch_shape);

        /**
         * @brief Builds the averaged teacher of @p spec before the average exists.
         * @param outputs The published outputs of the student with their shapes, batch first.
         * @return The teacher, or InvalidDescription for an output the student lacks.
         */
        [[nodiscard]] Result<std::shared_ptr<Train::AveragedTeacher>> make_averaged_teacher(
            const Config::TeacherSpec& spec, const std::vector<Train::OutputShape>& outputs);

        /**
         * @class StudentTeacher
         * @brief The evaluation step over the student that an averaged teacher runs.
         */
        class StudentTeacher final
        {
            public:
                /**
                 * @brief Builds the step over @p traced and @p state and binds @p teacher to it.
                 * @param weights The average of @p state; it outlives the returned object.
                 */
                [[nodiscard]] static Result<std::unique_ptr<StudentTeacher>> bind(
                    ExecutionBackend& backend, Train::TracedStep traced,
                    const NN::ModelState& state, const std::vector<Train::TeacherRole>& roles,
                    Optim::EvaluationWeights& weights, Train::AveragedTeacher& teacher);

                StudentTeacher(const StudentTeacher&) = delete;
                StudentTeacher& operator=(const StudentTeacher&) = delete;
                StudentTeacher(StudentTeacher&&) = delete;
                StudentTeacher& operator=(StudentTeacher&&) = delete;
                ~StudentTeacher() = default;

            private:
                /** @brief Takes the trace; bind() fills the step. */
                StudentTeacher(ExecutionBackend& backend, Train::TracedStep traced);

                /// @brief The evaluation graph of the student.
                Train::TracedStep traced_;

                /// @brief The pool of the step.
                Graph::TensorPool pool_;

                /// @brief The compiled forward pass over the student's state.
                std::unique_ptr<Train::EvaluationStep> step_;

                /// @brief The roles over the step.
                std::unique_ptr<Train::EvaluationTeacher> teacher_;
        };
    } // namespace Apps
} // namespace SushiAI
