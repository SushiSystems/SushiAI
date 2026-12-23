/**************************************************************************/
/* teacher_build.cpp                                                      */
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
 * @file teacher_build.cpp
 * @brief Builds the frozen teacher of a training file and binds the averaged one.
 * @author Mustafa Garip
 */

#include "teacher_build.hpp"

#include <algorithm>
#include <utility>

#include <SushiAI/config/model_config.hpp>
#include <SushiAI/execution/execution_backend.hpp>
#include <SushiAI/io/checkpoint.hpp>
#include <SushiAI/nn/node_registry.hpp>

namespace SushiAI
{
    namespace Apps
    {
        namespace
        {
            /** @brief A teacher that owns the model its evaluation step runs. */
            class FrozenTeacher final : public Train::Teacher
            {
                public:
                    /** @brief Takes the model; build() makes the step over it. */
                    FrozenTeacher(ExecutionBackend& backend, NN::ModelGraph model)
                        : model_(std::move(model)), pool_(backend.engine())
                    {

                    }

                    /** @brief Traces the model, loads @p spec's weights and builds the step. */
                    [[nodiscard]] Status build(ExecutionBackend& backend,
                                               const Config::TeacherSpec& spec,
                                               const Config::ModelSpec& model_spec,
                                               const Shape& batch_shape)
                    {
                        Train::GraphOptions options;
                        options.dtype = model_spec.input_dtype;
                        SA_TRY_ASSIGN(Train::TracedStep traced,
                                      Train::build_evaluation_graph(model_, batch_shape, options));
                        traced_.emplace(std::move(traced));
                        SA_TRY_ASSIGN(NN::ModelState state,
                                      NN::ModelState::create(backend.engine(), model_));
                        state_.emplace(std::move(state));
                        SA_TRY(IO::load_checkpoint(spec.weights, *state_));
                        SA_TRY_ASSIGN(step_, Train::EvaluationStep::make(backend, *traced_,
                                                                         *state_, pool_));
                        SA_TRY_ASSIGN(teacher_, Train::EvaluationTeacher::make(
                                                    *step_, traced_->outputs, spec.roles));
                        return Status();
                    }

                    [[nodiscard]] const std::vector<Data::TargetDescription>& targets()
                        const noexcept override
                    {
                        return teacher_->targets();
                    }

                    [[nodiscard]] Status fill(
                        const SushiBLAS::Tensor& inputs,
                        std::vector<Data::BatchTarget>& batch_targets) noexcept override
                    {
                        return teacher_->fill(inputs, batch_targets);
                    }

                private:
                    /// @brief The frozen model.
                    NN::ModelGraph model_;

                    /// @brief Its evaluation graph.
                    std::optional<Train::TracedStep> traced_;

                    /// @brief Its loaded parameters and buffers.
                    std::optional<NN::ModelState> state_;

                    /// @brief The pool of the step.
                    Graph::TensorPool pool_;

                    /// @brief The compiled forward pass.
                    std::unique_ptr<Train::EvaluationStep> step_;

                    /// @brief The roles over the step.
                    std::unique_ptr<Train::EvaluationTeacher> teacher_;
            };
        } // namespace

        Result<std::shared_ptr<Train::Teacher>> make_frozen_teacher(
            const Registries& registries, const Config::TeacherSpec& spec,
            ExecutionBackend& backend, const Shape& batch_shape)
        {
            SA_TRY_ASSIGN(const Config::ModelSpec model_spec, Config::load_model(spec.model));
            const Shape sample(SushiRuntime::span<const std::int64_t>(
                batch_shape.data() + 1, static_cast<std::size_t>(batch_shape.rank() - 1)));
            SA_FAIL_IF(model_spec.input_shape != sample, StatusCode::InvalidDescription,
                       "the teacher '{}' reads {}, but the student reads {}",
                       spec.model.string(), model_spec.input_shape.to_string(),
                       sample.to_string());
            SA_TRY_ASSIGN(NN::ModelGraph model,
                          NN::build_model(registries.nodes, model_spec));

            auto teacher = std::make_shared<FrozenTeacher>(backend, std::move(model));
            SA_TRY(SA_ANNOTATE(teacher->build(backend, spec, model_spec, batch_shape),
                               "the 'teacher' block"));
            return std::shared_ptr<Train::Teacher>(std::move(teacher));
        }

        Result<std::shared_ptr<Train::AveragedTeacher>> make_averaged_teacher(
            const Config::TeacherSpec& spec, const std::vector<Train::OutputShape>& outputs)
        {
            std::vector<Data::TargetDescription> targets;
            for (const Train::TeacherRole& role : spec.roles)
            {
                const auto found = role.second.empty() && outputs.size() == 1
                    ? outputs.begin()
                    : std::find_if(outputs.begin(), outputs.end(),
                                   [&](const Train::OutputShape& output)
                {
                    return output.name == role.second;
                });
                SA_FAIL_IF(found == outputs.end(), StatusCode::InvalidDescription,
                           "the averaged teacher's role '{}' names no output of the model",
                           role.first);
                const Shape sample(SushiRuntime::span<const std::int64_t>(
                    found->shape.data() + 1, static_cast<std::size_t>(found->shape.rank() - 1)));
                targets.push_back(
                    Data::TargetDescription{role.first, sample, DType::Float32, 0});
            }

            return std::make_shared<Train::AveragedTeacher>(std::move(targets));
        }

        StudentTeacher::StudentTeacher(ExecutionBackend& backend, Train::TracedStep traced)
            : traced_(std::move(traced)), pool_(backend.engine())
        {

        }

        Result<std::unique_ptr<StudentTeacher>> StudentTeacher::bind(
            ExecutionBackend& backend, Train::TracedStep traced, const NN::ModelState& state,
            const std::vector<Train::TeacherRole>& roles, Optim::EvaluationWeights& weights,
            Train::AveragedTeacher& teacher)
        {
            std::unique_ptr<StudentTeacher> made(
                new StudentTeacher(backend, std::move(traced)));
            SA_TRY_ASSIGN(made->step_, Train::EvaluationStep::make(backend, made->traced_, state,
                                                                   made->pool_));
            SA_TRY_ASSIGN(made->teacher_, Train::EvaluationTeacher::make(
                                              *made->step_, made->traced_.outputs, roles));
            teacher.bind(*made->teacher_, weights, backend);
            return std::move(made);
        }
    } // namespace Apps
} // namespace SushiAI
