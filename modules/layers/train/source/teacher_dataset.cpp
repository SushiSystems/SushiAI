/**************************************************************************/
/* teacher_dataset.cpp                                                    */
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
 * @file teacher_dataset.cpp
 * @brief Adds the teacher's roles to every batch of a dataset.
 * @author Mustafa Garip
 */

#include <SushiAI/train/teacher_dataset.hpp>

#include <algorithm>
#include <utility>

#include <SushiBLAS/engine/engine.hpp>

#include <SushiAI/allocation/allocation.hpp>
#include <SushiAI/data/roles.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiAI/shape/tensor_shape.hpp>
#include <SushiAI/train/steps.hpp>

namespace SushiAI
{
    namespace Train
    {
        namespace
        {
            /** @brief Returns whether @p targets states @p role. */
            [[nodiscard]] bool states(const std::vector<Data::TargetDescription>& targets,
                                      std::string_view role) noexcept
            {
                return Data::find_target(targets, role) != nullptr;
            }
        } // namespace

        Result<std::unique_ptr<TeacherDataset>> TeacherDataset::make(
            SushiBLAS::Engine& engine, std::unique_ptr<Data::Dataset> inner,
            std::shared_ptr<Teacher> teacher) noexcept
        {
            SA_FAIL_IF(inner == nullptr || teacher == nullptr, StatusCode::InvalidDescription,
                       "A teacher dataset needs a dataset and a teacher");

            return SushiAI::Detail::guard_value(
                SushiAI::Detail::SeamPhase::Allocate,
                [&]() -> Result<std::unique_ptr<TeacherDataset>>
            {
                std::vector<Data::TargetDescription> targets = inner->targets();
                targets.erase(std::remove_if(targets.begin(), targets.end(),
                                             [](const Data::TargetDescription& target)
                {
                    return target.role == Data::K_ROLE_TEACHER_INPUTS;
                }),
                              targets.end());
                for (const Data::TargetDescription& added : teacher->targets())
                {
                    SA_FAIL_IF(states(targets, added.role), StatusCode::InvalidDescription,
                               "The dataset '{}' already publishes '{}', which the teacher "
                               "fills",
                               inner->name(), added.role);
                    targets.push_back(added);
                }

                return std::unique_ptr<TeacherDataset>(new TeacherDataset(
                    engine, std::move(inner), std::move(teacher), std::move(targets)));
            });
        }

        TeacherDataset::TeacherDataset(SushiBLAS::Engine& engine,
                                       std::unique_ptr<Data::Dataset> inner,
                                       std::shared_ptr<Teacher> teacher,
                                       std::vector<Data::TargetDescription> targets) noexcept
            : engine_(&engine), inner_(std::move(inner)), teacher_(std::move(teacher)),
              targets_(std::move(targets))
        {

        }

        int64_t TeacherDataset::batch_size() const noexcept
        {
            return inner_->batch_size();
        }

        Shape TeacherDataset::sample_shape() const
        {
            return inner_->sample_shape();
        }

        DType TeacherDataset::sample_dtype() const noexcept
        {
            return inner_->sample_dtype();
        }

        std::size_t TeacherDataset::batch_count() const noexcept
        {
            return inner_->batch_count();
        }

        std::string_view TeacherDataset::name() const noexcept
        {
            return inner_->name();
        }

        void TeacherDataset::begin_epoch(std::int64_t epoch) const noexcept
        {
            Data::begin_epoch(*inner_, epoch);
        }

        void TeacherDataset::begin_run(std::int64_t epochs) const noexcept
        {
            Data::begin_run(*inner_, epochs);
        }

        Status TeacherDataset::read(std::size_t index, Data::Batch& batch) const
        {
            std::vector<Data::BatchTarget> held = detach(batch);
            SA_TRY(inner_->read(index, batch));
            return annotate(batch, std::move(held));
        }

        Status TeacherDataset::read_rows(std::size_t index, Data::RowRange rows,
                                         Data::Batch& batch) const
        {
            std::vector<Data::BatchTarget> held = detach(batch);
            SA_TRY(inner_->read_rows(index, rows, batch));
            return annotate(batch, std::move(held));
        }

        std::vector<Data::BatchTarget> TeacherDataset::detach(Data::Batch& batch) const
        {
            std::vector<Data::BatchTarget> held;
            for (auto target = batch.targets.begin(); target != batch.targets.end();)
            {
                if (!states(teacher_->targets(), target->role))
                {
                    ++target;
                    continue;
                }

                held.push_back(std::move(*target));
                target = batch.targets.erase(target);
            }

            return held;
        }

        Status TeacherDataset::annotate(Data::Batch& batch,
                                        std::vector<Data::BatchTarget> held) const
        {
            const std::int64_t rows = batch.inputs.shape[0];
            for (const Data::TargetDescription& added : teacher_->targets())
            {
                SA_TRY_ASSIGN(const Shape shape,
                              Train::batch_shape(rows, added.sample_shape));
                const auto kept = std::find_if(held.begin(), held.end(),
                                               [&](const Data::BatchTarget& target)
                {
                    return target.role == added.role && shape_of(target.values) == shape;
                });
                if (kept != held.end())
                {
                    batch.targets.push_back(std::move(*kept));
                    held.erase(kept);
                    continue;
                }

                SA_TRY_ASSIGN(SushiBLAS::Tensor values,
                              allocate_tensor(*engine_, shape, added.dtype, TensorAccess::Host));
                batch.targets.push_back(Data::BatchTarget{added.role, std::move(values)});
            }

            const Data::BatchTarget* const view =
                Data::find_target(batch.targets, Data::K_ROLE_TEACHER_INPUTS);
            return teacher_->fill(view != nullptr ? view->values : batch.inputs, batch.targets);
        }
    } // namespace Train
} // namespace SushiAI
