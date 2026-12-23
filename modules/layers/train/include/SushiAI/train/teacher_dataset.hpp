/**************************************************************************/
/* teacher_dataset.hpp                                                    */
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
 * @file teacher_dataset.hpp
 * @brief Declares a dataset whose batches carry what a teacher computes from them.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <memory>
#include <string_view>
#include <vector>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/data/dataset.hpp>
#include <SushiAI/data/epoch.hpp>
#include <SushiAI/train/teacher.hpp>

namespace SushiBLAS
{
    class Engine;
}

namespace SushiAI
{
    namespace Train
    {
        /**
         * @brief Reads another dataset and adds the roles of a teacher to every batch.
         *
         * The teacher reads "teacher_inputs" when a batch holds it and the inputs otherwise;
         * "teacher_inputs" is not listed in targets(). The teacher runs on the reading thread.
         */
        class TeacherDataset final : public Data::Dataset, public Data::EpochAware
        {
            public:
                /**
                 * @brief Builds the dataset over @p inner and @p teacher, which other datasets
                 *        may share.
                 * @param engine Allocates the teacher's roles; it outlives the dataset.
                 * @return It, or InvalidDescription for a role @p inner already publishes.
                 */
                [[nodiscard]] static Result<std::unique_ptr<TeacherDataset>> make(
                    SushiBLAS::Engine& engine, std::unique_ptr<Data::Dataset> inner,
                    std::shared_ptr<Teacher> teacher) noexcept;

                [[nodiscard]] int64_t batch_size() const noexcept override;

                [[nodiscard]] Shape sample_shape() const override;

                [[nodiscard]] DType sample_dtype() const noexcept override;

                [[nodiscard]] const std::vector<Data::TargetDescription>& targets()
                    const noexcept override
                {
                    return targets_;
                }

                [[nodiscard]] std::size_t batch_count() const noexcept override;

                [[nodiscard]] Status read(std::size_t index, Data::Batch& batch) const override;

                [[nodiscard]] Status read_rows(std::size_t index, Data::RowRange rows,
                                               Data::Batch& batch) const override;

                [[nodiscard]] std::string_view name() const noexcept override;

                void begin_epoch(std::int64_t epoch) const noexcept override;

                void begin_run(std::int64_t epochs) const noexcept override;

            private:
                /** @brief Stores parts that make() has checked. */
                TeacherDataset(SushiBLAS::Engine& engine, std::unique_ptr<Data::Dataset> inner,
                               std::shared_ptr<Teacher> teacher,
                               std::vector<Data::TargetDescription> targets) noexcept;

                /** @brief Moves the teacher's roles out of @p batch, so it is inner's again. */
                [[nodiscard]] std::vector<Data::BatchTarget> detach(Data::Batch& batch) const;

                /** @brief Adds the teacher's roles to @p batch, reusing @p held, and fills them. */
                [[nodiscard]] Status annotate(Data::Batch& batch,
                                              std::vector<Data::BatchTarget> held) const;

                /// @brief Allocates the teacher's roles.
                SushiBLAS::Engine* engine_;

                /// @brief Holds the batches read.
                std::unique_ptr<Data::Dataset> inner_;

                /// @brief Holds the teacher.
                std::shared_ptr<Teacher> teacher_;

                /// @brief Holds the roles a batch publishes.
                std::vector<Data::TargetDescription> targets_;
        };
    } // namespace Train
} // namespace SushiAI
