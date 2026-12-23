/**************************************************************************/
/* transformed_dataset.cpp                                                */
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
 * @file transformed_dataset.cpp
 * @brief Implements the read of a source batch and its rewrite into the caller's.
 * @author Mustafa Garip
 */

#include <SushiAI/data/transformed_dataset.hpp>

#include <utility>

#include <SushiAI/seam/seam.hpp>
#include <SushiAI/data/materialised_dataset.hpp>

namespace SushiAI
{
    namespace Data
    {
        Result<std::unique_ptr<TransformedDataset>> TransformedDataset::make(
            std::unique_ptr<Dataset> inner, std::unique_ptr<BatchTransform> transform,
            SushiBLAS::Engine& engine, std::uint64_t seed) noexcept
        {
            SA_FAIL_IF(inner == nullptr || transform == nullptr, StatusCode::InvalidDescription,
                       "A transformed dataset needs a dataset and a transform");
            SA_TRY_ASSIGN(std::vector<TargetDescription> targets,
                          transform->describe(describe_input(*inner), inner->targets()));

            return Detail::guard_value(Detail::SeamPhase::Allocate, [&]()
            {
                return std::unique_ptr<TransformedDataset>(new TransformedDataset(
                    std::move(inner), std::move(transform), std::move(targets), engine, seed));
            });
        }

        TransformedDataset::TransformedDataset(std::unique_ptr<Dataset> inner,
                                               std::unique_ptr<BatchTransform> transform,
                                               std::vector<TargetDescription> targets,
                                               SushiBLAS::Engine& engine,
                                               std::uint64_t seed) noexcept
            : inner_(std::move(inner)), transform_(std::move(transform)),
              targets_(std::move(targets)), engine_(&engine), seed_(seed)
        {

        }

        int64_t TransformedDataset::batch_size() const noexcept
        {
            return inner_->batch_size();
        }

        Shape TransformedDataset::sample_shape() const
        {
            return inner_->sample_shape();
        }

        DType TransformedDataset::sample_dtype() const noexcept
        {
            return inner_->sample_dtype();
        }

        const std::vector<TargetDescription>& TransformedDataset::targets() const noexcept
        {
            return targets_;
        }

        std::size_t TransformedDataset::batch_count() const noexcept
        {
            return inner_->batch_count();
        }

        std::string_view TransformedDataset::name() const noexcept
        {
            return inner_->name();
        }

        Status TransformedDataset::read(std::size_t index, Batch& batch) const
        {
            std::unique_ptr<Batch> source;
            {
                const std::lock_guard<std::mutex> lock(mutex_);
                if (!idle_.empty())
                {
                    source = std::move(idle_.back());
                    idle_.pop_back();
                }
            }
            if (source == nullptr)
                source = std::make_unique<Batch>();

            SA_TRY(inner_->read(index, *source));
            const int64_t rows = source->inputs.shape[0];
            SA_TRY(prepare_batch(*engine_, rows, describe_input(*inner_), targets_, batch));

            const BatchDraw draw{seed_, epoch_.load(), epochs_.load(), index};
            SA_TRY(transform_->apply(*source, draw, batch));

            const std::lock_guard<std::mutex> lock(mutex_);
            idle_.push_back(std::move(source));
            return Status();
        }

        Status TransformedDataset::read_rows(std::size_t index, RowRange rows,
                                             Batch& batch) const
        {
            SA_TRY(check_rows(*this, index, rows));

            Batch whole;
            SA_TRY(read(index, whole));
            return share_rows(whole, rows, batch);
        }

        void TransformedDataset::begin_epoch(std::int64_t epoch) const noexcept
        {
            epoch_.store(epoch);
            Data::begin_epoch(*inner_, epoch);
        }

        void TransformedDataset::begin_run(std::int64_t epochs) const noexcept
        {
            epochs_.store(epochs);
            Data::begin_run(*inner_, epochs);
        }
    } // namespace Data
} // namespace SushiAI
