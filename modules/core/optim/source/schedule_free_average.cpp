/**************************************************************************/
/* schedule_free_average.cpp                                              */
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
 * @file schedule_free_average.cpp
 * @brief Implements the average a Schedule-Free optimizer keeps beside its iterates.
 * @author Mustafa Garip
 */

#include "schedule_free_average.hpp"

#include <algorithm>
#include <string>
#include <utility>
#include <variant>
#include <SushiBLAS/blas/blas.hpp>
#include <SushiAI/allocation/allocation.hpp>
#include <SushiAI/execution/execution.hpp>
#include <SushiAI/execution/execution_backend.hpp>
#include <SushiAI/seam/seam.hpp>

#include "record_initial_values.hpp"

namespace SushiAI
{
    namespace Optim
    {
        Result<std::unique_ptr<ScheduleFreeAverage>> ScheduleFreeAverage::make(
            ExecutionBackend& backend, const std::vector<ParameterSlot>& slots,
            double beta1) noexcept
        {
            std::vector<SushiBLAS::Tensor> offsets;
            SA_TRY(Detail::guard(Detail::SeamPhase::Allocate, [&]() -> Status
            {
                offsets.reserve(slots.size());
                for (const ParameterSlot& slot : slots)
                {
                    SA_TRY_ASSIGN(SushiBLAS::Tensor offset,
                                  allocate_like(backend.engine(), slot.parameter));
                    offsets.push_back(std::move(offset));
                }

                return Status();
            }));
            SA_TRY(record_initial_values(backend, [&](auto& fill, SushiBLAS::TaskRecorder&)
            {
                for (SushiBLAS::Tensor& offset : offsets)
                    fill(offset, 0.0);
            }));
            return Detail::guard_value(Detail::SeamPhase::Allocate, [&]()
            {
                return std::unique_ptr<ScheduleFreeAverage>(new ScheduleFreeAverage(
                    slots, std::move(offsets), (1.0 - beta1) / beta1));
            });
        }

        ScheduleFreeAverage::ScheduleFreeAverage(std::vector<ParameterSlot> slots,
                                                 std::vector<SushiBLAS::Tensor> offsets,
                                                 double ratio) noexcept
            : slots_(std::move(slots)), offsets_(std::move(offsets)), ratio_(ratio)
        {
        }

        Status ScheduleFreeAverage::enter_evaluation(ExecutionBackend& backend) noexcept
        {
            SA_FAIL_IF(exchanged_, StatusCode::InvalidDescription,
                       "The tensors of this Schedule-Free optimizer already hold their average");
            SA_TRY(Detail::guard(Detail::SeamPhase::Allocate, [&]() -> Status
            {
                for (std::size_t i = exchange_.size(); i < slots_.size(); ++i)
                {
                    SA_TRY_ASSIGN(SushiBLAS::Tensor buffer,
                                  allocate_like(backend.engine(), slots_[i].parameter));
                    exchange_.push_back(std::move(buffer));
                }

                return Status();
            }));
            SA_TRY(Detail::record_and_run(backend, [&](SushiBLAS::TaskRecorder& recorder)
            {
                SushiBLAS::BLASOps blas(recorder);
                for (std::size_t i = 0; i < slots_.size(); ++i)
                {
                    blas.copy(slots_[i].parameter, exchange_[i]);
                    blas.axpy(static_cast<float>(-ratio_), offsets_[i], exchange_[i]);
                    blas.swap(slots_[i].parameter, exchange_[i]);
                }

                return Status();
            }));
            exchanged_ = true;
            return Status();
        }

        Status ScheduleFreeAverage::leave_evaluation(ExecutionBackend& backend) noexcept
        {
            SA_FAIL_IF(!exchanged_, StatusCode::InvalidDescription,
                       "The tensors of this Schedule-Free optimizer hold their own values; no "
                       "evaluation was entered");
            SA_TRY(Detail::record_and_run(backend, [&](SushiBLAS::TaskRecorder& recorder)
            {
                SushiBLAS::BLASOps blas(recorder);
                for (std::size_t i = 0; i < slots_.size(); ++i)
                    blas.swap(slots_[i].parameter, exchange_[i]);
                return Status();
            }));
            exchanged_ = false;
            return Status();
        }

        double ScheduleFreeAverage::prepare(double rate) noexcept
        {
            prepared_maximum_ = std::max(rate_maximum_, rate);
            const double weight = prepared_maximum_ * prepared_maximum_;
            prepared_sum_ = weight_sum_ + weight;
            return prepared_sum_ > 0.0 ? weight / prepared_sum_ : 0.0;
        }

        void ScheduleFreeAverage::commit() noexcept
        {
            weight_sum_ = prepared_sum_;
            rate_maximum_ = prepared_maximum_;
        }

        void ScheduleFreeAverage::append_tensors(std::vector<StateTensor>& tensors) const
        {
            for (std::size_t i = 0; i < slots_.size(); ++i)
                tensors.push_back(StateTensor{
                    slots_[i].name + std::string(K_SCHEDULE_FREE_OFFSET_ROLE), offsets_[i]});
        }

        void ScheduleFreeAverage::append_scalars(std::vector<StateScalar>& scalars) const
        {
            scalars.push_back(
                StateScalar{std::string(K_SCHEDULE_FREE_WEIGHT_SUM_STATE), weight_sum_});
            scalars.push_back(
                StateScalar{std::string(K_SCHEDULE_FREE_RATE_MAXIMUM_STATE), rate_maximum_});
        }

        void ScheduleFreeAverage::restore_scalars(
            SushiRuntime::span<const StateScalar> scalars) noexcept
        {
            weight_sum_ = std::get<double>(
                find_scalar(scalars, K_SCHEDULE_FREE_WEIGHT_SUM_STATE)->value);
            rate_maximum_ = std::get<double>(
                find_scalar(scalars, K_SCHEDULE_FREE_RATE_MAXIMUM_STATE)->value);
        }
    } // namespace Optim
} // namespace SushiAI
