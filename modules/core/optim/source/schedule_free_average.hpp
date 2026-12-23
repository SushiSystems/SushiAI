/**************************************************************************/
/* schedule_free_average.hpp                                              */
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
 * @file schedule_free_average.hpp
 * @brief Declares the offset z - y, the averaging weight and the evaluation weights of a
 *        Schedule-Free optimizer.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <memory>
#include <vector>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/optim/evaluation_weights.hpp>
#include <SushiAI/optim/parameter_slot.hpp>
#include <SushiAI/optim/run_state.hpp>

namespace SushiAI
{
    class ExecutionBackend;

    namespace Optim
    {
        /**
         * @class ScheduleFreeAverage
         * @brief Keeps d = z - y of each slot, so that the averaged weights are
         *        x = y - d (1 - beta1) / beta1, and the weight c of each step's average.
         *
         * d starts at zeros, which is z = y, whatever the weights hold at the first step.
         */
        class ScheduleFreeAverage final : public EvaluationWeights
        {
            public:
                /**
                 * @brief Allocates and zeros the offset of every slot of @p slots.
                 * @param beta1 The momentum of the update, above 0 and below 1.
                 */
                [[nodiscard]] static Result<std::unique_ptr<ScheduleFreeAverage>> make(
                    ExecutionBackend& backend, const std::vector<ParameterSlot>& slots,
                    double beta1) noexcept;

                [[nodiscard]] Status enter_evaluation(
                    ExecutionBackend& backend) noexcept override;

                [[nodiscard]] bool is_exchanged() const noexcept override { return exchanged_; }

                [[nodiscard]] Status leave_evaluation(
                    ExecutionBackend& backend) noexcept override;

                /** @brief Returns the offset of slot @p index, which the update writes. */
                SushiBLAS::Tensor& offset(std::size_t index) noexcept { return offsets_[index]; }

                /**
                 * @brief Returns c = r^2 / sum r^2 of a step at @p rate, r being the largest
                 *        rate so far, and holds the sum until commit().
                 */
                [[nodiscard]] double prepare(double rate) noexcept;

                /** @brief Takes up the sum prepare() held, once its step applied. */
                void commit() noexcept;

                /** @brief Appends the offset of each slot, named behind the slot. */
                void append_tensors(std::vector<StateTensor>& tensors) const;

                /** @brief Appends the summed weights and the largest rate. */
                void append_scalars(std::vector<StateScalar>& scalars) const;

                /** @brief Restores what append_scalars() lists, which @p scalars holds. */
                void restore_scalars(SushiRuntime::span<const StateScalar> scalars) noexcept;

            private:
                /** @brief Holds the slots' handles, their offsets and the momentum ratio. */
                ScheduleFreeAverage(std::vector<ParameterSlot> slots,
                                    std::vector<SushiBLAS::Tensor> offsets,
                                    double ratio) noexcept;

                std::vector<ParameterSlot> slots_;
                std::vector<SushiBLAS::Tensor> offsets_;
                /** @brief The buffers x is swapped through, made at the first entry. */
                std::vector<SushiBLAS::Tensor> exchange_;
                double ratio_;
                double weight_sum_ = 0.0;
                double rate_maximum_ = 0.0;
                double prepared_sum_ = 0.0;
                double prepared_maximum_ = 0.0;
                bool exchanged_ = false;
        };
    } // namespace Optim
} // namespace SushiAI
