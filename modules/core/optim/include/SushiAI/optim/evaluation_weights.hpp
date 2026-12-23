/**************************************************************************/
/* evaluation_weights.hpp                                                 */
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
 * @file evaluation_weights.hpp
 * @brief Declares the interface that puts the weights a model is evaluated with into its state.
 * @author Mustafa Garip
 */

#pragma once

#include <utility>

#include <SushiAI/failure/status.hpp>

namespace SushiAI
{
    class ExecutionBackend;

    namespace Optim
    {
        /**
         * @class EvaluationWeights
         * @brief Writes the weights a model is evaluated with into the tensors it trains, and
         *        the trained ones back.
         */
        class EvaluationWeights
        {
            public:
                virtual ~EvaluationWeights() = default;

                /**
                 * @brief Writes the evaluation weights into the tensors the model trains.
                 * @return InvalidDescription when they already hold them, or a run's failure.
                 */
                [[nodiscard]] virtual Status enter_evaluation(
                    ExecutionBackend& backend) noexcept = 0;

                /** @brief Returns whether the tensors hold the evaluation weights at present. */
                [[nodiscard]] virtual bool is_exchanged() const noexcept = 0;

                /**
                 * @brief Writes the trained weights back into the tensors.
                 * @return InvalidDescription when nothing was entered, or a run's failure.
                 */
                [[nodiscard]] virtual Status leave_evaluation(
                    ExecutionBackend& backend) noexcept = 0;
        };

        /**
         * @brief Runs @p work while the tensors of a model hold its evaluation weights.
         * @param weights Null runs @p work over the trained weights; weights the tensors
         *        already hold run @p work alone, so a call nests inside another.
         * @tparam Work Callable as Status().
         * @return The failure of the entry; else the failure of @p work, which does not keep
         *         the trained weights from being written back; else the failure of the exit.
         */
        template<typename Work>
        [[nodiscard]] Status with_evaluation_weights(EvaluationWeights* weights,
                                                     ExecutionBackend& backend, Work&& work)
        {
            if (weights == nullptr || weights->is_exchanged())
                return std::forward<Work>(work)();

            SA_TRY(weights->enter_evaluation(backend));
            const Status worked = std::forward<Work>(work)();
            const Status left = weights->leave_evaluation(backend);
            return worked.is_ok() ? left : worked;
        }

    } // namespace Optim
} // namespace SushiAI
