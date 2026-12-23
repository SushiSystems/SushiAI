/**************************************************************************/
/* composite_evaluation_weights.hpp                                       */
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
 * @file composite_evaluation_weights.hpp
 * @brief Declares the evaluation weights of a composite, those of its parts as one.
 * @author Mustafa Garip
 */

#pragma once

#include <utility>
#include <vector>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/optim/evaluation_weights.hpp>

namespace SushiAI
{
    class ExecutionBackend;

    namespace Optim
    {
        /**
         * @class CompositeEvaluationWeights
         * @brief Enters and leaves the evaluation weights of every part that keeps its own.
         */
        class CompositeEvaluationWeights final : public EvaluationWeights
        {
            public:
                /** @brief Holds @p parts, which outlive this object and are not null. */
                explicit CompositeEvaluationWeights(std::vector<EvaluationWeights*> parts) noexcept
                    : parts_(std::move(parts))
                {
                }

                [[nodiscard]] Status enter_evaluation(
                    ExecutionBackend& backend) noexcept override;

                [[nodiscard]] bool is_exchanged() const noexcept override;

                [[nodiscard]] Status leave_evaluation(
                    ExecutionBackend& backend) noexcept override;

            private:
                std::vector<EvaluationWeights*> parts_;
        };
    } // namespace Optim
} // namespace SushiAI
