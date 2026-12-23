/**************************************************************************/
/* composite_evaluation_weights.cpp                                       */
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
 * @file composite_evaluation_weights.cpp
 * @brief Implements the evaluation weights of a composite, those of its parts as one.
 * @author Mustafa Garip
 */

#include "composite_evaluation_weights.hpp"

namespace SushiAI
{
    namespace Optim
    {
        Status CompositeEvaluationWeights::enter_evaluation(ExecutionBackend& backend) noexcept
        {
            for (EvaluationWeights* const part : parts_)
            {
                SA_TRY(part->enter_evaluation(backend));
            }

            return Status();
        }

        bool CompositeEvaluationWeights::is_exchanged() const noexcept
        {
            for (const EvaluationWeights* const part : parts_)
            {
                if (part->is_exchanged())
                    return true;
            }

            return false;
        }

        Status CompositeEvaluationWeights::leave_evaluation(ExecutionBackend& backend) noexcept
        {
            for (EvaluationWeights* const part : parts_)
            {
                SA_TRY(part->leave_evaluation(backend));
            }

            return Status();
        }
    } // namespace Optim
} // namespace SushiAI
