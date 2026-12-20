/**************************************************************************/
/* update_gate.hpp                                                        */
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
 * @file update_gate.hpp
 * @brief Declares the interface of what tells a step's tasks to skip their update.
 * @author Mustafa Garip
 */

#pragma once

#include <SushiBLAS/tensor/tensor.hpp>

namespace SushiAI
{
    namespace Optim
    {
        /**
         * @class UpdateGate
         * @brief Tells the tasks of a step, and the host after it, whether the update is skipped.
         */
        class UpdateGate
        {
            public:
                virtual ~UpdateGate() = default;

                /**
                 * @brief Returns the one-element int64 count a task of the step reads.
                 * @return A tensor that outlives the step; a count that is not zero skips the
                 *         update of the replay that wrote it.
                 */
                [[nodiscard]] virtual const SushiBLAS::Tensor& overflow() const noexcept = 0;

                /** @brief Returns whether the last replay skipped its update. */
                [[nodiscard]] virtual bool last_step_skipped() const noexcept = 0;
        };

    } // namespace Optim
} // namespace SushiAI
