/**************************************************************************/
/* record_initial_values.hpp                                              */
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
 * @file record_initial_values.hpp
 * @brief Fills the buffers an optimizer or accumulator holds before its first step.
 * @author Mustafa Garip
 */

#pragma once

#include <utility>

#include <SushiBLAS/random/random.hpp>
#include <SushiBLAS/tensor/tensor.hpp>

#include <SushiAI/execution/execution.hpp>
#include <SushiAI/execution/execution_backend.hpp>
#include <SushiAI/failure/status.hpp>

namespace SushiAI
{
    namespace Optim
    {
        /**
         * @brief Records and runs one set of tasks that gives buffers their first values.
         * @param pick Called once with a callable fill(tensor, value) and the recorder.
         * @return The failure of the recording or of the run, or success.
         */
        template<typename Pick>
        [[nodiscard]] Status record_initial_values(ExecutionBackend& backend,
                                                   Pick&& pick) noexcept
        {
            SushiBLAS::Engine& engine = backend.engine();
            return SushiAI::Detail::record_and_run(backend,
                                                   [&](SushiBLAS::TaskRecorder& recorder)
            {
                SushiBLAS::RandomOps random(recorder, engine.rng());
                auto fill = [&random](SushiBLAS::Tensor& buffer, double value)
                {
                    random.constant(buffer, value);
                };
                std::forward<Pick>(pick)(fill, recorder);
                return Status();
            });
        }

    } // namespace Optim
} // namespace SushiAI
