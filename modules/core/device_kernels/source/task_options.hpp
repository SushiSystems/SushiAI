/**************************************************************************/
/* task_options.hpp                                                       */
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
 * @file task_options.hpp
 * @brief Defines the options the per-row kernels of this module are recorded with.
 * @author Mustafa Garip
 */

#pragma once

#include <SushiRuntime/core/determinism.hpp>
#include <SushiBLAS/engine/operation_options.hpp>

namespace SushiAI
{
    namespace DeviceKernels
    {
        namespace Detail
        {
            /** @brief Returns the options of a task that gives the same bits at every run. */
            inline SushiBLAS::OperationOptions repeatable(const char* name)
            {
                return SushiBLAS::OperationOptions{name, SushiRuntime::Determinism::Bitwise};
            }
        } // namespace Detail
    } // namespace DeviceKernels
} // namespace SushiAI
