/**************************************************************************/
/* omitted_entries.hpp                                                    */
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
 * @file omitted_entries.hpp
 * @brief Declares the draw of the state entries a checkpoint may leave out.
 * @author Mustafa Garip
 */

#pragma once

#include <string>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/execution/execution_backend.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/nn/init.hpp>
#include <SushiAI/nn/model_state.hpp>

namespace SushiAI
{
    namespace Apps
    {
        /**
         * @brief Draws @p state if the checkpoint loaded next may leave out entries of it, which
         *        then keep the drawn values: adapter entries, and those @p fresh names.
         * @param fresh The name patterns that load is given.
         * @return Success, or the failure of NN::initialize().
         */
        [[nodiscard]] Status draw_omitted_entries(ExecutionBackend& backend, NN::ModelState& state,
                                                  const NN::InitPolicy& initialisers = {},
                                                  SushiRuntime::span<const std::string> fresh = {});

    } // namespace Apps
} // namespace SushiAI
