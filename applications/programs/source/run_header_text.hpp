/**************************************************************************/
/* run_header_text.hpp                                                    */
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
 * @file run_header_text.hpp
 * @brief Declares the text the header of a training program prints for its update and model.
 * @author Mustafa Garip
 * @see applications/programs/README.md
 */

#pragma once

#include <cstdint>
#include <string>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/nn/model_state.hpp>

namespace SushiAI
{
    namespace Apps
    {
        /** @brief Returns what a header prints for an update over @p batches batches. */
        [[nodiscard]] std::string describe_update(std::int64_t batches);

        /** @brief Returns the scalars the parameters among @p entries hold. */
        [[nodiscard]] std::int64_t learnable_scalars(
            SushiRuntime::span<const NN::StateEntry> entries) noexcept;
    } // namespace Apps
} // namespace SushiAI
