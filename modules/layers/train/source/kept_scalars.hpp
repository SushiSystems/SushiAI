/**************************************************************************/
/* kept_scalars.hpp                                                       */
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
 * @file kept_scalars.hpp
 * @brief Declares the readers of one scalar a keeper of this module wrote into a run state.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <string_view>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/optim/run_state.hpp>

namespace SushiAI
{
    namespace Train
    {
        namespace Detail
        {
            /**
             * @brief Returns the count @p scalars hold under @p name.
             * @param key The training-file key whose run keeps the scalar, for the refusal.
             * @return Incompatible, naming both, for a scalar that is missing or a real number.
             */
            [[nodiscard]] Result<std::uint64_t> read_kept_count(
                SushiRuntime::span<const Optim::StateScalar> scalars, std::string_view name,
                std::string_view key) noexcept;

            /**
             * @brief Returns the real number @p scalars hold under @p name.
             * @param key The training-file key whose run keeps the scalar, for the refusal.
             * @return Incompatible, naming both, for a scalar that is missing or a count.
             */
            [[nodiscard]] Result<double> read_kept_real(
                SushiRuntime::span<const Optim::StateScalar> scalars, std::string_view name,
                std::string_view key) noexcept;
        } // namespace Detail
    } // namespace Train
} // namespace SushiAI
