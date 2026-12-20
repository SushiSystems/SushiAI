/**************************************************************************/
/* kept_scalars.cpp                                                       */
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
 * @file kept_scalars.cpp
 * @brief Reads one scalar a keeper of this module wrote into a run state.
 * @author Mustafa Garip
 */

#include "kept_scalars.hpp"

#include <variant>

#include <SushiLog/text/text_format.hpp>

#include <SushiAI/failure/status.hpp>

namespace SushiAI
{
    namespace Train
    {
        namespace Detail
        {
            namespace
            {
                /**
                 * @brief Returns the scalar @p scalars hold under @p name.
                 * @return Incompatible, naming @p name and @p key, when none does.
                 */
                [[nodiscard]] Result<const Optim::StateScalar*> find_kept(
                    SushiRuntime::span<const Optim::StateScalar> scalars, std::string_view name,
                    std::string_view key) noexcept
                {
                    const Optim::StateScalar* const held = Optim::find_scalar(scalars, name);
                    SA_FAIL_IF(held == nullptr, StatusCode::Incompatible,
                               "The run state does not hold '{}', which a run with '{}' in its "
                               "training file keeps; this run has the key and the saved one "
                               "had not",
                               name, key);

                    return held;
                }
            } // namespace

            Result<std::uint64_t> read_kept_count(
                SushiRuntime::span<const Optim::StateScalar> scalars, std::string_view name,
                std::string_view key) noexcept
            {
                SA_TRY_ASSIGN(const Optim::StateScalar* const held,
                              find_kept(scalars, name, key));

                const std::uint64_t* const count = std::get_if<std::uint64_t>(&held->value);
                SA_FAIL_IF(count == nullptr, StatusCode::Incompatible,
                           "The run state holds '{}' as a real number, but it is a count", name);

                return *count;
            }

            Result<double> read_kept_real(SushiRuntime::span<const Optim::StateScalar> scalars,
                                          std::string_view name, std::string_view key) noexcept
            {
                SA_TRY_ASSIGN(const Optim::StateScalar* const held,
                              find_kept(scalars, name, key));

                const double* const real = std::get_if<double>(&held->value);
                SA_FAIL_IF(real == nullptr, StatusCode::Incompatible,
                           "The run state holds '{}' as a count, but it is a real number", name);

                return *real;
            }
        } // namespace Detail
    } // namespace Train
} // namespace SushiAI
