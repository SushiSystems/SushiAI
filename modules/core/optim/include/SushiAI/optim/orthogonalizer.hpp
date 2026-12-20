/**************************************************************************/
/* orthogonalizer.hpp                                                     */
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
 * @file orthogonalizer.hpp
 * @brief Declares the coefficient schedules a Newton-Schulz iteration may be given, by name.
 * @author Mustafa Garip
 * @see docs/design/TRAINING_ENGINE/OPTIMIZERS_AND_SCHEDULES.md
 */

#pragma once

#include <array>
#include <cstddef>
#include <string_view>
#include <vector>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/optim/newton_schulz.hpp>

namespace SushiAI
{
    namespace Optim
    {
        /** @brief Names the rounds that all take K_NEWTON_SCHULZ_A, _B and _C. */
        inline constexpr std::string_view K_NEWTON_SCHULZ_TYPE = "newton_schulz";

        /** @brief Names the rounds that take the triples of Polar Express, one per round. */
        inline constexpr std::string_view K_POLAR_EXPRESS_TYPE = "polar_express";

        /** @brief Holds how many triples Polar Express states before its last one repeats. */
        inline constexpr std::size_t K_POLAR_EXPRESS_ROUNDS = 8;

        /** @brief Holds what Polar Express divides the norm and every triple but the last by. */
        inline constexpr double K_POLAR_EXPRESS_SAFETY = 1.01;

        /** @brief Returns the static coefficients, whatever @p round. */
        [[nodiscard]] IterationCoefficients newton_schulz_round(std::size_t round) noexcept;

        /**
         * @brief Returns the coefficients of round @p round of Polar Express.
         *
         * The first round also divides by the safety factor of the norm, so the matrix it
         * reads is divided by its Frobenius norm alone. From the last stated round on the
         * triple is (1.875, -1.25, 0.375).
         */
        [[nodiscard]] IterationCoefficients polar_express_round(std::size_t round) noexcept;

        /**
         * @struct OrthogonalizerEntry
         * @brief One row of @ref K_ORTHOGONALIZER_REGISTRY.
         */
        struct OrthogonalizerEntry
        {
            /** @brief The name a configuration file spells. */
            std::string_view type;

            /** @brief What gives the coefficients of a round, counted from 0. */
            IterationCoefficients (*round)(std::size_t) noexcept;
        };

        /** @brief Every coefficient schedule a configuration file may name. */
        inline constexpr std::array<OrthogonalizerEntry, 2> K_ORTHOGONALIZER_REGISTRY = {
            OrthogonalizerEntry{K_NEWTON_SCHULZ_TYPE, &newton_schulz_round},
            OrthogonalizerEntry{K_POLAR_EXPRESS_TYPE, &polar_express_round},
        };

        /**
         * @brief Lists the coefficients of the first @p rounds rounds of the row @p type names.
         * @return The schedule, or InvalidDescription for a type no row names and for no round.
         */
        [[nodiscard]] Result<std::vector<IterationCoefficients>> make_orthogonalizer_schedule(
            std::string_view type, std::size_t rounds) noexcept;
    } // namespace Optim
} // namespace SushiAI
