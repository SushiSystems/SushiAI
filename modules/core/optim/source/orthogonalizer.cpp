/**************************************************************************/
/* orthogonalizer.cpp                                                     */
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
 * @file orthogonalizer.cpp
 * @brief Implements the named coefficient schedules of the Newton-Schulz iteration.
 * @author Mustafa Garip
 */

#include <SushiAI/optim/orthogonalizer.hpp>

#include <SushiAI/config/registry.hpp>
#include <SushiAI/failure/check.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/seam/seam.hpp>

namespace SushiAI
{
    namespace Optim
    {
        namespace
        {
            /** @brief Holds the triples of Polar Express before any safety factor. */
            constexpr std::array<IterationCoefficients, K_POLAR_EXPRESS_ROUNDS> K_POLAR_EXPRESS = {
                IterationCoefficients{8.28721201814563, -23.595886519098837, 17.300387312530933},
                IterationCoefficients{4.107059111542203, -2.9478499167379106, 0.5448431082926601},
                IterationCoefficients{3.9486908534822946, -2.908902115962949, 0.5518191394370137},
                IterationCoefficients{3.3184196573706015, -2.488488024314874, 0.51004894012372},
                IterationCoefficients{2.300652019954817, -1.6689039845747493, 0.4188073119525673},
                IterationCoefficients{1.891301407787398, -1.2679958271945868, 0.37680408948524835},
                IterationCoefficients{1.8750014808534479, -1.2500016453999487, 0.3750001645474248},
                IterationCoefficients{1.875, -1.25, 0.375},
            };
        } // namespace

        IterationCoefficients newton_schulz_round(std::size_t) noexcept
        {
            return IterationCoefficients{K_NEWTON_SCHULZ_A, K_NEWTON_SCHULZ_B, K_NEWTON_SCHULZ_C};
        }

        IterationCoefficients polar_express_round(std::size_t round) noexcept
        {
            const std::size_t last = K_POLAR_EXPRESS_ROUNDS - 1;

            if (round >= last)
                return K_POLAR_EXPRESS[last];

            // The first round divides once more, for the factor the reference puts on the norm.
            const double safety = round == 0 ? K_POLAR_EXPRESS_SAFETY * K_POLAR_EXPRESS_SAFETY
                                             : K_POLAR_EXPRESS_SAFETY;
            const double cubed = safety * safety * safety;
            const IterationCoefficients& stated = K_POLAR_EXPRESS[round];

            return IterationCoefficients{stated.a / safety, stated.b / cubed,
                                         stated.c / (cubed * safety * safety)};
        }

        Result<std::vector<IterationCoefficients>> make_orthogonalizer_schedule(
            std::string_view type, std::size_t rounds) noexcept
        {
            SA_TRY_ASSIGN(const OrthogonalizerEntry& entry,
                          Config::find_entry(K_ORTHOGONALIZER_REGISTRY, type, "orthogonalizer"));
            SA_FAIL_IF(rounds == 0, StatusCode::InvalidDescription,
                       "An orthogonalizer runs at least one round; '{}' was asked for none",
                       type);

            return Detail::guard_value(Detail::SeamPhase::Allocate, [&]()
            {
                std::vector<IterationCoefficients> schedule;
                schedule.reserve(rounds);

                for (std::size_t round = 0; round < rounds; ++round)
                    schedule.push_back(entry.round(round));

                return schedule;
            });
        }
    } // namespace Optim
} // namespace SushiAI
