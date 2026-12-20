/**************************************************************************/
/* test_orthogonalizer.cpp                                                */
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
 * @file test_orthogonalizer.cpp
 * @brief Tests the named coefficient schedules of the Newton-Schulz iteration.
 * @author Mustafa Garip
 */

#include <cmath>
#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/optim/newton_schulz.hpp>
#include <SushiAI/optim/orthogonalizer.hpp>
#include <tolerance.hpp>

#include "muon_reference.hpp"

using namespace SushiAI;
using Optim::IterationCoefficients;

namespace
{
    /**
     * @brief Bounds the error of a coefficient: one is below 24 in magnitude, and dividing by
     * a product of the factor or by its power differs by fewer than eight of its roundoffs.
     */
    constexpr double K_COEFFICIENT_TOLERANCE = 256.0 * TestSupport::unit_roundoff<double>();

    /**
     * @brief Bounds how far eight rounds leave a singular value from 1: the composition is
     * published to converge on [0.001, 1], and its polynomials add roundoffs of double.
     */
    constexpr double K_CONVERGED_TOLERANCE = 1e-12;

    /** @brief Returns @p value after the first @p rounds rounds of the row @p type names. */
    double moved(std::string_view type, std::size_t rounds, double value)
    {
        const std::vector<IterationCoefficients> schedule =
            SushiAI::Test::require_value(Optim::make_orthogonalizer_schedule(type, rounds));

        for (const IterationCoefficients& round : schedule)
        {
            const double squared = value * value;
            value = round.a * value + round.b * squared * value
                  + round.c * squared * squared * value;
        }

        return value;
    }

    /** @brief Names a round of Polar Express by its index. */
    struct RoundRow
    {
        const char* name;  /**< What the row is called in a test's name. */
        std::size_t round; /**< The round, counted from 0. */
    };

    /** @brief Runs one round per row. */
    class Small_PolarExpressRound : public ::testing::TestWithParam<RoundRow>
    {

    };

    /** @brief Names a row's test by the row's own name. */
    std::string round_row_name(const ::testing::TestParamInfo<RoundRow>& info)
    {
        return info.param.name;
    }

    /** @brief Names a singular value a normalised matrix may hold. */
    struct SingularRow
    {
        const char* name; /**< What the row is called in a test's name. */
        double value;     /**< The singular value, in [0.001, 1]. */
    };

    /** @brief Runs one singular value per row. */
    class Small_PolarExpressConvergence : public ::testing::TestWithParam<SingularRow>
    {

    };

    /** @brief Names a row's test by the row's own name. */
    std::string singular_row_name(const ::testing::TestParamInfo<SingularRow>& info)
    {
        return info.param.name;
    }
} // namespace

/** @brief Tests that the table holds its two rows in the order of their names. */
TEST(Small_Orthogonalizer, TheTableHoldsTheTwoSchedules)
{
    ASSERT_EQ(Optim::K_ORTHOGONALIZER_REGISTRY.size(), 2u);
    EXPECT_EQ(Optim::K_ORTHOGONALIZER_REGISTRY[0].type, "newton_schulz");
    EXPECT_EQ(Optim::K_ORTHOGONALIZER_REGISTRY[1].type, "polar_express");
}

/** @brief Tests that every round of the static row takes the three static coefficients. */
TEST(Small_Orthogonalizer, TheStaticRowRepeatsItsCoefficients)
{
    const IterationCoefficients late = Optim::newton_schulz_round(40);

    EXPECT_EQ(late.a, 3.4445);
    EXPECT_EQ(late.b, -4.7750);
    EXPECT_EQ(late.c, 2.0315);
}

/**
 * @brief Tests that a round of Polar Express is the reference's triple, the first one divided
 *        once more by the factor the reference puts on the norm.
 */
TEST_P(Small_PolarExpressRound, ARoundIsTheReferenceTripleOverItsSafetyFactors)
{
    const std::size_t round = GetParam().round;
    const MuonTest::Triple listed = MuonTest::polar_express(round + 1)[round];
    const double norm_factor = round == 0 ? MuonTest::K_POLAR_SAFETY : 1.0;

    const IterationCoefficients stated = Optim::polar_express_round(round);

    EXPECT_NEAR(stated.a, listed.a / norm_factor, K_COEFFICIENT_TOLERANCE);
    EXPECT_NEAR(stated.b, listed.b / std::pow(norm_factor, 3), K_COEFFICIENT_TOLERANCE);
    EXPECT_NEAR(stated.c, listed.c / std::pow(norm_factor, 5), K_COEFFICIENT_TOLERANCE);
}

INSTANTIATE_TEST_SUITE_P(Rows, Small_PolarExpressRound,
                         ::testing::Values(RoundRow{"TheFirst", 0}, RoundRow{"TheSecond", 1},
                                           RoundRow{"TheFifth", 4}, RoundRow{"TheSeventh", 6},
                                           RoundRow{"TheEighth", 7}, RoundRow{"TheTwentieth", 19}),
                         round_row_name);

/** @brief Tests that eight rounds move a singular value of a normalised matrix to 1. */
TEST_P(Small_PolarExpressConvergence, EightRoundsMoveASingularValueToOne)
{
    EXPECT_NEAR(moved(Optim::K_POLAR_EXPRESS_TYPE, Optim::K_POLAR_EXPRESS_ROUNDS,
                      GetParam().value),
                1.0, K_CONVERGED_TOLERANCE);
}

INSTANTIATE_TEST_SUITE_P(Rows, Small_PolarExpressConvergence,
                         ::testing::Values(SingularRow{"TheSmallest", 0.001},
                                           SingularRow{"AHundredth", 0.01},
                                           SingularRow{"ATenth", 0.1}, SingularRow{"AHalf", 0.5},
                                           SingularRow{"One", 1.0}),
                         singular_row_name);

/** @brief Tests that a schedule lists one triple per round, in the order of the rounds. */
TEST(Small_Orthogonalizer, AScheduleListsItsRoundsInOrder)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::vector<IterationCoefficients> schedule,
                            Optim::make_orthogonalizer_schedule("polar_express", 3));

    ASSERT_EQ(schedule.size(), 3u);
    EXPECT_EQ(schedule[0].a, Optim::polar_express_round(0).a);
    EXPECT_EQ(schedule[1].b, Optim::polar_express_round(1).b);
    EXPECT_EQ(schedule[2].c, Optim::polar_express_round(2).c);
}

/** @brief Tests that a type no row names is refused with the rows that exist. */
TEST(Small_Orthogonalizer, AnUnknownTypeIsRefused)
{
    SA_EXPECT_FAILURE(Optim::make_orthogonalizer_schedule("cubic", 5),
                      StatusCode::InvalidDescription, "unknown orthogonalizer 'cubic'",
                      "'newton_schulz'", "'polar_express'");
}

/** @brief Tests that a schedule of no round is refused. */
TEST(Small_Orthogonalizer, NoRoundIsRefused)
{
    SA_EXPECT_FAILURE(Optim::make_orthogonalizer_schedule("newton_schulz", 0),
                      StatusCode::InvalidDescription, "'newton_schulz'", "at least one round");
}
