/**************************************************************************/
/* test_footprint_remedies.cpp                                            */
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
 * @file test_footprint_remedies.cpp
 * @brief Tests which changes to a training file a report suggests for a footprint.
 * @author Mustafa Garip
 * @see tests/applications/programs/source/test_footprint_remedies.md
 */

#include "footprint_remedies.hpp"

#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <SushiAI/config/train_config.hpp>
#include <SushiAI/config/value.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/memory_plan.hpp>

#include "run_footprint.hpp"

using namespace SushiAI;
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief Returns the value the JSON @p text spells. */
    Config::Value stated(const char* text)
    {
        return SaTest::require_value(Config::parse_json(text, "<test>"));
    }

    /** @brief Returns a footprint of 368 bytes of parameters and one arena of 2048 bytes. */
    Apps::RunFootprint with_an_arena()
    {
        Apps::RunFootprint footprint;
        footprint.parameters = 368;
        Graph::Arena arena;
        arena.bytes = 2048;
        footprint.arenas.push_back(arena);
        return footprint;
    }
} // namespace

/** @brief Tests that a footprint nothing can lower gets no remedy. */
TEST(Small_FootprintRemedies, AFootprintNothingLowersGetsNoRemedy)
{
    Apps::RunFootprint footprint;
    footprint.parameters = 368;
    footprint.gradients = 368;
    footprint.optimizer_state = 368;

    EXPECT_TRUE(Apps::suggest_remedies(footprint, Config::TrainSpec()).empty());
}

/** @brief Tests that an arena suggests a smaller batch and then half precision. */
TEST(Small_FootprintRemedies, AnArenaSuggestsASmallerBatchAndHalfPrecision)
{
    const std::vector<std::string> remedies =
        Apps::suggest_remedies(with_an_arena(), Config::TrainSpec());

    ASSERT_EQ(remedies.size(), 2u);
    EXPECT_NE(remedies[0].find("\"grad_accum_steps\""), std::string::npos) << remedies[0];
    EXPECT_NE(remedies[0].find("2.00 KiB (2048 bytes)"), std::string::npos) << remedies[0];
    EXPECT_NE(remedies[1].find("\"precision\": \"fp16\""), std::string::npos) << remedies[1];
}

/** @brief Tests that a file that states its precision is not told to state one. */
TEST(Small_FootprintRemedies, AFileThatStatesItsPrecisionIsNotToldToStateOne)
{
    Config::TrainSpec spec;
    spec.precision = stated(R"("fp16")");

    const std::vector<std::string> remedies = Apps::suggest_remedies(with_an_arena(), spec);

    ASSERT_EQ(remedies.size(), 1u);
    EXPECT_NE(remedies[0].find("\"grad_accum_steps\""), std::string::npos) << remedies[0];
}

/** @brief Tests that a file that keeps its column matrices is told to recompute them. */
TEST(Small_FootprintRemedies, AFileThatKeepsItsColumnMatricesIsToldToRecomputeThem)
{
    Config::TrainSpec spec;
    spec.rematerialise = stated(R"("off")");

    const std::vector<std::string> remedies =
        Apps::suggest_remedies(Apps::RunFootprint(), spec);

    ASSERT_EQ(remedies.size(), 1u);
    EXPECT_NE(remedies[0].find("\"rematerialise\": \"im2col\""), std::string::npos)
        << remedies[0];
}

/** @brief Tests that a file that already recomputes its column matrices gets no remedy. */
TEST(Small_FootprintRemedies, AFileThatRecomputesItsColumnMatricesGetsNoRemedy)
{
    Config::TrainSpec spec;
    spec.rematerialise = stated(R"("im2col")");

    EXPECT_TRUE(Apps::suggest_remedies(Apps::RunFootprint(), spec).empty());
}

/** @brief Tests that optimizer state above the parameters suggests a one-buffer optimizer. */
TEST(Small_FootprintRemedies, StateAboveTheParametersSuggestsAOneBufferOptimizer)
{
    Apps::RunFootprint footprint;
    footprint.parameters = 368;
    footprint.optimizer_state = 736;

    const std::vector<std::string> remedies =
        Apps::suggest_remedies(footprint, Config::TrainSpec());

    ASSERT_EQ(remedies.size(), 1u);
    EXPECT_NE(remedies[0].find("\"lion\""), std::string::npos) << remedies[0];
    EXPECT_NE(remedies[0].find("368 bytes less"), std::string::npos) << remedies[0];
}

/** @brief Tests that the average of a file is named with the bytes it holds. */
TEST(Small_FootprintRemedies, TheAverageOfAFileIsNamedWithItsBytes)
{
    Config::TrainSpec spec;
    spec.ema = stated(R"({"decay": 0.5})");
    Apps::RunFootprint footprint;
    footprint.kept_state = 368;

    const std::vector<std::string> remedies = Apps::suggest_remedies(footprint, spec);

    ASSERT_EQ(remedies.size(), 1u);
    EXPECT_EQ(remedies[0], "a run without \"ema\" holds 368 bytes less");
}

/** @brief Tests that kept state of a file without an average is no remedy. */
TEST(Small_FootprintRemedies, KeptStateOfAFileWithoutAnAverageIsNoRemedy)
{
    Apps::RunFootprint footprint;
    footprint.kept_state = 368;

    EXPECT_TRUE(Apps::suggest_remedies(footprint, Config::TrainSpec()).empty());
}
