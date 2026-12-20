/**************************************************************************/
/* test_rate_find_request.cpp                                             */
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
 * @file test_rate_find_request.cpp
 * @brief Tests how the command line of `sushiai lr-find` is read into a sweep.
 * @author Mustafa Garip
 * @see tests/applications/programs/source/test_rate_find_request.md
 */

#include "rate_find_request.hpp"

#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>

using SushiAI::StatusCode;
namespace Apps = SushiAI::Apps;

namespace
{
    /** @brief Reads @p words as the words behind the program name. */
    SushiAI::Result<Apps::RateFindRequest> read(const std::vector<std::string_view>& words)
    {
        return Apps::read_rate_find_request(
            SushiRuntime::span<const std::string_view>(words.data(), words.size()));
    }

    /** @brief Names a command line that is refused and what the refusal says. */
    struct RefusedLine
    {
        const char* name;                    /**< What the row is called in a test's name. */
        std::vector<std::string_view> words; /**< The words behind the program name. */
        const char* needle;                  /**< What the refusal names. */
    };

    /** @brief Provides the rows of the refused command lines. */
    class Small_RateFindRequestRefusal : public ::testing::TestWithParam<RefusedLine>
    {

    };

    /** @brief Returns the name of a refused line. */
    std::string refused_line_name(const ::testing::TestParamInfo<RefusedLine>& info)
    {
        return info.param.name;
    }
} // namespace

/** @brief Tests that a line of one file keeps the default sweep. */
TEST(Small_RateFindRequest, ABareFileKeepsTheDefaultSweep)
{
    SA_ASSERT_OK_AND_ASSIGN(const Apps::RateFindRequest request, read({"train.json"}));

    EXPECT_EQ(request.train_file, "train.json");
    EXPECT_EQ(request.sweep.min_rate, 1e-7);
    EXPECT_EQ(request.sweep.max_rate, 10.0);
    EXPECT_EQ(request.sweep.steps, 100);
    EXPECT_EQ(request.sweep.smoothing, 0.98);
    EXPECT_EQ(request.sweep.stop_factor, 4.0);
}

/** @brief Tests that each flag sets the option it names. */
TEST(Small_RateFindRequest, EveryFlagSetsItsOption)
{
    SA_ASSERT_OK_AND_ASSIGN(const Apps::RateFindRequest request,
                            read({"train.json", "--min-rate", "1e-5", "--max-rate", "0.5",
                                  "--steps", "50", "--smoothing", "0.75", "--stop-factor",
                                  "8"}));

    EXPECT_EQ(request.sweep.min_rate, 1e-5);
    EXPECT_EQ(request.sweep.max_rate, 0.5);
    EXPECT_EQ(request.sweep.steps, 50);
    EXPECT_EQ(request.sweep.smoothing, 0.75);
    EXPECT_EQ(request.sweep.stop_factor, 8.0);
}

/** @brief Tests that a flag may stand before the file. */
TEST(Small_RateFindRequest, AFlagMayStandBeforeTheFile)
{
    SA_ASSERT_OK_AND_ASSIGN(const Apps::RateFindRequest request,
                            read({"--steps", "7", "runs/train.json"}));

    EXPECT_EQ(request.train_file, "runs/train.json");
    EXPECT_EQ(request.sweep.steps, 7);
}

/** @brief Tests that a whole number is read as a rate and a negative one as the value. */
TEST(Small_RateFindRequest, AWholeAndANegativeNumberAreReadAsValues)
{
    SA_ASSERT_OK_AND_ASSIGN(const Apps::RateFindRequest request,
                            read({"train.json", "--max-rate", "2", "--min-rate", "-1"}));

    EXPECT_EQ(request.sweep.max_rate, 2.0);
    EXPECT_EQ(request.sweep.min_rate, -1.0);
}

/** @brief Tests that a command line the program cannot read is refused by name. */
TEST_P(Small_RateFindRequestRefusal, ALineTheProgramCannotReadIsRefused)
{
    SA_EXPECT_FAILURE(read(GetParam().words), StatusCode::InvalidDescription,
                      GetParam().needle);
}

INSTANTIATE_TEST_SUITE_P(
    Rows, Small_RateFindRequestRefusal,
    ::testing::Values(
        RefusedLine{"NoFile", {"--steps", "5"}, "no training file was given; usage: sushiai"},
        RefusedLine{"TwoFiles", {"a.json", "b.json"}, "'b.json' is a second training file"},
        RefusedLine{"AnUnknownFlag", {"a.json", "--bogus"}, "'--bogus' is no flag of lr-find"},
        RefusedLine{"AFlagWithoutAValue", {"a.json", "--steps"}, "'--steps' names no value"},
        RefusedLine{"AFlagGivenTwice", {"a.json", "--steps", "5", "--steps", "6"},
                    "'--steps' is given twice"},
        RefusedLine{"AFractionAsTheSteps", {"a.json", "--steps", "1.5"},
                    "the value of '--steps' must be a whole number"},
        RefusedLine{"ARateThatIsNoNumber", {"a.json", "--min-rate", "\"low\""},
                    "the value of '--min-rate' must be a number"}),
    refused_line_name);
