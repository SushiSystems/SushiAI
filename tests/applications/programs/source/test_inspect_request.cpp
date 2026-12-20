/**************************************************************************/
/* test_inspect_request.cpp                                               */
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
 * @file test_inspect_request.cpp
 * @brief Tests how the command line of `sushiai inspect` is read into a request.
 * @author Mustafa Garip
 * @see tests/applications/programs/source/test_inspect_request.md
 */

#include "inspect_request.hpp"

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
    SushiAI::Result<Apps::InspectRequest> read(const std::vector<std::string_view>& words)
    {
        return Apps::read_inspect_request(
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
    class Small_InspectRequestRefusal : public ::testing::TestWithParam<RefusedLine>
    {

    };

    /** @brief Returns the name of a refused line. */
    std::string refused_line_name(const ::testing::TestParamInfo<RefusedLine>& info)
    {
        return info.param.name;
    }
} // namespace

/** @brief Tests that the verb 'model' and a file give a request for the model's state. */
TEST(Small_InspectRequest, TheVerbModelTakesAModelFile)
{
    SA_ASSERT_OK_AND_ASSIGN(const Apps::InspectRequest request, read({"model", "model.json"}));

    EXPECT_EQ(request.verb, Apps::InspectVerb::Model);
    EXPECT_EQ(request.file, "model.json");
    EXPECT_FALSE(request.budget_bytes.has_value());
}

/** @brief Tests that the verb 'training' and a file give a request for a dry run. */
TEST(Small_InspectRequest, TheVerbTrainingTakesATrainingFile)
{
    SA_ASSERT_OK_AND_ASSIGN(const Apps::InspectRequest request,
                            read({"training", "runs/train.json"}));

    EXPECT_EQ(request.verb, Apps::InspectVerb::Training);
    EXPECT_EQ(request.file, "runs/train.json");
    EXPECT_FALSE(request.budget_bytes.has_value());
}

/** @brief Tests that a budget in mebibytes is read as bytes, before or behind the file. */
TEST(Small_InspectRequest, ABudgetInMebibytesIsReadAsBytes)
{
    SA_ASSERT_OK_AND_ASSIGN(const Apps::InspectRequest behind,
                            read({"training", "train.json", "--budget-mib", "3"}));
    SA_ASSERT_OK_AND_ASSIGN(const Apps::InspectRequest before,
                            read({"training", "--budget-mib", "8192", "train.json"}));

    EXPECT_EQ(behind.budget_bytes, 3145728u);
    EXPECT_EQ(before.budget_bytes, 8589934592u);
    EXPECT_EQ(before.file, "train.json");
}

/** @brief Tests that a command line the program cannot read is refused by name. */
TEST_P(Small_InspectRequestRefusal, ALineTheProgramCannotReadIsRefused)
{
    SA_EXPECT_FAILURE(read(GetParam().words), StatusCode::InvalidDescription,
                      GetParam().needle);
}

INSTANTIATE_TEST_SUITE_P(
    Rows, Small_InspectRequestRefusal,
    ::testing::Values(
        RefusedLine{"NoWord", {}, "no verb was given; usage: sushiai inspect"},
        RefusedLine{"AnUnknownVerb", {"graph", "a.json"}, "'graph' is no verb of inspect"},
        RefusedLine{"NoFile", {"model"}, "no file was given"},
        RefusedLine{"TwoFiles", {"model", "a.json", "b.json"}, "'b.json' is a second file"},
        RefusedLine{"AnUnknownFlag", {"training", "a.json", "--bogus"},
                    "'--bogus' is no flag of inspect"},
        RefusedLine{"ABudgetForAModel", {"model", "a.json", "--budget-mib", "4"},
                    "'--budget-mib' belongs to 'inspect training'"},
        RefusedLine{"ABudgetWithoutAValue", {"training", "a.json", "--budget-mib"},
                    "'--budget-mib' names no value"},
        RefusedLine{"ASecondBudget", {"training", "a", "--budget-mib", "4", "--budget-mib", "8"},
                    "'--budget-mib' is given twice"},
        RefusedLine{"ABudgetOfZero", {"training", "a.json", "--budget-mib", "0"},
                    "a budget is a positive count of mebibytes"},
        RefusedLine{"ABudgetBelowZero", {"training", "a.json", "--budget-mib", "-4"},
                    "a budget is a positive count of mebibytes"},
        RefusedLine{"AFractionAsTheBudget", {"training", "a.json", "--budget-mib", "1.5"},
                    "the value of '--budget-mib' must be a whole number"},
        RefusedLine{"ABudgetPastACount", {"training", "a", "--budget-mib", "17592186044416"},
                    "a budget is a positive count of mebibytes"}),
    refused_line_name);
