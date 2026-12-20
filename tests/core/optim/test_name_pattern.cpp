/**************************************************************************/
/* test_name_pattern.cpp                                                  */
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
 * @file test_name_pattern.cpp
 * @brief Tests the match of a parameter name against a pattern with '*' wildcards.
 * @author Mustafa Garip
 */

#include <string>
#include <vector>
#include <gtest/gtest.h>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/optim/name_pattern.hpp>

namespace
{
    using SushiAI::StatusCode;
    using SushiAI::Optim::check_name_pattern;
    using SushiAI::Optim::matches_any_pattern;
    using SushiAI::Optim::matches_name_pattern;

    /** @brief Names a pattern, a name and whether the name matches. */
    struct MatchRow
    {
        const char* name;    /**< Names the row in the test's name. */
        const char* pattern; /**< Holds the pattern. */
        const char* subject; /**< Holds the parameter name. */
        bool matches;        /**< Whether the name matches. */
    };

    /** @brief Runs one pattern and name per row. */
    class Small_NamePattern : public testing::TestWithParam<MatchRow> {};
} // namespace

/** @brief Tests that the pattern of the row matches its name exactly when the row says so. */
TEST_P(Small_NamePattern, TheWholeNameIsMatched)
{
    const MatchRow& row = GetParam();

    EXPECT_EQ(matches_name_pattern(row.pattern, row.subject), row.matches);
}

INSTANTIATE_TEST_SUITE_P(
    Rows, Small_NamePattern,
    testing::Values(
        MatchRow{"AnExactName", "head.weight", "head.weight", true},
        MatchRow{"AnExactNameIsNoPrefix", "head", "head.weight", false},
        MatchRow{"ATrailingWildcard", "backbone.*", "backbone.0.weight", true},
        MatchRow{"ATrailingWildcardKeepsItsDot", "backbone.*", "backbone2.weight", false},
        MatchRow{"ALeadingWildcard", "*.bias", "layers.3.bias", true},
        MatchRow{"ALeadingWildcardNeedsItsSuffix", "*.bias", "layers.3.weight", false},
        MatchRow{"AWildcardInTheMiddle", "layers.*.weight", "layers.3.proj.weight", true},
        MatchRow{"AWildcardTakesAnEmptyRun", "layers*", "layers", true},
        MatchRow{"TwoWildcardsBacktrack", "*.a.*.b", "x.a.y.a.z.b", true},
        MatchRow{"ALoneWildcardMatchesEveryName", "*", "anything.at.all", true},
        MatchRow{"ALoneWildcardMatchesAnEmptyName", "*", "", true},
        MatchRow{"AnEmptyPatternMatchesOnlyAnEmptyName", "", "weight", false},
        MatchRow{"TheCaseOfALetterCounts", "Head.*", "head.weight", false}),
    [](const testing::TestParamInfo<MatchRow>& info) { return std::string(info.param.name); });

/** @brief Tests that a name matching the second of two patterns matches the list. */
TEST(Small_NamePatternList, ANameThatMatchesOnePatternMatchesTheList)
{
    const std::vector<std::string> patterns{"embed.*", "*.position"};

    EXPECT_TRUE(matches_any_pattern(
        SushiRuntime::span<const std::string>(patterns.data(), patterns.size()),
        "encoder.position"));
}

/** @brief Tests that a name matching none of the patterns does not match the list. */
TEST(Small_NamePatternList, ANameThatMatchesNoPatternDoesNotMatchTheList)
{
    const std::vector<std::string> patterns{"embed.*", "*.position"};

    EXPECT_FALSE(matches_any_pattern(
        SushiRuntime::span<const std::string>(patterns.data(), patterns.size()),
        "layers.0.weight"));
}

/** @brief Tests that no name matches an empty list of patterns. */
TEST(Small_NamePatternList, NoNameMatchesAnEmptyList)
{
    EXPECT_FALSE(matches_any_pattern(SushiRuntime::span<const std::string>(), "weight"));
}

/** @brief Tests that an empty pattern is refused under the name it was given. */
TEST(Small_NamePatternCheck, AnEmptyPatternIsRefused)
{
    SA_EXPECT_FAILURE(check_name_pattern("", "rule 2"), StatusCode::InvalidDescription,
                      "rule 2 is empty", "'*'");
}

/** @brief Tests that a pattern of one character is accepted. */
TEST(Small_NamePatternCheck, APatternOfOneCharacterIsAccepted)
{
    SA_EXPECT_OK(check_name_pattern("*", "rule 2"));
}
