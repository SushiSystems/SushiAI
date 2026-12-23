/**************************************************************************/
/* test_command_line.cpp                                                  */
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
 * @file test_command_line.cpp
 * @brief Tests read_command_line, the one reader of the flags of the programs.
 * @author Mustafa Garip
 */

#include <string_view>
#include <vector>

#include <gtest/gtest.h>

#include <SushiAI/failure_expectations/status_expectations.hpp>

#include "command_line.hpp"

using namespace SushiAI;

namespace
{
    /** @brief A switch and two valued flags, one of them with a short form. */
    constexpr Apps::FlagRule K_FLAGS[] = {
        {"--force", {}, {}},
        {"--output", "-o", "file"},
        {"--name", {}, "stem"},
    };

    /** @brief Reads @p words under K_FLAGS. */
    Result<std::vector<Apps::CommandWord>> read(const std::vector<std::string_view>& words)
    {
        const Apps::CommandSyntax syntax{"tool", "usage: tool <file>", K_FLAGS};
        return Apps::read_command_line({words.data(), words.size()}, syntax);
    }
} // namespace

/** @brief Tests that flags, values and positional words come back in the order typed. */
TEST(Small_CommandLine, ReadsFlagsAndPositionalWordsInOrder)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::vector<Apps::CommandWord> words,
                            read({"a", "-o", "-b", "--force", "--force", "-"}));

    ASSERT_EQ(words.size(), 5u);
    EXPECT_EQ(words[0].flag, "");
    EXPECT_EQ(words[0].text, "a");
    EXPECT_EQ(words[1].flag, "--output");
    EXPECT_EQ(words[1].text, "-b");
    EXPECT_EQ(words[2].flag, "--force");
    EXPECT_EQ(words[3].flag, "--force");
    EXPECT_EQ(words[4].text, "-");
}

/** @brief Tests that a flag no rule names is refused with the program and the usage line. */
TEST(Small_CommandLine, RefusesAnUnknownFlag)
{
    SA_EXPECT_FAILURE(read({"--bits", "4"}), StatusCode::InvalidDescription,
                      "'--bits' is no flag of tool", "usage: tool");
}

/** @brief Tests that a valued flag at the end of the line names what it misses. */
TEST(Small_CommandLine, RefusesAFlagWithoutItsValue)
{
    SA_EXPECT_FAILURE(read({"a", "--name"}), StatusCode::InvalidDescription,
                      "'--name' names no stem", "usage: tool");
}

/** @brief Tests that both spellings of one flag count as that flag given twice. */
TEST(Small_CommandLine, RefusesAValuedFlagGivenTwice)
{
    SA_EXPECT_FAILURE(read({"-o", "x", "--output", "y"}), StatusCode::InvalidDescription,
                      "'--output' is given twice", "usage: tool");
}
