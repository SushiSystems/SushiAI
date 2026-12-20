/**************************************************************************/
/* test_byte_text.cpp                                                     */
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
 * @file test_byte_text.cpp
 * @brief Tests the text a report prints for a count of bytes.
 * @author Mustafa Garip
 * @see tests/applications/programs/source/test_byte_text.md
 */

#include "byte_text.hpp"

#include <cstdint>
#include <string>

#include <gtest/gtest.h>

namespace Apps = SushiAI::Apps;

namespace
{
    /** @brief Pairs a count of bytes with the text a report prints for it. */
    struct ByteRow
    {
        const char* name;    /**< What the row is called in a test's name. */
        std::uint64_t bytes; /**< The count. */
        const char* text;    /**< What a report prints. */
    };

    /** @brief Provides the rows of counts and their texts. */
    class Small_ByteText : public ::testing::TestWithParam<ByteRow>
    {

    };

    /** @brief Returns the name of a row. */
    std::string byte_row_name(const ::testing::TestParamInfo<ByteRow>& info)
    {
        return info.param.name;
    }
} // namespace

/** @brief Tests that a count is printed in the largest binary unit it fills. */
TEST_P(Small_ByteText, ACountIsPrintedInTheLargestUnitItFills)
{
    EXPECT_EQ(Apps::byte_text(GetParam().bytes), GetParam().text);
}

INSTANTIATE_TEST_SUITE_P(
    Rows, Small_ByteText,
    ::testing::Values(ByteRow{"Nothing", 0, "0 bytes"},
                      ByteRow{"TheLastCountBelowAKibibyte", 1023, "1023 bytes"},
                      ByteRow{"OneKibibyte", 1024, "1.00 KiB (1024 bytes)"},
                      ByteRow{"AKibibyteAndAHalf", 1536, "1.50 KiB (1536 bytes)"},
                      ByteRow{"OneMebibyte", 1048576, "1.00 MiB (1048576 bytes)"},
                      ByteRow{"ThreeGibibytes", 3221225472, "3.00 GiB (3221225472 bytes)"}),
    byte_row_name);
