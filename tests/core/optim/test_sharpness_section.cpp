/**************************************************************************/
/* test_sharpness_section.cpp                                             */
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
 * @file test_sharpness_section.cpp
 * @brief Tests the reader of the "sam" value of a training file.
 * @author Mustafa Garip
 * @see tests/core/optim/test_sharpness_section.md
 */

#include <optional>
#include <string_view>

#include <gtest/gtest.h>

#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/optim/sharpness_section.hpp>

namespace
{
    using SushiAI::StatusCode;
    using SushiAI::Config::Value;
    using SushiAI::Optim::SharpnessOptions;
    using SushiAI::Optim::read_sharpness_section;
    using SushiAI::Test::require_value;

    /** @brief Parses @p text as the "sam" value of a training file. */
    Value section_from(std::string_view text)
    {
        return require_value(SushiAI::Config::parse_json(text, "<test>"));
    }
} // namespace

/** @brief Tests that a file without the key trains with one pass a step. */
TEST(Small_SharpnessSection, ANullValueStatesNoSam)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::optional<SharpnessOptions> read,
                            read_sharpness_section(Value()));

    EXPECT_FALSE(read.has_value());
}

/** @brief Tests that an object of no key takes the published radius. */
TEST(Small_SharpnessSection, AnEmptyObjectTakesTheDefaults)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::optional<SharpnessOptions> read,
                            read_sharpness_section(section_from("{}")));

    ASSERT_TRUE(read.has_value());
    EXPECT_EQ(read->rho, 0.05);
    EXPECT_FALSE(read->adaptive);
}

/** @brief Tests that both keys fill their options. */
TEST(Small_SharpnessSection, AnObjectStatesTheRadiusAndTheScaling)
{
    SA_ASSERT_OK_AND_ASSIGN(
        const std::optional<SharpnessOptions> read,
        read_sharpness_section(section_from(R"({"rho": 0.5, "adaptive": true})")));

    ASSERT_TRUE(read.has_value());
    EXPECT_EQ(read->rho, 0.5);
    EXPECT_TRUE(read->adaptive);
}

/** @brief Tests that a key the object does not have is refused by name. */
TEST(Small_SharpnessSection, AnUnknownKeyIsRefused)
{
    SA_EXPECT_FAILURE(read_sharpness_section(section_from(R"({"radius": 0.1})")),
                      StatusCode::InvalidDescription, "radius");
}

/** @brief Tests that a negative radius is refused. */
TEST(Small_SharpnessSection, ANegativeRadiusIsRefused)
{
    SA_EXPECT_FAILURE(read_sharpness_section(section_from(R"({"rho": -0.1})")),
                      StatusCode::InvalidDescription, "rho");
}
