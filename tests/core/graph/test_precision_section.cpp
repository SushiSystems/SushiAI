/**************************************************************************/
/* test_precision_section.cpp                                             */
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
 * @file test_precision_section.cpp
 * @brief Tests the reader of the "precision" value of a training file and the policy it builds.
 * @author Mustafa Garip
 */

#include <memory>
#include <string>
#include <string_view>
#include <gtest/gtest.h>
#include <SushiAI/config/value.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/precision.hpp>
#include <SushiAI/graph/precision_section.hpp>

namespace
{
    using SushiAI::DType;
    using SushiAI::StatusCode;
    using SushiAI::Config::Kind;
    using SushiAI::Config::Value;
    using SushiAI::Graph::make_precision_policy;
    using SushiAI::Graph::precision_name;
    using SushiAI::Graph::PrecisionPolicy;
    using SushiAI::Graph::PrecisionSection;
    using SushiAI::Graph::read_precision_section;
    using SushiAI::Test::require_value;

    /** @brief Parses @p text as the "precision" value of a training file. */
    Value section_from(std::string_view text)
    {
        return require_value(SushiAI::Config::parse_json(text, "<test>"));
    }

    /** @brief Names a value the reader refuses and what the refusal says. */
    struct RefusedRow
    {
        const char* name;   /**< Names the row in the test's name. */
        const char* text;   /**< Holds the JSON of the value. */
        const char* needle; /**< Holds what the message must name. */
    };

    /** @brief Runs one refused value per row. */
    class Small_PrecisionSectionRefusal : public testing::TestWithParam<RefusedRow> {};
} // namespace

/** @brief Tests that a file with no "precision" narrows nothing and states no loss scaling. */
TEST(Small_PrecisionSection, ANullValueNarrowsNothing)
{
    SA_ASSERT_OK_AND_ASSIGN(const PrecisionSection read, read_precision_section(Value()));

    EXPECT_FALSE(read.low.has_value());
    EXPECT_TRUE(read.loss_scaling.is_null());
}

/** @brief Tests that the string "fp32" narrows nothing. */
TEST(Small_PrecisionSection, TheStringFp32NarrowsNothing)
{
    SA_ASSERT_OK_AND_ASSIGN(const PrecisionSection read,
                            read_precision_section(section_from(R"("fp32")")));

    EXPECT_FALSE(read.low.has_value());
}

/** @brief Tests that the string "fp16" narrows to half and states no loss scaling. */
TEST(Small_PrecisionSection, TheStringFp16NarrowsToHalf)
{
    SA_ASSERT_OK_AND_ASSIGN(const PrecisionSection read,
                            read_precision_section(section_from(R"("fp16")")));

    ASSERT_TRUE(read.low.has_value());
    EXPECT_EQ(*read.low, DType::Half);
    EXPECT_TRUE(read.loss_scaling.is_null());
}

/** @brief Tests that an object states its precision under "type". */
TEST(Small_PrecisionSection, AnObjectStatesThePrecisionUnderType)
{
    SA_ASSERT_OK_AND_ASSIGN(const PrecisionSection read,
                            read_precision_section(section_from(R"({"type": "fp16"})")));

    ASSERT_TRUE(read.low.has_value());
    EXPECT_EQ(*read.low, DType::Half);
    EXPECT_TRUE(read.loss_scaling.is_null());
}

/** @brief Tests that the "loss_scaling" member of an object is carried as the file states it. */
TEST(Small_PrecisionSection, TheLossScalingOfAnObjectIsCarriedUnread)
{
    SA_ASSERT_OK_AND_ASSIGN(
        const PrecisionSection read,
        read_precision_section(section_from(
            R"({"type": "fp16", "loss_scaling": {"unread_here": 1}})")));

    ASSERT_EQ(read.loss_scaling.kind(), Kind::Object);
    EXPECT_TRUE(read.loss_scaling.has("unread_here"));
}

/** @brief Tests that the reader refuses the value of its row and names what is wrong. */
TEST_P(Small_PrecisionSectionRefusal, TheValueIsRefused)
{
    const RefusedRow& row = GetParam();

    SA_EXPECT_FAILURE(read_precision_section(section_from(row.text)),
                      StatusCode::InvalidDescription, "precision", row.needle);
}

INSTANTIATE_TEST_SUITE_P(
    Values, Small_PrecisionSectionRefusal,
    testing::Values(
        RefusedRow{"ANumber", "16", "must be a string or an object"},
        RefusedRow{"ABoolean", "true", "must be a string or an object"},
        RefusedRow{"Bf16", R"("bf16")", "'bf16', which is no precision"},
        RefusedRow{"Fp8", R"("fp8")", "\"fp32\", \"fp16\""},
        RefusedRow{"AnObjectWithoutAType", R"({"loss_scaling": true})", "has no 'type'"},
        RefusedRow{"ATypeThatIsNoString", R"({"type": 16})", "must be a string"},
        RefusedRow{"AnUnknownTypeInAnObject", R"({"type": "bf16"})", "precision 'type' is 'bf16'"},
        RefusedRow{"StochasticRounding", R"({"type": "fp16", "stochastic_rounding": true})",
                   "does not accept 'stochastic_rounding'"}),
    [](const testing::TestParamInfo<RefusedRow>& info) { return std::string(info.param.name); });

/** @brief Tests that a section names itself as a training file spells its precision. */
TEST(Small_PrecisionSection, TheNameIsTheOneAFileSpells)
{
    PrecisionSection narrowed;
    narrowed.low = DType::Half;

    EXPECT_EQ(precision_name(PrecisionSection()), "fp32");
    EXPECT_EQ(precision_name(narrowed), "fp16");
}

/** @brief Tests that a section that narrows nothing builds no policy. */
TEST(Small_PrecisionSection, ASectionThatNarrowsNothingBuildsNoPolicy)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<PrecisionPolicy> policy,
                            make_precision_policy(PrecisionSection()));

    EXPECT_EQ(policy, nullptr);
}

/** @brief Tests that a section that narrows to half builds the mixed policy. */
TEST(Small_PrecisionSection, AHalfSectionBuildsTheMixedPolicy)
{
    PrecisionSection narrowed;
    narrowed.low = DType::Half;

    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<PrecisionPolicy> policy,
                            make_precision_policy(narrowed));

    ASSERT_NE(policy, nullptr);
    EXPECT_EQ(policy->name(), "mixed");
}

/** @brief Tests that a section whose low type is no real float builds no policy and fails. */
TEST(Small_PrecisionSection, AnIntegralLowTypeIsRefused)
{
    PrecisionSection integral;
    integral.low = DType::Int32;

    SA_EXPECT_FAILURE(make_precision_policy(integral), StatusCode::InvalidDescription, "int32");
}
