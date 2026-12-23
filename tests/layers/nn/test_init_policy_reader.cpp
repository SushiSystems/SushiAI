/**************************************************************************/
/* test_init_policy_reader.cpp                                            */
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
 * @file test_init_policy_reader.cpp
 * @brief Tests the reader of the initialisation section of a training file.
 * @author Mustafa Garip
 */

#include <string_view>
#include <gtest/gtest.h>
#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/nn/init.hpp>
#include <SushiAI/nn/init_policy_reader.hpp>

using namespace SushiAI;

namespace
{
    using SushiAI::Test::require_value;

    /** @brief Names the section in a diagnostic. */
    constexpr std::string_view K_WHERE = "initialization";

    /** @brief Parses @p text and reads it as an initialisation section. */
    Result<NN::InitPolicy> read(std::string_view text)
    {
        return NN::read_init_policy(require_value(Config::parse_json(text, "<test>")), K_WHERE);
    }
} // namespace

/** @brief Tests that an absent section gives the default policy. */
TEST(Small_InitPolicyReader, ANullSectionGivesTheDefaultPolicy)
{
    const NN::InitPolicy policy = require_value(read("null"));

    EXPECT_EQ(policy.family, NN::InitFamily::Kaiming);
    EXPECT_EQ(policy.nonlinearity, NN::Nonlinearity::ReLU);
    EXPECT_EQ(policy.residual_depth, 0);
    EXPECT_TRUE(policy.zero_final_layer);
}

/** @brief Tests that every key of the section reaches its field. */
TEST(Small_InitPolicyReader, EveryKeyReachesItsField)
{
    const NN::InitPolicy policy = require_value(read(R"({
        "family": "truncated_normal", "nonlinearity": "leaky_relu", "negative_slope": 0.1,
        "deviation": 0.05, "residual_depth": 12, "zero_residual_norm": true,
        "zero_final_layer": false, "head_prior_probability": 0.01})"));

    EXPECT_EQ(policy.family, NN::InitFamily::TruncatedNormal);
    EXPECT_EQ(policy.nonlinearity, NN::Nonlinearity::LeakyReLU);
    EXPECT_DOUBLE_EQ(policy.negative_slope, 0.1);
    EXPECT_DOUBLE_EQ(policy.deviation, 0.05);
    EXPECT_EQ(policy.residual_depth, 12);
    EXPECT_TRUE(policy.zero_residual_norm);
    EXPECT_FALSE(policy.zero_final_layer);
    EXPECT_DOUBLE_EQ(policy.head_prior_probability, 0.01);
}

/** @brief Tests that the uniform draw is read beside a family that has one. */
TEST(Small_InitPolicyReader, UniformIsReadBesideXavier)
{
    const NN::InitPolicy policy =
        require_value(read(R"({"family": "xavier", "uniform": true})"));

    EXPECT_EQ(policy.family, NN::InitFamily::Xavier);
    EXPECT_TRUE(policy.uniform);
}

/** @brief Tests that a key the section does not have is refused by name. */
TEST(Small_InitPolicyReader, AnUnknownKeyIsRefused)
{
    SA_EXPECT_FAILURE(read(R"({"gain": 1})"), StatusCode::InvalidDescription, "gain");
}

/** @brief Tests that a family the build does not know is refused with the known ones. */
TEST(Small_InitPolicyReader, AnUnknownFamilyIsRefusedWithTheKnownNames)
{
    SA_EXPECT_FAILURE(read(R"({"family": "he"})"), StatusCode::InvalidDescription,
                      "it is one of 'kaiming', 'xavier', 'truncated_normal', 'orthogonal'");
}

/** @brief Tests that a uniform draw is refused for a family that has none. */
TEST(Small_InitPolicyReader, UniformBesideOrthogonalIsRefused)
{
    SA_EXPECT_FAILURE(read(R"({"family": "orthogonal", "uniform": true})"),
                      StatusCode::InvalidDescription, "only 'kaiming' and 'xavier'");
}

/** @brief Tests that a deviation is refused for a family that does not read it. */
TEST(Small_InitPolicyReader, ADeviationBesideKaimingIsRefused)
{
    SA_EXPECT_FAILURE(read(R"({"deviation": 0.02})"), StatusCode::InvalidDescription,
                      "read only by the 'truncated_normal' family");
}

/** @brief Tests that a deviation of zero is refused. */
TEST(Small_InitPolicyReader, AZeroDeviationIsRefused)
{
    SA_EXPECT_FAILURE(read(R"({"family": "truncated_normal", "deviation": 0})"),
                      StatusCode::InvalidDescription, "must be positive");
}

/** @brief Tests that a negative residual depth is refused. */
TEST(Small_InitPolicyReader, ANegativeResidualDepthIsRefused)
{
    SA_EXPECT_FAILURE(read(R"({"residual_depth": -1})"), StatusCode::InvalidDescription,
                      "must not be negative");
}

/** @brief Tests that a head prior of zero is refused. */
TEST(Small_InitPolicyReader, AHeadPriorOfZeroIsRefused)
{
    SA_EXPECT_FAILURE(read(R"({"head_prior_probability": 0})"), StatusCode::InvalidDescription,
                      "strictly between 0 and 1");
}
