/**************************************************************************/
/* test_free_class_loss_choice.cpp                                        */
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
 * @file test_free_class_loss_choice.cpp
 * @brief Tests reading the class loss of an anchor-free objective section.
 * @author Mustafa Garip
 */

#include <memory>

#include <gtest/gtest.h>

#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/vision/training/free_class_loss.hpp>
#include <SushiAI/vision/training/free_class_loss_choice.hpp>

using namespace SushiAI;
using Vision::Training::FreeClassLoss;
using Vision::Training::read_free_class_loss;

namespace
{
    /** @brief Returns the objective section @p text states. */
    Config::Value section_from(const char* text)
    {
        return Config::parse_json(text, "<test>").value();
    }

    /** @brief Returns whether the loss @p text states reads the IoU of the boxes. */
    bool reads_quality(const char* text)
    {
        return read_free_class_loss(section_from(text)).value()->reads_quality();
    }
} // namespace

/** @brief Tests that an absent member and "bce" read no quality, and the others do. */
TEST(Small_FreeClassLossChoice, OnlyVarifocalAndMatchabilityReadTheQuality)
{
    EXPECT_FALSE(reads_quality(R"({"type": "anchor_free"})"));
    EXPECT_FALSE(reads_quality(R"({"class_loss": {"type": "bce"}})"));
    EXPECT_TRUE(reads_quality(R"({"class_loss": {"type": "varifocal", "alpha": 0.5}})"));
    EXPECT_TRUE(reads_quality(R"({"class_loss": {"type": "mal", "gamma": 2.0}})"));
}

/** @brief Tests that a name outside the three is refused with the names that are accepted. */
TEST(Small_FreeClassLossChoice, AnUnknownTypeIsRefusedNamingTheAcceptedOnes)
{
    SA_EXPECT_FAILURE(
        read_free_class_loss(section_from(R"({"class_loss": {"type": "dice"}})")).status(),
        StatusCode::InvalidDescription, "varifocal");
    SA_EXPECT_FAILURE(
        read_free_class_loss(section_from(R"({"class_loss": {}})")).status(),
        StatusCode::InvalidDescription, "type");
}

/** @brief Tests that a key another type reads is refused. */
TEST(Small_FreeClassLossChoice, AKeyOfAnotherTypeIsRefused)
{
    SA_EXPECT_FAILURE(
        read_free_class_loss(section_from(R"({"class_loss": {"type": "mal", "alpha": 0.5}})"))
            .status(),
        StatusCode::InvalidDescription, "alpha");
    SA_EXPECT_FAILURE(
        read_free_class_loss(section_from(R"({"class_loss": {"type": "bce", "gamma": 2.0}})"))
            .status(),
        StatusCode::InvalidDescription, "gamma");
}

/** @brief Tests that a negative gamma is refused. */
TEST(Small_FreeClassLossChoice, ANegativeGammaIsRefused)
{
    SA_EXPECT_FAILURE(
        read_free_class_loss(section_from(R"({"class_loss": {"type": "mal", "gamma": -1}})"))
            .status(),
        StatusCode::InvalidDescription, "gamma");
    SA_EXPECT_FAILURE(
        read_free_class_loss(
            section_from(R"({"class_loss": {"type": "varifocal", "gamma": -1}})"))
            .status(),
        StatusCode::InvalidDescription, "gamma");
}
