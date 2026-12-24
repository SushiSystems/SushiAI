/**************************************************************************/
/* test_yolox_loss_settings.cpp                                           */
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
 * @file test_yolox_loss_settings.cpp
 * @brief Tests the reading of the YOLOX keys of an objective section.
 * @author Mustafa Garip
 */

#include <gtest/gtest.h>

#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/vision/training/yolox_loss_settings.hpp>

using namespace SushiAI;
using Vision::Training::YoloxLossSettings;

namespace
{
    /** @brief Returns the settings the objective section @p text states. */
    Result<YoloxLossSettings> read(const char* text)
    {
        SA_TRY_ASSIGN(const Config::Value section, Config::parse_json(text, "<test>"));
        return Vision::Training::read_yolox_loss_settings(section);
    }
} // namespace

/** @brief Tests that a section without the keys holds a box gain of 5 and 15 L1 epochs. */
TEST(Small_YoloxLossSettings, ASectionWithoutTheKeysHoldsTheDefaults)
{
    SA_ASSERT_OK_AND_ASSIGN(const YoloxLossSettings settings, read(R"({"type": "yolox"})"));

    EXPECT_EQ(settings.box_gain, 5.0f);
    EXPECT_EQ(settings.l1_epochs, 15);
}

/** @brief Tests that stated values are read, 0 L1 epochs included. */
TEST(Small_YoloxLossSettings, ReadsAStatedGainAndL1Epochs)
{
    SA_ASSERT_OK_AND_ASSIGN(const YoloxLossSettings settings,
                            read(R"({"box_gain": 2.5, "l1_epochs": 0})"));

    EXPECT_EQ(settings.box_gain, 2.5f);
    EXPECT_EQ(settings.l1_epochs, 0);
}

/** @brief Tests that a gain of 0, negative epochs and a fraction of an epoch are refused. */
TEST(Small_YoloxLossSettings, RefusesValuesOutOfRange)
{
    SA_EXPECT_FAILURE(read(R"({"box_gain": 0})"), StatusCode::InvalidDescription, "box_gain");
    SA_EXPECT_FAILURE(read(R"({"l1_epochs": -1})"), StatusCode::InvalidDescription,
                      "l1_epochs");
    SA_EXPECT_FAILURE(read(R"({"l1_epochs": 1.5})"), StatusCode::InvalidDescription,
                      "l1_epochs");
}
