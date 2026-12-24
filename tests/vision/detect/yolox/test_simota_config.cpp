/**************************************************************************/
/* test_simota_config.cpp                                                 */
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
 * @file test_simota_config.cpp
 * @brief Tests the values validate_simota_config() accepts and refuses.
 * @author Mustafa Garip
 */

#include <limits>

#include <gtest/gtest.h>

#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/vision/detect/yolox/simota_config.hpp>

namespace
{
    using SushiAI::StatusCode;
    using SushiAI::Vision::Detect::Yolox::SimOTAConfig;
    using SushiAI::Vision::Detect::Yolox::validate_simota_config;
} // namespace

/** @brief Tests that the defaults, and an IoU weight of 0, are accepted. */
TEST(Small_SimOTAConfig, AcceptsTheDefaultsAndAnIouWeightOfZero)
{
    SimOTAConfig config;
    SA_EXPECT_OK(validate_simota_config(config, "task.assignment"));

    config.iou_weight = 0.0f;
    SA_EXPECT_OK(validate_simota_config(config, "task.assignment"));
}

/** @brief Tests that a radius of 0 and a NaN radius are refused. */
TEST(Small_SimOTAConfig, RefusesARadiusThatIsNotAboveZero)
{
    SimOTAConfig config;
    config.center_radius = 0.0f;
    SA_EXPECT_FAILURE(validate_simota_config(config, "task.assignment"),
                      StatusCode::InvalidDescription, "center_radius");

    config.center_radius = std::numeric_limits<float>::quiet_NaN();
    SA_EXPECT_FAILURE(validate_simota_config(config, "task.assignment"),
                      StatusCode::InvalidDescription, "center_radius");
}

/** @brief Tests that a candidate count of 0 is refused. */
TEST(Small_SimOTAConfig, RefusesACandidateCountOfZero)
{
    SimOTAConfig config;
    config.candidate_topk = 0;

    SA_EXPECT_FAILURE(validate_simota_config(config, "task.assignment"),
                      StatusCode::InvalidDescription, "candidate_topk");
}

/** @brief Tests that a negative IoU weight is refused. */
TEST(Small_SimOTAConfig, RefusesANegativeIouWeight)
{
    SimOTAConfig config;
    config.iou_weight = -1.0f;

    SA_EXPECT_FAILURE(validate_simota_config(config, "task.assignment"),
                      StatusCode::InvalidDescription, "iou_weight");
}
