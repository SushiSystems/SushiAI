/**************************************************************************/
/* test_vision_views.cpp                                                  */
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
 * @file test_vision_views.cpp
 * @brief Tests the augmented views of the detection and classification reports.
 * @author Mustafa Garip
 */

#include <memory>
#include <string>

#include <gtest/gtest.h>

#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>

#include "detection_reports.hpp"
#include "prepared_inference_harness.hpp"
#include "vision_views.hpp"

using namespace SushiAI;
namespace Prepared = SushiAI::Apps::PreparedTest;
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief Gives each case an engine on the shared test runtime. */
    class Medium_VisionViews : public SaTest::EngineTest
    {

    };
} // namespace

/** @brief Tests that a detection report over two views states them and scores the merged boxes. */
TEST_F(Medium_VisionViews, ADetectionReportScoresTheMergedViews)
{
    const auto harness = SaTest::require_value(Prepared::make_inference_harness(backend()));
    harness->prepared->views = Apps::AugmentedViews{{1.0f}};

    testing::internal::CaptureStdout();
    const Status status = Apps::report_anchor_detections(*harness->prepared);
    const std::string printed = testing::internal::GetCapturedStdout();

    SA_EXPECT_OK(status);
    EXPECT_NE(printed.find("Views      : 2 per image"), std::string::npos) << printed;
    EXPECT_NE(printed.find("Mean average precision at IoU 0.5"), std::string::npos) << printed;
}

/** @brief Tests that views are refused when the report holds no built model. */
TEST_F(Medium_VisionViews, ViewsWithoutABuiltModelAreRefused)
{
    const auto harness = SaTest::require_value(Prepared::make_inference_harness(backend()));
    harness->prepared->views = Apps::AugmentedViews{{1.0f}};
    harness->prepared->built_model = nullptr;

    const Result<Apps::BatchScores> scoring =
        Apps::make_view_scoring(*harness->prepared, "head.0", false);

    SA_EXPECT_FAILURE(scoring.status(), StatusCode::InvalidDescription, "--tta");
}
