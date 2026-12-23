/**************************************************************************/
/* test_objective_validation_pass.cpp                                     */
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
 * @file test_objective_validation_pass.cpp
 * @brief Tests the validation pass of the fallback run: what it measures over the tiny run.
 * @author Mustafa Garip
 * @see tests/applications/programs/source/test_objective_validation_pass.md
 */

#include <memory>

#include <gtest/gtest.h>

#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/train/metrics.hpp>

#include "validated_tiny_run.hpp"
#include "validation_pass.hpp"

using namespace SushiAI;

// SaTest stays reachable inside a TEST_F body; see tests/applications/programs/README.md.
namespace SaTest = SushiAI::Test;
namespace TinyRun = SushiAI::Apps::TinyRunTest;

namespace
{
    /** @brief Names the cases of the fallback run's pass. */
    class Medium_ObjectiveValidationPass : public TinyRun::ValidatedTinyRunTest
    {

    };
} // namespace

/** @brief Tests that a pass measures the metric of the objective, a fraction of the rows. */
TEST_F(Medium_ObjectiveValidationPass, APassMeasuresTheMetricOfTheObjective)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<TinyRun::ValidatedTinyRun> made,
                            prepare_tiny(8, 1));
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Apps::ValidationPass> pass, pass_of(*made));

    SA_ASSERT_OK_AND_ASSIGN(const Train::Metrics measured, pass->run());

    ASSERT_EQ(measured.all().size(), 1u);
    EXPECT_EQ(measured.all().front().name, Train::K_ACCURACY_METRIC);
    EXPECT_GE(measured.all().front().value, 0.0);
    EXPECT_LE(measured.all().front().value, 1.0);
}

/** @brief Tests that a second pass over unchanged weights measures what the first did. */
TEST_F(Medium_ObjectiveValidationPass, ASecondPassOverUnchangedWeightsMeasuresTheSame)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<TinyRun::ValidatedTinyRun> made,
                            prepare_tiny(8, 1));
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Apps::ValidationPass> pass, pass_of(*made));
    SA_ASSERT_OK_AND_ASSIGN(const Train::Metrics first, pass->run());

    SA_ASSERT_OK_AND_ASSIGN(const Train::Metrics second, pass->run());

    EXPECT_DOUBLE_EQ(second.value_or(Train::K_ACCURACY_METRIC, -1.0),
                     first.value_or(Train::K_ACCURACY_METRIC, -2.0));
}
