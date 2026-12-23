/**************************************************************************/
/* test_scheduled_sum_factory.cpp                                         */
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
 * @file test_scheduled_sum_factory.cpp
 * @brief Tests a sum whose weights move over epochs without a recompile.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string_view>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/config/value.hpp>
#include <SushiAI/data/roles.hpp>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/train/objective_epoch.hpp>
#include <SushiAI/train/objective_registry.hpp>
#include <SushiAI/train/scheduled_sum_factory.hpp>
#include <tolerance.hpp>

#include "class_loss_probe.hpp"

using namespace SushiAI;
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief The samples and classes of the case. */
    constexpr std::int64_t K_ROWS = 2;
    constexpr std::int64_t K_CLASSES = 3;

    /** @brief The logits of the case. */
    const std::vector<double> K_LOGITS{0.7, -1.3, 2.1, -0.4, 1.6, -2.2};

    /** @brief The rounded operations behind one weighted sum of two losses. */
    constexpr std::size_t K_OPERATIONS = 48;

    /** @brief A sum handing over from cross entropy to focal loss over 2 epochs. */
    constexpr const char* K_HANDOVER = R"({"ramp_epochs": 2, "terms": [
        {"type": "cross_entropy", "weight": 1, "final_weight": 0},
        {"type": "focal", "weight": 0, "final_weight": 1}]})";

    /** @brief Returns the objective of @p type that @p text describes, over float32. */
    Result<std::unique_ptr<Train::Objective>> built(std::string_view type, const char* text)
    {
        Train::ObjectiveRegistry registry;
        SA_TRY(Train::register_objectives(registry));
        Train::ObjectiveContext given;
        given.batch = K_ROWS;
        given.classes = K_CLASSES;
        given.outputs.push_back(Train::OutputShape{"logits", Shape{K_ROWS, K_CLASSES}});
        const Config::Value attributes =
            SaTest::require_value(Config::parse_json(text, "<test>"));

        return Train::make_objective(registry, type, given, attributes, "objective");
    }

    class Medium_ScheduledSum : public SaTest::EngineTest {};
} // namespace

/** @brief Tests that the loss moves from one term to the other when the epoch moves. */
TEST_F(Medium_ScheduledSum, HandsOverFromOneTermToTheOtherWithoutARecompile)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Train::Objective> scheduled,
                            built("scheduled_sum", K_HANDOVER));
    Data::Batch batch;
    ASSERT_TRUE(SaTest::status_is_ok(SaTest::add_target(backend(), batch, Data::K_ROLE_LABELS,
                                                        Shape{K_ROWS}, DType::Int32,
                                                        {2.0, 0.0})));
    SaTest::ClassLossProbe probe(backend(), *scheduled, Shape{K_ROWS, K_CLASSES}, batch,
                                 DType::Float32);
    const double at_start = probe.value(K_LOGITS);

    Train::begin_objective_epoch(*scheduled, 2);
    SA_EXPECT_OK(probe.feed(*scheduled, batch));
    const double at_end = probe.value(K_LOGITS);

    Train::begin_objective_epoch(*scheduled, 1);
    SA_EXPECT_OK(probe.feed(*scheduled, batch));
    const double halfway = probe.value(K_LOGITS);

    EXPECT_GT(at_start, at_end);
    EXPECT_TRUE(TestSupport::is_within(TestSupport::measure_relative_error<float>(
        halfway, 0.5 * (at_start + at_end), K_OPERATIONS)));
}

/** @brief Tests that the factory builds a sum under its own name. */
TEST(Small_ScheduledSum, NamesItself)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Train::Objective> scheduled,
                            built("scheduled_sum", K_HANDOVER));

    EXPECT_EQ(scheduled->name(), Train::K_SCHEDULED_SUM_TYPE);
}

/** @brief Tests that a missing ramp length and an end with no weight are refused. */
TEST(Small_ScheduledSum, RefusesARampItCannotRun)
{
    SA_EXPECT_FAILURE(
        built("scheduled_sum", R"({"terms": [{"type": "cross_entropy"}]})").status(),
        StatusCode::InvalidDescription, "ramp_epochs");
    SA_EXPECT_FAILURE(
        built("scheduled_sum",
              R"({"ramp_epochs": 1, "terms": [{"type": "cross_entropy", "final_weight": 0}]})")
            .status(),
        StatusCode::InvalidDescription, "weight 0 at one end");
}
