/**************************************************************************/
/* test_ohem_objective.cpp                                                */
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
 * @file test_ohem_objective.cpp
 * @brief Tests hard example mining over cross entropy and its factory.
 * @author Mustafa Garip
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/config/value.hpp>
#include <SushiAI/data/roles.hpp>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/train/objective_registry.hpp>
#include <SushiAI/train/ohem_objective.hpp>
#include <tolerance.hpp>

#include "class_loss_probe.hpp"

using namespace SushiAI;
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief The samples and classes of the case. */
    constexpr std::int64_t K_ROWS = 2;
    constexpr std::int64_t K_CLASSES = 3;

    /** @brief Logits whose second row is the harder one for its label. */
    const std::vector<double> K_LOGITS{0.7, -1.3, 2.1, -0.4, 1.6, -2.2};

    /** @brief The label of each row. */
    const std::vector<double> K_LABELS{2.0, 0.0};

    /** @brief The rounded operations behind one row's cross entropy. */
    constexpr std::size_t K_OPERATIONS = 24;

    /** @brief Returns the objective @p text builds over two rows of three classes. */
    Result<std::unique_ptr<Train::Objective>> built(const char* text)
    {
        Train::ObjectiveRegistry registry;
        SA_TRY(Train::register_objectives(registry));
        Train::ObjectiveContext given;
        given.batch = K_ROWS;
        given.classes = K_CLASSES;
        given.outputs.push_back(Train::OutputShape{"logits", Shape{K_ROWS, K_CLASSES}});
        const Config::Value attributes =
            SaTest::require_value(Config::parse_json(text, "<test>"));

        return Train::make_objective(registry, "ohem", given, attributes, "objective");
    }

    class Medium_Ohem : public SaTest::EngineTest {};
} // namespace

/** @brief Tests that keeping half of two rows is the harder row's cross entropy. */
TEST_F(Medium_Ohem, KeepsTheHarderRow)
{
    auto mined = std::make_unique<Train::CrossEntropyObjective>(K_ROWS, K_CLASSES,
                                                                DType::Float64);
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Train::OhemObjective> objective,
                            Train::OhemObjective::make(std::move(mined), 0.5));
    Data::Batch batch;
    ASSERT_TRUE(SaTest::status_is_ok(SaTest::add_target(
        backend(), batch, Data::K_ROLE_LABELS, Shape{K_ROWS}, DType::Int32, K_LABELS)));
    SaTest::ClassLossProbe probe(backend(), *objective, Shape{K_ROWS, K_CLASSES}, batch);

    double largest = 0.0;
    for (std::size_t row = 0; row < K_ROWS; ++row)
    {
        double total = 0.0;
        for (std::size_t c = 0; c < K_CLASSES; ++c)
            total += std::exp(K_LOGITS[row * K_CLASSES + c]);
        const std::size_t label = static_cast<std::size_t>(K_LABELS[row]);
        largest = std::max(largest,
                           std::log(total) - K_LOGITS[row * K_CLASSES + label]);
    }
    EXPECT_TRUE(TestSupport::is_within(TestSupport::measure_relative_error<double>(
        probe.value(K_LOGITS), largest, K_OPERATIONS)));
    probe.expect_gradient_matches(K_LOGITS);
}

/** @brief Tests that the factory builds a miner of a named objective. */
TEST(Small_Ohem, BuildsAMinerOfItsLoss)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Train::Objective> objective,
                            built(R"({"keep_fraction": 0.25, "loss": {"type": "focal"}})"));

    EXPECT_EQ(objective->name(), "ohem");
    EXPECT_TRUE(objective->is_fed_by_batch());
}

/** @brief Tests that an objective with no row losses and a fraction of 0 are refused. */
TEST(Small_Ohem, RefusesWhatItCannotMine)
{
    SA_EXPECT_FAILURE(
        built(R"({"keep_fraction": 0.5, "loss": {"type": "mean_squared_error"}})").status(),
        StatusCode::InvalidDescription, "states no loss per row");
    SA_EXPECT_FAILURE(
        built(R"({"keep_fraction": 0, "loss": {"type": "focal"}})").status(),
        StatusCode::InvalidDescription, "(0, 1]");
}
