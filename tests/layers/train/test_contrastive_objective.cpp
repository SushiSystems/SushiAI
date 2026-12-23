/**************************************************************************/
/* test_contrastive_objective.cpp                                         */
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
 * @file test_contrastive_objective.cpp
 * @brief Tests the InfoNCE and SigLIP objectives: gradients, descent and refusals.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <memory>
#include <string_view>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/config/value.hpp>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/train/contrastive_objective.hpp>

#include "class_loss_probe.hpp"

using namespace SushiAI;
namespace SaTest = SushiAI::Test;
using SaTest::require_value;

namespace
{
    /** @brief Four rows of three: two views of two samples. */
    const std::vector<double> K_VIEWS{0.4, -0.2, 0.7, -0.5, 0.9, 0.1,
                                      0.3, 0.8,  -0.6, 0.2, -0.7, 0.5};

    /** @brief The type a training file names, and the factory behind it. */
    struct Kind
    {
        std::string_view type;
        Result<std::unique_ptr<Train::Objective>> (*make)(const Train::ObjectiveContext&,
                                                          const Config::Value&,
                                                          std::string_view);
    };

    /** @brief Returns the context of a batch of four. */
    Train::ObjectiveContext context_of_four()
    {
        Train::ObjectiveContext given;
        given.batch = 4;
        return given;
    }

    /** @brief Returns @p text as an objective section. */
    Config::Value section(std::string_view text)
    {
        return require_value(Config::parse_json(text, "<test>"));
    }

    class Medium_ContrastiveObjective : public SaTest::EngineTest,
                                        public ::testing::WithParamInterface<Kind>
    {

    };
} // namespace

/** @brief Tests that the gradient of the loss with adjacent views matches differences. */
TEST_P(Medium_ContrastiveObjective, TheGradientMatchesCentralDifferences)
{
    const std::unique_ptr<Train::Objective> objective = require_value(GetParam().make(
        context_of_four(), section(R"({"positives": "adjacent", "temperature": 0.5})"),
        "objective"));
    SaTest::ClassLossProbe probe(backend(), *objective, Shape{4, 3}, Data::Batch{});

    probe.expect_gradient_matches(K_VIEWS);
}

/** @brief Tests that descending the gradient on the embeddings lowers the loss. */
TEST_P(Medium_ContrastiveObjective, DescentLowersTheLoss)
{
    const std::unique_ptr<Train::Objective> objective = require_value(GetParam().make(
        context_of_four(), section(R"({"positives": "adjacent", "temperature": 0.5})"),
        "objective"));
    SaTest::ClassLossProbe probe(backend(), *objective, Shape{4, 3}, Data::Batch{});
    std::vector<double> views = K_VIEWS;
    const double before = probe.value(views);

    std::vector<double> gradient(views.size());
    for (int step = 0; step < 20; ++step)
    {
        probe.grad(views, gradient);
        for (std::size_t i = 0; i < views.size(); ++i)
            views[i] -= 0.05 * gradient[i];
    }

    EXPECT_LT(probe.value(views), before);
}

INSTANTIATE_TEST_SUITE_P(
    Losses, Medium_ContrastiveObjective,
    ::testing::Values(Kind{Train::K_INFONCE_TYPE, &Train::make_info_nce},
                      Kind{Train::K_SIGLIP_TYPE, &Train::make_sig_lip}),
    [](const ::testing::TestParamInfo<Kind>& info) { return std::string(info.param.type); });

/** @brief Tests that a section names each objective and that unusable keys are refused. */
TEST(Small_ContrastiveObjective, RefusesASectionItCannotBuildFrom)
{
    const Config::Value paired = section(R"({"output": "a", "partner_output": "b"})");

    EXPECT_EQ(require_value(Train::make_info_nce(context_of_four(), paired, "objective"))->name(),
              "infonce");
    SA_EXPECT_FAILURE(
        Train::make_info_nce(context_of_four(), section("{}"), "objective").status(),
        StatusCode::InvalidDescription, "partner_output");
    SA_EXPECT_FAILURE(
        Train::make_info_nce(context_of_four(),
                             section(R"({"positives": "adjacent", "bias": 1})"), "objective")
            .status(),
        StatusCode::InvalidDescription, "bias");
    SA_EXPECT_FAILURE(
        Train::make_sig_lip(context_of_four(), section(R"({"positives": "all"})"), "objective")
            .status(),
        StatusCode::InvalidDescription, "positives");
}
