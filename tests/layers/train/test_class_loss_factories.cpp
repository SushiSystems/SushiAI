/**************************************************************************/
/* test_class_loss_factories.cpp                                          */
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
 * @file test_class_loss_factories.cpp
 * @brief Tests the classification objectives a training file names through the registry.
 * @author Mustafa Garip
 */

#include <memory>
#include <string>
#include <string_view>
#include <gtest/gtest.h>
#include <SushiAI/config/value.hpp>
#include <SushiAI/data/roles.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/train/objective.hpp>
#include <SushiAI/train/objective_context.hpp>
#include <SushiAI/train/objective_registry.hpp>

using namespace SushiAI;
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief Returns the context of a batch of 4 over a model of 3 logits. */
    Train::ObjectiveContext three_classes()
    {
        Train::ObjectiveContext given;
        given.batch = 4;
        given.classes = 3;
        given.outputs.push_back(Train::OutputShape{"logits", Shape{4, 3}});
        return given;
    }

    /** @brief Returns the objective @p type builds from the attributes of @p text. */
    Result<std::unique_ptr<Train::Objective>> built(std::string_view type, const char* text)
    {
        Train::ObjectiveRegistry registry;
        SA_TRY(Train::register_objectives(registry));
        const Config::Value attributes =
            SaTest::require_value(Config::parse_json(text, "<test>"));
        return Train::make_objective(registry, type, three_classes(), attributes, "objective");
    }

    /** @brief Names one objective type and attributes it accepts. */
    struct BuiltCase
    {
        std::string type;       /**< The registry's name. */
        std::string attributes; /**< Its own keys. */
        std::string role;       /**< The role it requires. */
    };

    /** @brief Builds one row of the registry. */
    class Small_ClassLossFactory : public ::testing::TestWithParam<BuiltCase> {};
} // namespace

/** @brief Tests that each registry row builds, requires its role and reads its keys. */
TEST_P(Small_ClassLossFactory, BuildsItsObjective)
{
    const BuiltCase& row = GetParam();

    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Train::Objective> objective,
                            built(row.type, row.attributes.c_str()));
    Graph::Graph graph;
    const Graph::GraphBuilder builder(graph);
    Train::ObjectiveLeaves leaves;
    objective->declare(builder, leaves);

    EXPECT_EQ(objective->name(), row.type);
    ASSERT_EQ(leaves.required().size(), 1u);
    EXPECT_EQ(leaves.required().front().role, row.role);
}

INSTANTIATE_TEST_SUITE_P(
    Registry, Small_ClassLossFactory,
    ::testing::Values(
        BuiltCase{"soft_bce", "{}", "labels"},
        BuiltCase{"focal", R"({"gamma": 1.5, "class_weights": [1, 1, 2]})", "labels"},
        BuiltCase{"focal", R"({"mode": "multilabel", "alpha": 0.5})", "labels"},
        BuiltCase{"varifocal", "{}", "quality_targets"},
        BuiltCase{"logit_adjusted_ce", R"({"class_counts": [90, 9, 1]})", "labels"},
        BuiltCase{"symmetric_ce", R"({"alpha": 6, "beta": 0.1})", "labels"},
        BuiltCase{"generalized_ce", R"({"q": 0.5})", "labels"},
        BuiltCase{"cosine_margin", "{}", "labels"},
        BuiltCase{"cosine_margin", R"({"margin_type": "cosface", "scale": 16})", "labels"}));

/** @brief Tests that a key no factory reads is refused with the keys it does read. */
TEST(Small_ClassLossFactories, AnUnknownKeyIsRefused)
{
    SA_EXPECT_FAILURE(built("varifocal", R"({"mode": "multiclass"})").status(),
                      StatusCode::InvalidDescription, "'class_weights', 'alpha', 'gamma'");
}

/** @brief Tests that a margin other than ArcFace or CosFace is refused. */
TEST(Small_ClassLossFactories, AnUnknownMarginTypeIsRefused)
{
    SA_EXPECT_FAILURE(built("cosine_margin", R"({"margin_type": "sphereface"})").status(),
                      StatusCode::InvalidDescription, "'arcface' or 'cosface'");
}

/** @brief Tests that a multiclass focal loss refuses alpha. */
TEST(Small_ClassLossFactories, AMulticlassFocalLossRefusesAlpha)
{
    SA_EXPECT_FAILURE(built("focal", R"({"alpha": 0.5})").status(),
                      StatusCode::InvalidDescription, "multilabel");
}

/** @brief Tests that the logit-adjusted loss needs a count above 0 of every class. */
TEST(Small_ClassLossFactories, TheLogitAdjustedLossNeedsEveryClassCount)
{
    SA_EXPECT_FAILURE(built("logit_adjusted_ce", "{}").status(), StatusCode::InvalidDescription,
                      "class_counts");
    SA_EXPECT_FAILURE(built("logit_adjusted_ce", R"({"class_counts": [5, 0, 1]})").status(),
                      StatusCode::InvalidDescription, "above 0");
}
