/**************************************************************************/
/* test_adapter_rules.cpp                                                 */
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
 * @file test_adapter_rules.cpp
 * @brief Tests the reading of "adapters", the attachment and the base freeze.
 * @author Mustafa Garip
 */

#include <string>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/config/value.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/layer_rows/layer_registry.hpp>
#include <SushiAI/model_text/model_text.hpp>
#include <SushiAI/nn/adapter_slot.hpp>
#include <SushiAI/nn/model_graph.hpp>
#include <SushiAI/nn/node_registry.hpp>
#include <SushiAI/nn/trace.hpp>
#include <SushiAI/train/adapter_rules.hpp>

using namespace SushiAI;
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief Returns the plan @p text states, which must be readable. */
    Result<Train::AdapterPlan> read(std::string_view text)
    {
        return Train::read_adapter_plan(SaTest::require_value(Config::parse_json(text, "<test>")),
                                        "adapters");
    }

    /** @brief Returns a model of two linear layers. */
    NN::ModelGraph make_model()
    {
        return SaTest::require_value(NN::build_model(
            SaTest::make_layer_registry(),
            SaTest::model_from(R"({"sushiai_model": 1, "input": {"features": 4},
                "layers": [{"type": "linear", "units": 4},
                           {"type": "linear", "units": 2}]})")));
    }

    /** @brief Returns the names of the slots of @p model, or of its attached ones. */
    std::vector<std::string> slots(NN::ModelGraph& model, bool attached_only)
    {
        std::vector<std::string> names;
        auto ignore = [](const std::string&, auto&)
        {

        };
        auto on_slot = [&names, attached_only](const std::string& name, NN::AdapterSlot& slot)
        {
            if (!attached_only || slot.attached())
                names.push_back(name);
        };
        const NN::StateVisitor visitor(ignore, ignore, on_slot);
        model.walk_state({}, visitor);
        return names;
    }
} // namespace

/** @brief Tests that alpha is the rank and the LoRA+ ratio 1 unless stated. */
TEST(Small_AdapterRules, AlphaIsTheRankAndTheRatioOneUnlessStated)
{
    SA_ASSERT_OK_AND_ASSIGN(const Train::AdapterPlan plan,
                            read(R"({"type": "lora", "rank": 6, "targets": ["*"]})"));

    EXPECT_EQ(plan.options.alpha, 6.0);
    EXPECT_EQ(plan.lora_plus_ratio, 1.0);
}

/** @brief Tests that a block no run can use is refused. */
TEST(Small_AdapterRules, RefusesABlockNoRunCanUse)
{
    SA_EXPECT_FAILURE(read(R"({"type": "lora", "targets": ["*"], "width": 2})").status(),
                      StatusCode::InvalidDescription, "width");
    SA_EXPECT_FAILURE(read(R"({"type": "ia3", "targets": ["*"]})").status(),
                      StatusCode::InvalidDescription, "ia3");
    SA_EXPECT_FAILURE(read(R"({"type": "lora", "targets": []})").status(),
                      StatusCode::InvalidDescription, "targets");
    SA_EXPECT_FAILURE(
        read(R"({"type": "lora", "targets": ["*"], "lora_plus_ratio": 0.5})").status(),
        StatusCode::InvalidDescription, "lora_plus_ratio");
}

/** @brief Tests that only the layer a target names takes an adapter. */
TEST(Small_AdapterRules, OnlyTheNamedLayerTakesAnAdapter)
{
    NN::ModelGraph model = make_model();
    const std::vector<std::string> all = slots(model, false);
    ASSERT_EQ(all.size(), 2u);
    SA_ASSERT_OK_AND_ASSIGN(Train::AdapterPlan plan,
                            read(R"({"type": "lora", "targets": ["*"]})"));
    plan.targets = {all[1]};

    SA_EXPECT_OK(Train::attach_adapters(model, plan));

    EXPECT_EQ(slots(model, true), std::vector<std::string>{all[1]});
    plan.targets = {"absent.*"};
    SA_EXPECT_FAILURE(Train::attach_adapters(model, plan), StatusCode::InvalidDescription,
                      "absent.*");
}

/** @brief Tests that the base freeze leaves exactly the adapter parameters trainable. */
TEST(Small_AdapterRules, TheBaseFreezeLeavesTheAdaptersTrainable)
{
    NN::ModelGraph model = make_model();
    SA_ASSERT_OK_AND_ASSIGN(const Train::AdapterPlan plan,
                            read(R"({"type": "lora", "rank": 2, "targets": ["*"]})"));
    SA_EXPECT_OK(Train::attach_adapters(model, plan));
    Graph::Graph graph;
    const Graph::GraphBuilder builder(graph);
    model.forward(NN::Trace::evaluation(builder), builder.input(Shape{1, 4}, "x"));

    Train::freeze_outside_adapters(model);

    int trained = 0;
    NN::for_each_parameter(model, [&trained](const std::string&, NN::Parameter& parameter)
    {
        EXPECT_EQ(parameter.is_trainable(), parameter.is_adapter());
        trained += parameter.is_trainable() ? 1 : 0;
    });
    EXPECT_EQ(trained, 4);
}
