/**************************************************************************/
/* test_pruned_state.cpp                                                  */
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
 * @file test_pruned_state.cpp
 * @brief Tests that a narrowed model holds the kept slices and computes what the model did.
 * @author Mustafa Garip
 */

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <SushiAI/allocation/allocation.hpp>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/model_text/model_text.hpp>
#include <SushiAI/train/evaluation_step.hpp>
#include <SushiAI/train/pruned_state.hpp>

#include "spec_model.hpp"

using namespace SushiAI;
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief A convolution, its norm and pooling, flattened into a classifier. */
    constexpr const char* K_CONV = R"({"format_version": 2, "input": {"shape": [4, 4, 2]},
        "layers": [{"type": "conv2d", "filters": 4, "kernel": 3, "padding": 1},
                   {"type": "batchnorm2d"}, {"type": "relu"},
                   {"type": "maxpool2d", "kernel": 2, "stride": 2},
                   {"type": "flatten"}, {"type": "linear", "units": 3}]})";

    /** @brief Narrows @p whole to @p kept and returns the narrowed model with its state. */
    SaTest::SpecModel narrowed(SaTest::SpecModel& whole, const Train::KeptChannels& kept,
                               ExecutionBackend& backend)
    {
        const std::vector<Train::ChannelGroup> groups =
            SaTest::require_value(Train::find_channel_groups(whole.spec, *whole.state));
        SaTest::SpecModel small = SaTest::make_spec_model(
            SaTest::require_value(Train::narrow_model(whole.spec, groups, kept)),
            backend.engine());
        SA_EXPECT_OK(Train::copy_kept_state(*whole.state, *small.state, whole.spec, groups,
                                            kept));
        return small;
    }

    /** @brief Returns the published output of @p model for two samples of distinct values. */
    std::vector<double> evaluate(SaTest::SpecModel& model, ExecutionBackend& backend)
    {
        const Shape batch{2, 4, 4, 2};
        const Train::TracedStep traced =
            SaTest::require_value(Train::build_evaluation_graph(*model.graph, batch));
        Graph::TensorPool pool(backend.engine());
        const std::unique_ptr<Train::EvaluationStep> step = SaTest::require_value(
            Train::EvaluationStep::make(backend, traced, *model.state, pool));
        SushiBLAS::Tensor inputs = SaTest::require_value(
            allocate_tensor(backend.engine(), batch, DType::Float32, TensorAccess::Host));
        std::vector<double> values(static_cast<std::size_t>(batch.num_elements()));
        for (std::size_t i = 0; i < values.size(); ++i)
            values[i] = std::cos(static_cast<double>(i));
        SaTest::write_tensor(inputs, values);
        SA_EXPECT_OK(step->run(inputs));
        return SaTest::read_tensor(*SaTest::require_value(
            step->output(traced.outputs.all().front().first)));
    }

    class Medium_PrunedState : public SaTest::EngineTest
    {

    };
} // namespace

/** @brief Tests that a chain keeps the producer's rows and the consumer's columns. */
TEST_F(Medium_PrunedState, KeepsTheProducersRowsAndTheConsumersColumns)
{
    SaTest::SpecModel whole = SaTest::make_spec_model(
        SaTest::model_from(R"({"format_version": 2, "input": {"shape": [2]},
            "layers": [{"type": "linear", "units": 3}, {"type": "linear", "units": 2}]})"),
        backend().engine());
    SaTest::write_tensor(*SaTest::require_value(whole.state->tensor("0.weight")),
                         std::vector<double>{1, 2, 3, 4, 5, 6});
    SaTest::write_tensor(*SaTest::require_value(whole.state->tensor("1.weight")),
                         std::vector<double>{1, 2, 3, 4, 5, 6});

    SaTest::SpecModel small = narrowed(whole, {{1, 2}}, backend());

    EXPECT_EQ(SaTest::entry_values(small, "0.weight"), (std::vector<double>{3, 4, 5, 6}));
    EXPECT_EQ(SaTest::entry_values(small, "1.weight"), (std::vector<double>{2, 3, 5, 6}));
}

/** @brief Tests that dropping channels that are zero leaves the output as it was. */
TEST_F(Medium_PrunedState, DroppingSilentChannelsLeavesTheOutput)
{
    SaTest::SpecModel whole =
        SaTest::make_spec_model(SaTest::model_from(K_CONV), backend().engine());

    // Filters 0 and 2 write zero, so the linear row reads nothing from them.
    std::vector<double> weight = SaTest::entry_values(whole, "0.weight");
    const std::size_t width = weight.size() / 4;
    for (const std::size_t silent : {std::size_t{0}, std::size_t{2}})
        for (std::size_t i = silent * width; i < (silent + 1) * width; ++i)
            weight[i] = 0.0;
    SaTest::write_tensor(*SaTest::require_value(whole.state->tensor("0.weight")), weight);
    for (const char* const name : {"0.bias", "1.bias", "1.running_mean"})
    {
        std::vector<double> values = SaTest::entry_values(whole, name);
        values[0] = 0.0;
        values[2] = 0.0;
        SaTest::write_tensor(*SaTest::require_value(whole.state->tensor(name)), values);
    }
    const std::vector<double> before = evaluate(whole, backend());

    SaTest::SpecModel small = narrowed(whole, {{1, 3}}, backend());
    const std::vector<double> after = evaluate(small, backend());

    ASSERT_EQ(after.size(), before.size());
    for (std::size_t i = 0; i < before.size(); ++i)
        EXPECT_NEAR(after[i], before[i], 1e-5) << i;
}
