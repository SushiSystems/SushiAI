/**************************************************************************/
/* test_omitted_entries.cpp                                               */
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
 * @file test_omitted_entries.cpp
 * @brief Tests which model states are drawn before a checkpoint is loaded into them.
 * @author Mustafa Garip
 * @see tests/applications/programs/source/test_omitted_entries.md
 */

#include "omitted_entries.hpp"

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/nn/fake_quant_adapter.hpp>
#include <SushiAI/nn/fake_quant_options.hpp>
#include <SushiAI/nn/layers.hpp>
#include <SushiAI/nn/model_state.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>
#include <SushiAI/train/steps.hpp>

using namespace SushiAI;
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief A linear row of 4 inputs and 3 outputs. */
    using OneRow = NN::Sequential<NN::Linear>;

    /** @brief A value no entry of the row starts at. */
    constexpr double K_STALE = 3.0;

    /** @brief Gives each case an engine on the shared test runtime. */
    class Medium_OmittedEntries : public SaTest::EngineTest
    {
        protected:
            /** @brief Traces @p row and returns its state with every element at K_STALE. */
            NN::ModelState stale_state(OneRow& row)
            {
                SA_EXPECT_OK(Train::build_classifier(row, 2, 4, 3).status());
                NN::ModelState state =
                    SaTest::require_value(NN::ModelState::create(backend().engine(), row));
                for (const NN::StateEntry& entry : state.entries())
                {
                    SaTest::write_tensor(
                        *SaTest::require_value(state.tensor(entry.state)),
                        std::vector<double>(static_cast<std::size_t>(entry.shape.num_elements()),
                                            K_STALE));
                }

                return state;
            }

            /** @brief Returns the values of the entry @p name of @p state. */
            static std::vector<double> values_of(NN::ModelState& state, const char* name)
            {
                return SaTest::read_tensor(*SaTest::require_value(state.tensor(name)));
            }
    };
} // namespace

/** @brief Tests that the scales of a quantised row take the zero they declare. */
TEST_F(Medium_OmittedEntries, AnAdapterEntryTakesTheStartItDeclares)
{
    OneRow row(NN::Linear{4, 3});
    row.layer<0>().adapter.attach(std::make_unique<NN::FakeQuantAdapter>(NN::FakeQuantOptions{}));
    NN::ModelState state = stale_state(row);

    SA_EXPECT_OK(Apps::draw_omitted_entries(backend(), state));

    EXPECT_EQ(values_of(state, "0.weight_scale"), std::vector<double>(3, 0.0));
    EXPECT_EQ(values_of(state, "0.activation_scale"), std::vector<double>(1, 0.0));
}

/** @brief Tests that a state a checkpoint always supplies whole keeps its values. */
TEST_F(Medium_OmittedEntries, AStateWithoutAnAdapterIsNotDrawn)
{
    OneRow row(NN::Linear{4, 3});
    NN::ModelState state = stale_state(row);

    SA_EXPECT_OK(Apps::draw_omitted_entries(backend(), state));

    EXPECT_EQ(values_of(state, "0.weight"), std::vector<double>(12, K_STALE));
    EXPECT_EQ(values_of(state, "0.bias"), std::vector<double>(3, K_STALE));
}

/** @brief Tests that an entry the load skips by a pattern is drawn. */
TEST_F(Medium_OmittedEntries, AnEntryAFreshPatternNamesIsDrawn)
{
    OneRow row(NN::Linear{4, 3});
    NN::ModelState state = stale_state(row);

    SA_EXPECT_OK(
        Apps::draw_omitted_entries(backend(), state, {}, std::vector<std::string>{"0.bias"}));

    EXPECT_EQ(values_of(state, "0.bias"), std::vector<double>(3, 0.0));
}
