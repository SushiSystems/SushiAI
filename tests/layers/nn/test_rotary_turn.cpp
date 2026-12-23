/**************************************************************************/
/* test_rotary_turn.cpp                                                   */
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
 * @file test_rotary_turn.cpp
 * @brief Tests RotaryTurn over sequences and maps against the rotation of each pair.
 * @author Mustafa Garip
 */

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/nn/host_table.hpp>
#include <SushiAI/nn/rotary_turn.hpp>
#include <SushiAI/nn/trace.hpp>
#include <support/gradient_probe.hpp>
#include <tolerance.hpp>

#include "layer_run.hpp"

using namespace SushiAI;
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief The rounded operations behind one turned channel. */
    constexpr std::size_t K_OPERATIONS = 8;

    /** @brief Returns @p layer run over @p input of @p shape, with its angle tables filled. */
    std::vector<double> turned(ExecutionBackend& backend, NN::RotaryTurn& layer,
                               const Shape& shape, const std::vector<double>& input)
    {
        NN::HostTableList tables;

        return SaTest::run_layer(
            backend, shape, input,
            [&](const Graph::GraphBuilder& builder, Graph::ValueID x) {
                NN::Trace trace = NN::Trace::evaluation(builder);
                trace.collect_tables(tables);
                return layer.forward(trace, x);
            },
            [&tables](const Graph::Graph&) {
                SaTest::LeafValues leaves;
                for (const NN::HostTable& table : tables.tables())
                    leaves.emplace_back(table.leaf, table.values);

                return leaves;
            });
    }

    /** @brief Expects the pair (@p a, @p b) turned by @p angle at @p x and @p y. */
    void expect_turned(double x, double y, double a, double b, double angle)
    {
        EXPECT_TRUE(TestSupport::is_within(TestSupport::measure_relative_error<double>(
            x, a * std::cos(angle) - b * std::sin(angle), K_OPERATIONS)));
        EXPECT_TRUE(TestSupport::is_within(TestSupport::measure_relative_error<double>(
            y, b * std::cos(angle) + a * std::sin(angle), K_OPERATIONS)));
    }

    class Medium_RotaryTurn : public SaTest::EngineTest {};
} // namespace

/** @brief Tests that row t of a sequence turns pair p by t * base^(-p / pairs). */
TEST_F(Medium_RotaryTurn, TurnsASequenceByItsPosition)
{
    NN::RotaryTurn layer{};
    const std::vector<double> input{1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0};

    const std::vector<double> out = turned(backend(), layer, Shape{1, 2, 4}, input);

    ASSERT_EQ(out.size(), input.size());
    for (std::size_t row = 0; row < 2; ++row)
    {
        for (std::size_t pair = 0; pair < 2; ++pair)
        {
            const std::size_t first = row * 4 + pair;
            expect_turned(out[first], out[first + 2], input[first], input[first + 2],
                          NN::rotary_angle(static_cast<std::int64_t>(row),
                                           static_cast<std::int64_t>(pair), 2));
        }
    }
}

/** @brief Tests that a map turns its first pairs by y and its other pairs by x. */
TEST_F(Medium_RotaryTurn, TurnsAMapByItsRowAndItsColumn)
{
    NN::RotaryTurn layer{};
    std::vector<double> input;
    for (int i = 0; i < 16; ++i)
        input.push_back(0.5 * i - 3.25);

    const std::vector<double> out = turned(backend(), layer, Shape{1, 2, 2, 4}, input);

    ASSERT_EQ(out.size(), input.size());
    for (std::size_t y = 0; y < 2; ++y)
    {
        for (std::size_t x = 0; x < 2; ++x)
        {
            const std::size_t at = (y * 2 + x) * 4;
            expect_turned(out[at], out[at + 2], input[at], input[at + 2],
                          static_cast<double>(y));
            expect_turned(out[at + 1], out[at + 3], input[at + 1], input[at + 3],
                          static_cast<double>(x));
        }
    }
}

/** @brief Tests that a map row needs widths in fours and a sequence row in pairs. */
TEST(Small_RotaryTurn, AModelFileRowChecksItsWidth)
{
    SA_EXPECT_OK(SaTest::one_row_model("[3, 6]", R"({"type": "rotary_turn"})").status());
    SA_EXPECT_FAILURE(
        SaTest::one_row_model("[2, 2, 6]", R"({"type": "rotary_turn"})").status(),
        StatusCode::InvalidDescription, "multiples of 4");
}

/** @brief Tests that the grid tables leave the leading rows unturned and turn y before x. */
TEST(Small_RotaryTurn, GridTablesLeaveTheLeadingRowsUnturned)
{
    const NN::RotaryTables tables = NN::rotary_grid_tables(1, 2, 3, 2);

    ASSERT_EQ(tables.cosines.size(), 14u);
    EXPECT_EQ(tables.cosines[0], 1.0);
    EXPECT_EQ(tables.cosines[1], 1.0);
    EXPECT_EQ(tables.sines[0], 0.0);
    EXPECT_EQ(tables.sines[1], 0.0);
    // Row 1 + 1 * 3 + 2 is y = 1, x = 2.
    EXPECT_EQ(tables.cosines[12], std::cos(NN::rotary_angle(1, 0, 1)));
    EXPECT_EQ(tables.cosines[13], std::cos(NN::rotary_angle(2, 0, 1)));
}
