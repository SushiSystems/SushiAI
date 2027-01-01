/**************************************************************************/
/* test_norm.cpp                                                          */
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
 * @file test_norm.cpp
 * @brief Tests the normalization lowering table.
 * @author Mustafa Garip
 */

#include <array>
#include <cstddef>
#include <string>
#include <gtest/gtest.h>
#include <SushiAI/ops/ops.hpp>
#include <SushiAI/graph/lowering/all.hpp>
#include <SushiAI/graph/lowering/norm.hpp>
#include <support/test_names.hpp>

using namespace SushiAI;
using Graph::LoweringRule;
using Graph::ScratchRule;

namespace
{
    /** @brief Pairs an operation with the row and the scratch rule the header names for it. */
    struct ExpectedRow
    {
        std::size_t index; /**< The position of the row in the table. */
        OpID op;             /**< The operation. */
        LoweringRule rule;   /**< The row that lowers it. */
        ScratchRule scratch; /**< Its scratch rule, or nullptr. */
    };

    /** @brief Runs once per row the header names for the norm table. */
    class Small_NormRow : public ::testing::TestWithParam<ExpectedRow>
    {

    };

    /** @brief Lists the rows of the norm table in the order the header writes them. */
    const std::array<ExpectedRow, 12> K_EXPECTED_ROWS = {{
        {0, Ops::K_BATCHNORM2D.id, &Graph::lower_batchnorm2d, nullptr},
        {1, Ops::K_BATCHNORM2D_BACKWARD.id, &Graph::lower_batchnorm2d_backward, nullptr},
        {2, Ops::K_BATCHNORM2D_SILU.id, &Graph::lower_batchnorm2d_silu, nullptr},
        {3, Ops::K_BATCHNORM2D_MISH.id, &Graph::lower_batchnorm2d_mish, nullptr},
        {4, Ops::K_BATCHNORM2D_LEAKY_RELU.id, &Graph::lower_batchnorm2d_leaky_relu, nullptr},
        {5, Ops::K_BATCHNORM2D_SILU_BACKWARD.id, &Graph::lower_batchnorm2d_silu_backward, nullptr},
        {6, Ops::K_BATCHNORM2D_MISH_BACKWARD.id, &Graph::lower_batchnorm2d_mish_backward, nullptr},
        {7, Ops::K_BATCHNORM2D_LEAKY_RELU_BACKWARD.id,
         &Graph::lower_batchnorm2d_leaky_relu_backward, nullptr},
        {8, Ops::K_CHANNEL_AFFINE.id, &Graph::lower_channel_affine, nullptr},
        {9, Ops::K_BATCHNORM_FOLD.id, &Graph::lower_batchnorm_fold, nullptr},
        {10, Ops::K_LAYER_NORM.id, &Graph::lower_layer_norm, nullptr},
        {11, Ops::K_LAYER_NORM_BACKWARD.id, &Graph::lower_layer_norm_backward, nullptr},
    }};
} // namespace

/** @brief Tests that the table holds one row for each row the header names, and no other. */
TEST(Small_NormLowerings, TheTableHoldsExactlyTheRowsTheHeaderNames)
{
    EXPECT_EQ(Graph::K_NORM_LOWERINGS.size(), K_EXPECTED_ROWS.size());
}

/** @brief Tests that a row pairs its operation with the function the header names. */
TEST_P(Small_NormRow, EachRowPairsItsOperationWithItsLowering)
{
    const ExpectedRow row = GetParam();
    const std::string name(Ops::name_of(row.op));
    ASSERT_LT(row.index, Graph::K_NORM_LOWERINGS.size());
    const Graph::LoweringEntry& entry = Graph::K_NORM_LOWERINGS[row.index];

    EXPECT_EQ(entry.op, row.op) << name;
    EXPECT_EQ(entry.rule, row.rule) << name;
    EXPECT_EQ(entry.scratch, row.scratch) << name;
    EXPECT_EQ(Graph::find_lowering(row.op), row.rule) << name;
    EXPECT_EQ(Graph::find_scratch_rule(row.op), row.scratch) << name;
}

INSTANTIATE_TEST_SUITE_P(, Small_NormRow, ::testing::ValuesIn(K_EXPECTED_ROWS),
                         [](const ::testing::TestParamInfo<ExpectedRow>& info)
                         {
                             std::string name(Ops::name_of(info.param.op));
                             name.replace(0, name.find('.') + 1, "");
                             return ::SushiAI::Test::parameter_name(name);
                         });
