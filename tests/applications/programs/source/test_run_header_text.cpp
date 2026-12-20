/**************************************************************************/
/* test_run_header_text.cpp                                               */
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
 * @file test_run_header_text.cpp
 * @brief Tests the update line of a run's header and the count of its learnable scalars.
 * @author Mustafa Garip
 * @see tests/applications/programs/source/test_run_header_text.md
 */

#include "run_header_text.hpp"

#include <vector>

#include <gtest/gtest.h>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/nn/model_state.hpp>
#include <SushiAI/shape/shape.hpp>

using namespace SushiAI;

namespace
{
    /** @brief Returns a record of @p kind with @p shape. */
    NN::StateEntry make_entry(NN::StateKind kind, const Shape& shape)
    {
        NN::StateEntry entry;
        entry.kind = kind;
        entry.shape = shape;
        return entry;
    }
} // namespace

/** @brief Tests that an update of one batch is every batch. */
TEST(Small_RunHeaderText, AnUpdateOfOneBatchIsEveryBatch)
{
    EXPECT_EQ(Apps::describe_update(1), "every batch");
}

/** @brief Tests that an update of several batches names their mean gradient. */
TEST(Small_RunHeaderText, AnUpdateOfSeveralBatchesNamesTheirMeanGradient)
{
    EXPECT_EQ(Apps::describe_update(4), "the mean gradient of 4 batches");
}

/** @brief Tests that the learnable scalars count the parameters and leave the buffers out. */
TEST(Small_RunHeaderText, TheLearnableScalarsLeaveTheBuffersOut)
{
    const std::vector<NN::StateEntry> entries = {
        make_entry(NN::StateKind::Parameter, Shape{8, 6}),
        make_entry(NN::StateKind::Buffer, Shape{8}),
        make_entry(NN::StateKind::Parameter, Shape{4})};

    EXPECT_EQ(Apps::learnable_scalars(
                  SushiRuntime::span<const NN::StateEntry>(entries.data(), entries.size())),
              52);
}

/** @brief Tests that no record holds no learnable scalar. */
TEST(Small_RunHeaderText, NoRecordHoldsNoLearnableScalar)
{
    EXPECT_EQ(Apps::learnable_scalars(SushiRuntime::span<const NN::StateEntry>()), 0);
}
