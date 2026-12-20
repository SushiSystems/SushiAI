/**************************************************************************/
/* test_ema_slots.cpp                                                     */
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
 * @file test_ema_slots.cpp
 * @brief Tests the list of the tensors of a model that a weight average follows.
 * @author Mustafa Garip
 * @see tests/layers/train/test_ema_slots.md
 */

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/nn/model_state.hpp>
#include <SushiAI/optim/weight_ema.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>
#include <SushiAI/train/ema_slots.hpp>

using namespace SushiAI;

namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief Describes an entry of two elements for ModelState::from_entries. */
    NN::StateEntry make_entry(std::string name, NN::StateKind kind, std::uint64_t state,
                              DType dtype)
    {
        NN::StateEntry entry;
        entry.name = std::move(name);
        entry.kind = kind;
        entry.state = Graph::StateID{state};
        entry.shape = Shape{2};
        entry.dtype = dtype;
        return entry;
    }

    /** @brief Returns a weight, a running mean and a count of whole numbers. */
    std::vector<NN::StateEntry> mixed_entries()
    {
        return {make_entry("0.weight", NN::StateKind::Parameter, 1, DType::Float32),
                make_entry("1.running_mean", NN::StateKind::Buffer, 2, DType::Float32),
                make_entry("1.batches", NN::StateKind::Buffer, 3, DType::Int64)};
    }

    /** @brief Returns the names of @p slots, in their order. */
    std::vector<std::string> names_of(const std::vector<Optim::EMASlot>& slots)
    {
        std::vector<std::string> names;
        for (const Optim::EMASlot& slot : slots)
            names.push_back(slot.name);
        return names;
    }

    /** @brief Provides the engine the states of the cases allocate on. */
    class Medium_EMASlots : public SaTest::EngineTest
    {
    };
} // namespace

/** @brief Tests that a float parameter and a float buffer are slots, in entry order. */
TEST_F(Medium_EMASlots, AFloatParameterAndAFloatBufferAreSlotsInEntryOrder)
{
    SA_ASSERT_OK_AND_ASSIGN(NN::ModelState state,
                            NN::ModelState::from_entries(*engine, mixed_entries()));

    SA_ASSERT_OK_AND_ASSIGN(const std::vector<Optim::EMASlot> slots,
                            Train::bind_ema_slots(state));

    EXPECT_THAT(names_of(slots), ::testing::ElementsAre("0.weight", "1.running_mean"));
}

/** @brief Tests that a slot shares the storage of the tensor of the state. */
TEST_F(Medium_EMASlots, ASlotSharesTheStorageOfItsTensor)
{
    SA_ASSERT_OK_AND_ASSIGN(NN::ModelState state,
                            NN::ModelState::from_entries(*engine, mixed_entries()));
    SA_ASSERT_OK_AND_ASSIGN(const std::vector<Optim::EMASlot> slots,
                            Train::bind_ema_slots(state));
    SA_ASSERT_OK_AND_ASSIGN(SushiBLAS::Tensor* const weight, state.tensor("0.weight"));

    SaTest::write_tensor(*weight, std::vector<double>{3.0, -4.0});

    EXPECT_THAT(SaTest::read_tensor(slots.front().source), ::testing::ElementsAre(3.0, -4.0));
}

/** @brief Tests that a state of whole numbers alone is refused. */
TEST_F(Medium_EMASlots, AStateWithNoFloatTensorIsRefused)
{
    SA_ASSERT_OK_AND_ASSIGN(
        NN::ModelState state,
        NN::ModelState::from_entries(
            *engine, {make_entry("1.batches", NN::StateKind::Buffer, 3, DType::Int64)}));

    SA_EXPECT_FAILURE(Train::bind_ema_slots(state), StatusCode::InvalidDescription,
                      "no float32 or float64 tensor");
}
