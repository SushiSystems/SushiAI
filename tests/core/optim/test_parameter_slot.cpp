/**************************************************************************/
/* test_parameter_slot.cpp                                                */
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
 * @file test_parameter_slot.cpp
 * @brief Tests the check of a list of parameter slots.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiRuntime/core/span.hpp>

#include <SushiAI/allocation/allocation.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/optim/parameter_slot.hpp>
#include <SushiAI/shape/shape.hpp>

#include "transform_run.hpp"

using namespace SushiAI;

namespace
{
    /** @brief Provides slots whose two tensors may disagree. */
    class Small_ParameterSlot : public TransformTest::TransformRun
    {
        protected:
            /** @brief Returns a slot of two elements whose tensors have the stated types. */
            Optim::ParameterSlot typed_slot(DType parameter, DType gradient)
            {
                const Shape shape{2};
                return Optim::ParameterSlot{
                    "weight",
                    SushiAI::Test::require_value(
                        allocate_tensor(backend.engine(), shape, parameter)),
                    SushiAI::Test::require_value(
                        allocate_tensor(backend.engine(), shape, gradient))};
            }

            /** @brief Returns the status of the check of the one slot @p slot. */
            Status check(const Optim::ParameterSlot& slot)
            {
                return Optim::validate_slots(
                    SushiRuntime::span<const Optim::ParameterSlot>(&slot, 1));
            }
    };
} // namespace

/** @brief Tests that a float32 and a float64 slot pass the check together. */
TEST_F(Small_ParameterSlot, SlotsOfRealFloatsPass)
{
    const std::vector<Optim::ParameterSlot> slots{
        typed_slot(DType::Float32, DType::Float32),
        typed_slot(DType::Float64, DType::Float64)};

    SA_EXPECT_OK(Optim::validate_slots(
        SushiRuntime::span<const Optim::ParameterSlot>(slots.data(), slots.size())));
}

/** @brief Tests that an empty list passes the check. */
TEST_F(Small_ParameterSlot, NoSlotPasses)
{
    SA_EXPECT_OK(Optim::validate_slots(SushiRuntime::span<const Optim::ParameterSlot>()));
}

/** @brief Tests that a gradient of another element count is refused by name. */
TEST_F(Small_ParameterSlot, AGradientOfAnotherSizeIsRefused)
{
    const Optim::ParameterSlot slot{"weight", tensor_of({1.0, 2.0}, Shape{2}),
                                    tensor_of({1.0, 2.0, 3.0}, Shape{3})};

    SA_EXPECT_FAILURE(check(slot), StatusCode::InvalidDescription, "'weight'", "2 elements",
                      "gradient has 3");
}

/** @brief Tests that a gradient of another element type is refused by name. */
TEST_F(Small_ParameterSlot, AGradientOfAnotherTypeIsRefused)
{
    SA_EXPECT_FAILURE(check(typed_slot(DType::Float32, DType::Float64)),
                      StatusCode::InvalidDescription, "'weight'", "float32", "float64");
}

/** @brief Tests that a parameter that is no real float is refused. */
TEST_F(Small_ParameterSlot, AnIntegerParameterIsRefused)
{
    SA_EXPECT_FAILURE(check(typed_slot(DType::Int32, DType::Int32)),
                      StatusCode::InvalidDescription, "int32", "real floating");
}

/** @brief Tests that a half-precision parameter is refused. */
TEST_F(Small_ParameterSlot, AHalfParameterIsRefused)
{
    SA_EXPECT_FAILURE(check(typed_slot(DType::Half, DType::Half)),
                      StatusCode::InvalidDescription, "half precision");
}

/** @brief Tests that a slot counts its units along the first axis unless told otherwise. */
TEST_F(Small_ParameterSlot, ASlotStatesTheFirstAxisAsItsUnitAxis)
{
    const Optim::ParameterSlot slot = typed_slot(DType::Float32, DType::Float32);

    EXPECT_EQ(slot.unit_axis, 0);
    EXPECT_EQ(slot.original_shape.rank(), 0);
    EXPECT_TRUE(slot.decays);
}
