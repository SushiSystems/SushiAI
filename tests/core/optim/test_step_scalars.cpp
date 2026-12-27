/**************************************************************************/
/* test_step_scalars.cpp                                                  */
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
 * @file test_step_scalars.cpp
 * @brief Tests that StepScalars holds a zeroed buffer at one address and rewrites it in place.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/execution/host_execution_backend.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/optim/step_scalars.hpp>

using namespace SushiAI;
using Optim::check_scalar_range;
using Optim::check_scalar_write;
using Optim::StepScalars;

namespace
{
    /** @brief Provides the host engine every buffer is allocated from. */
    class Small_StepScalars : public ::testing::Test
    {
        protected:
            /** @brief Reads the slots of @p scalars into a vector. */
            static std::vector<float> slots_of(const StepScalars& scalars)
            {
                return std::vector<float>(scalars.device_pointer(),
                                          scalars.device_pointer() + scalars.count());
            }

            /** @brief Reads the float64 slots of @p scalars into a vector. */
            static std::vector<double> double_slots_of(const StepScalars& scalars)
            {
                return std::vector<double>(scalars.double_device_pointer(),
                                           scalars.double_device_pointer() + scalars.count());
            }

            /** @brief Holds the host adapter the buffers are allocated from. */
            HostExecutionBackend backend;
    };

    /** @brief Holds the slot count of every buffer of this file. */
    constexpr std::size_t K_COUNT = 3;

    /** @brief Views @p values as the span write() takes. */
    SushiRuntime::span<const double> span_of(const std::vector<double>& values)
    {
        return SushiRuntime::span<const double>(values.data(), values.size());
    }
} // namespace

/** @brief Tests that a buffer of no slot is refused. */
TEST_F(Small_StepScalars, AZeroCountIsRefused)
{
    SA_EXPECT_FAILURE(StepScalars::make(backend.engine(), 0), StatusCode::InvalidDescription,
                      "at least one slot");
}

/** @brief Tests that a new buffer holds its count of zeros. */
TEST_F(Small_StepScalars, ANewBufferHoldsZeros)
{
    SA_ASSERT_OK_AND_ASSIGN(const StepScalars scalars,
                            StepScalars::make(backend.engine(), K_COUNT));

    ASSERT_NE(scalars.device_pointer(), nullptr);
    EXPECT_EQ(scalars.count(), K_COUNT);
    EXPECT_EQ(slots_of(scalars), std::vector<float>(K_COUNT, 0.0f));
    EXPECT_EQ(double_slots_of(scalars), std::vector<double>(K_COUNT, 0.0));
}

/** @brief Tests that a write keeps every value in float64 and rounds it once to float32. */
TEST_F(Small_StepScalars, AWriteKeepsEveryValueAndItsFloat32Rounding)
{
    SA_ASSERT_OK_AND_ASSIGN(StepScalars scalars, StepScalars::make(backend.engine(), K_COUNT));
    const std::vector<double> values{0.1, -2.0, 0.999};

    scalars.write(span_of(values));

    EXPECT_EQ(double_slots_of(scalars), values);
    EXPECT_EQ(slots_of(scalars), (std::vector<float>{0.1f, -2.0f, 0.999f}));
}

/** @brief Tests that a write leaves the buffer at the address a kernel captured. */
TEST_F(Small_StepScalars, AWriteKeepsTheAddress)
{
    SA_ASSERT_OK_AND_ASSIGN(StepScalars scalars, StepScalars::make(backend.engine(), K_COUNT));
    const float* const before = scalars.device_pointer();
    const double* const doubles_before = scalars.double_device_pointer();

    scalars.write(span_of(std::vector<double>{0.5, -2.0, 3.25}));

    EXPECT_EQ(scalars.device_pointer(), before);
    EXPECT_EQ(scalars.double_device_pointer(), doubles_before);
}

/** @brief Tests that a moved buffer keeps the address a kernel captured. */
TEST_F(Small_StepScalars, AMoveKeepsTheAddress)
{
    SA_ASSERT_OK_AND_ASSIGN(StepScalars scalars, StepScalars::make(backend.engine(), K_COUNT));
    const float* const captured = scalars.device_pointer();
    const double* const captured_doubles = scalars.double_device_pointer();

    const StepScalars moved(std::move(scalars));

    EXPECT_EQ(moved.device_pointer(), captured);
    EXPECT_EQ(moved.double_device_pointer(), captured_doubles);
    EXPECT_EQ(moved.count(), K_COUNT);
}

/** @brief Tests that a write of another count of values is refused with both counts. */
TEST(Small_StepScalarsWriteLength, AWriteOfAnotherLengthIsRefusedWithBothCounts)
{
    SA_EXPECT_FAILURE(check_scalar_write(3, 2), StatusCode::InvalidDescription, "holds 3 slots",
                      "2 values");
}

/** @brief Tests that a write of exactly the buffer's count of values is accepted. */
TEST(Small_StepScalarsWriteLength, AWriteOfTheBuffersCountIsAccepted)
{
    SA_EXPECT_OK(check_scalar_write(3, 3));
}

/** @brief Tests that a ranged write replaces its range and leaves the slots around it. */
TEST_F(Small_StepScalars, AWriteAtReplacesOnlyItsRange)
{
    SA_ASSERT_OK_AND_ASSIGN(StepScalars scalars, StepScalars::make(backend.engine(), K_COUNT));
    scalars.write(span_of(std::vector<double>{0.5, -2.0, 3.25}));

    scalars.write_at(1, span_of(std::vector<double>{0.1}));

    EXPECT_EQ(slots_of(scalars), (std::vector<float>{0.5f, 0.1f, 3.25f}));
    EXPECT_EQ(double_slots_of(scalars), (std::vector<double>{0.5, 0.1, 3.25}));
}

/** @brief Tests that a ranged write that runs past the buffer is refused with its numbers. */
TEST(Small_StepScalarsWriteLength, AWriteAtPastTheBufferIsRefusedWithItsNumbers)
{
    SA_EXPECT_FAILURE(check_scalar_range(3, 2, 2), StatusCode::InvalidDescription,
                      "holds 3 slots", "2 values", "from slot 2");
}

/** @brief Tests that a ranged write that starts past the buffer is refused. */
TEST(Small_StepScalarsWriteLength, AWriteAtThatStartsPastTheBufferIsRefused)
{
    SA_EXPECT_FAILURE(check_scalar_range(3, 4, 0), StatusCode::InvalidDescription,
                      "from slot 4");
}

/** @brief Tests that a ranged write that ends at the last slot is accepted. */
TEST(Small_StepScalarsWriteLength, AWriteAtThatEndsAtTheLastSlotIsAccepted)
{
    SA_EXPECT_OK(check_scalar_range(3, 1, 2));
}
