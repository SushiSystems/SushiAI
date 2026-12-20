/**************************************************************************/
/* test_tensor_snapshot.cpp                                               */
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
 * @file test_tensor_snapshot.cpp
 * @brief Tests TensorSnapshot: what a host copy of tensors holds and what it writes back.
 * @author Mustafa Garip
 * @see tests/layers/train/test_tensor_snapshot.md
 */

#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiRuntime/core/span.hpp>

#include <SushiAI/allocation/allocation.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/execution/host_execution_backend.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>
#include <SushiAI/train/tensor_snapshot.hpp>

using namespace SushiAI;
using Train::TensorSnapshot;

namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief Holds the six values the float32 tensor of a case starts with. */
    const std::vector<double> K_FIRST = {1.0, -2.0, 3.5, 0.0, 0.25, 8.0};

    /** @brief Holds the two values the float64 tensor of a case starts with. */
    const std::vector<double> K_SECOND = {0.1, -7.0};

    /** @brief Provides a float32 tensor of two rows by three and a float64 tensor of two. */
    class Small_TensorSnapshot : public ::testing::Test
    {
        protected:
            /** @brief Allocates the two tensors and writes K_FIRST and K_SECOND into them. */
            void SetUp() override
            {
                const std::vector<int64_t> matrix = {2, 3};
                const std::vector<int64_t> pair = {2};
                SA_ASSERT_OK_AND_ASSIGN(
                    first, allocate_tensor(backend.engine(),
                                           SushiRuntime::span<const int64_t>(matrix.data(), 2),
                                           DType::Float32));
                SA_ASSERT_OK_AND_ASSIGN(
                    second, allocate_tensor(backend.engine(),
                                            SushiRuntime::span<const int64_t>(pair.data(), 1),
                                            DType::Float64));
                SaTest::write_tensor(first, K_FIRST);
                SaTest::write_tensor(second, K_SECOND);
            }

            /** @brief Returns a snapshot of the two tensors. */
            TensorSnapshot take_both()
            {
                const std::vector<SushiBLAS::Tensor> tensors = {first, second};
                return SaTest::require_value(TensorSnapshot::take(
                    SushiRuntime::span<const SushiBLAS::Tensor>(tensors.data(), tensors.size())));
            }

            /** @brief Overwrites both tensors with nines. */
            void overwrite()
            {
                SaTest::write_tensor(first, std::vector<double>(6, 9.0));
                SaTest::write_tensor(second, std::vector<double>(2, 9.0));
            }

            HostExecutionBackend backend; /**< The host adapter the tensors are allocated on. */
            SushiBLAS::Tensor first;      /**< The float32 tensor. */
            SushiBLAS::Tensor second;     /**< The float64 tensor. */
    };
} // namespace

/** @brief Tests that a restore writes back what the tensors held when the snapshot was taken. */
TEST_F(Small_TensorSnapshot, ARestoreWritesBackWhatTheTensorsHeld)
{
    const TensorSnapshot snapshot = take_both();
    overwrite();

    SA_EXPECT_OK(snapshot.restore());

    EXPECT_EQ(SaTest::read_tensor(first), K_FIRST);
    EXPECT_EQ(SaTest::read_tensor(second), K_SECOND);
}

/** @brief Tests that a snapshot can be restored more than once. */
TEST_F(Small_TensorSnapshot, ARestoreMayBeRepeated)
{
    const TensorSnapshot snapshot = take_both();
    overwrite();
    SA_EXPECT_OK(snapshot.restore());
    overwrite();

    SA_EXPECT_OK(snapshot.restore());

    EXPECT_EQ(SaTest::read_tensor(first), K_FIRST);
    EXPECT_EQ(SaTest::read_tensor(second), K_SECOND);
}

/** @brief Tests that a snapshot counts its tensors and the bytes of their elements. */
TEST_F(Small_TensorSnapshot, ASnapshotCountsItsTensorsAndBytes)
{
    const TensorSnapshot snapshot = take_both();

    EXPECT_EQ(snapshot.tensor_count(), 2u);
    EXPECT_EQ(snapshot.byte_count(), 6u * 4u + 2u * 8u);
}

/** @brief Tests that a snapshot of no tensor holds nothing and restores nothing. */
TEST_F(Small_TensorSnapshot, ASnapshotOfNoTensorRestoresNothing)
{
    SA_ASSERT_OK_AND_ASSIGN(
        const TensorSnapshot snapshot,
        TensorSnapshot::take(SushiRuntime::span<const SushiBLAS::Tensor>()));

    SA_EXPECT_OK(snapshot.restore());

    EXPECT_EQ(snapshot.tensor_count(), 0u);
    EXPECT_EQ(snapshot.byte_count(), 0u);
    EXPECT_EQ(SaTest::read_tensor(first), K_FIRST);
}

/** @brief Tests that a default snapshot holds nothing. */
TEST(Small_TensorSnapshotDefault, ADefaultSnapshotHoldsNothing)
{
    const TensorSnapshot snapshot;

    EXPECT_EQ(snapshot.tensor_count(), 0u);
    SA_EXPECT_OK(snapshot.restore());
}
