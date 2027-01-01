/**************************************************************************/
/* test_host_readback.cpp                                                 */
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
 * @file test_host_readback.cpp
 * @brief Unit tests for Vision::Inference::HostReadback initial state and empty refresh.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <vector>
#include <gtest/gtest.h>

#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiRuntime/core/span.hpp>

#include <SushiAI/allocation/allocation.hpp>
#include <SushiAI/allocation/host_copy.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>
#include <SushiAI/vision/inference/host_readback.hpp>

namespace SushiAI::Vision::Inference
{
    namespace
    {
        /** @brief Provides the device the outputs live on. */
        class Medium_VisionHostReadback : public SushiAI::Test::EngineTest
        {

        };
    } // namespace

    /** @brief Tests that a read-back without outputs refreshes and clears. */
    TEST(Small_VisionHostReadback, DefaultConstructedRefreshesAndClearsCleanly)
    {
        HostReadback readback;
        SA_EXPECT_OK(readback.refresh());
        readback.clear();
        SA_EXPECT_OK(readback.refresh());
    }

    /** @brief Tests that each refresh writes the present values of every output to its view. */
    TEST_F(Medium_VisionHostReadback, ARefreshThroughTheBackendCopiesEveryOutput)
    {
        SA_ASSERT_OK_AND_ASSIGN(SushiBLAS::Tensor first,
                                allocate_tensor(*engine, Shape{2, 2}));
        SA_ASSERT_OK_AND_ASSIGN(SushiBLAS::Tensor second, allocate_tensor(*engine, Shape{3}));
        HostReadback readback(backend());
        SA_ASSERT_OK_AND_ASSIGN(const SushiRuntime::span<const float> first_values,
                                readback.bind(first));
        SA_ASSERT_OK_AND_ASSIGN(const SushiRuntime::span<const float> second_values,
                                readback.bind(second));

        SushiAI::Test::write_tensor(first, std::vector<double>{1.0, 2.0, 3.0, 4.0});
        SushiAI::Test::write_tensor(second, std::vector<double>{5.0, 6.0, 7.0});
        SA_EXPECT_OK(readback.refresh());

        EXPECT_EQ(std::vector<float>(first_values.begin(), first_values.end()),
                  (std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f}));
        EXPECT_EQ(std::vector<float>(second_values.begin(), second_values.end()),
                  (std::vector<float>{5.0f, 6.0f, 7.0f}));

        SushiAI::Test::write_tensor(second, std::vector<double>{-5.0, -6.0, -7.0});
        SA_EXPECT_OK(readback.refresh());
        EXPECT_EQ(second_values[2], -7.0f);
    }

    /** @brief Tests that an output of another element type is refused. */
    TEST_F(Medium_VisionHostReadback, AHalfOutputIsRefused)
    {
        SA_ASSERT_OK_AND_ASSIGN(const SushiBLAS::Tensor output,
                                allocate_tensor(*engine, Shape{2}, DType::Half));
        HostReadback readback(backend());

        SA_EXPECT_FAILURE(readback.bind(output), StatusCode::InvalidDescription, "float32");
    }

    /** @brief Tests that an INT64 output is copied beside a float32 one. */
    TEST_F(Medium_VisionHostReadback, ARefreshCopiesAnIndexOutput)
    {
        SA_ASSERT_OK_AND_ASSIGN(SushiBLAS::Tensor values, allocate_tensor(*engine, Shape{1}));
        SA_ASSERT_OK_AND_ASSIGN(SushiBLAS::Tensor indices,
                                allocate_tensor(*engine, Shape{3}, DType::Int64));
        HostReadback readback(backend());
        SA_ASSERT_OK_AND_ASSIGN(const SushiRuntime::span<const float> copied_values,
                                readback.bind(values));
        SA_ASSERT_OK_AND_ASSIGN(const SushiRuntime::span<const std::int64_t> copied_indices,
                                readback.bind_indices(indices));

        SushiAI::Test::write_tensor(values, std::vector<double>{0.5});
        const std::vector<std::int64_t> written = {7, 0, 8399};
        SA_EXPECT_OK(write_elements(indices, 0, SushiRuntime::span<const std::int64_t>(
                                                    written.data(), written.size())));
        SA_EXPECT_OK(readback.refresh());

        EXPECT_EQ(copied_values[0], 0.5f);
        EXPECT_EQ(std::vector<std::int64_t>(copied_indices.begin(), copied_indices.end()), written);
    }

    /** @brief Tests that a float32 output is refused as a list of indices. */
    TEST_F(Medium_VisionHostReadback, AFloatOutputIsNoListOfIndices)
    {
        SA_ASSERT_OK_AND_ASSIGN(const SushiBLAS::Tensor output,
                                allocate_tensor(*engine, Shape{2}));
        HostReadback readback(backend());

        SA_EXPECT_FAILURE(readback.bind_indices(output), StatusCode::InvalidDescription, "int64");
    }
} // namespace SushiAI::Vision::Inference
