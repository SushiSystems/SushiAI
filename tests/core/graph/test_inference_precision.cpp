/**************************************************************************/
/* test_inference_precision.cpp                                           */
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
 * @file test_inference_precision.cpp
 * @brief Tests which operations InferencePrecisionPolicy narrows and what make() accepts.
 * @author Mustafa Garip
 */

#include <string>
#include <gtest/gtest.h>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/inference_precision.hpp>
#include <SushiAI/ops/ops.hpp>
#include <support/test_names.hpp>

using namespace SushiAI;
using Graph::InferencePrecisionPolicy;

namespace
{
    /** @brief Runs once per operation a forward pass computes in the low type. */
    class Small_InferenceNarrow : public ::testing::TestWithParam<Ops::OpName>
    {

    };

    /** @brief Runs once per operation that keeps its type. */
    class Small_InferenceWide : public ::testing::TestWithParam<Ops::OpName>
    {

    };

    /** @brief Names a row by its operation. */
    std::string operation_name(const ::testing::TestParamInfo<Ops::OpName>& info)
    {
        return Test::parameter_name(info.param.name);
    }

    /** @brief Returns what the HALF policy gives a result of @p op declared as @p declared. */
    DType chosen(OpID op, DType declared)
    {
        const InferencePrecisionPolicy policy = InferencePrecisionPolicy::make(DType::Half).value();
        Graph::PrecisionQuery query{};
        query.op = op;
        query.declared = declared;
        return policy.choose(query).dtype;
    }
} // namespace

/** @brief Tests that a product, an activation or a move of elements takes HALF. */
TEST_P(Small_InferenceNarrow, TheForwardPassComputesItInHalf)
{
    EXPECT_EQ(chosen(GetParam().id, DType::Float32), DType::Half);
}

INSTANTIATE_TEST_SUITE_P(Rows, Small_InferenceNarrow,
                         ::testing::Values(Ops::K_MATMUL, Ops::K_CONVOLUTION,
                                           Ops::K_CONVOLUTION_SILU, Ops::K_CONVOLUTION_MISH,
                                           Ops::K_BIAS_ADD, Ops::K_SILU, Ops::K_MISH,
                                           Ops::K_SIGMOID, Ops::K_ADD, Ops::K_CONCAT_CHANNELS,
                                           Ops::K_SLICE_CHANNELS, Ops::K_MAXPOOL2D,
                                           Ops::K_UPSAMPLE2D, Ops::K_TRANSPOSE,
                                           Ops::K_DEPTHWISE_CONV2D),
                         operation_name);

/** @brief Tests that a root, a quotient, a sum or a normalisation keeps FLOAT32. */
TEST_P(Small_InferenceWide, TheForwardPassKeepsItsType)
{
    EXPECT_EQ(chosen(GetParam().id, DType::Float32), DType::Float32);
}

INSTANTIATE_TEST_SUITE_P(Rows, Small_InferenceWide,
                         ::testing::Values(Ops::K_EXP, Ops::K_DIV, Ops::K_SQRT, Ops::K_LOG_SOFTMAX,
                                           Ops::K_GELU, Ops::K_SUM_ROWS, Ops::K_SPATIAL_MEAN,
                                           Ops::K_BATCHNORM2D, Ops::K_LAYER_NORM, Ops::K_CAST,
                                           Ops::K_LEAF),
                         operation_name);

/** @brief Tests that a convolution takes HALF only where its channels come in whole loads of 8. */
TEST(Small_InferencePrecisionPolicy, AConvolutionOverThreeChannelsKeepsItsType)
{
    const InferencePrecisionPolicy policy = InferencePrecisionPolicy::make(DType::Half).value();
    const OpID convolution = Ops::K_CONVOLUTION_SILU.id;

    EXPECT_EQ(policy.choose({convolution, DType::Float32, 3}).dtype, DType::Float32);
    EXPECT_EQ(policy.choose({convolution, DType::Float32, 24}).dtype, DType::Half);
}

/** @brief Tests that an operation already in HALF and an integer one keep their types. */
TEST(Small_InferencePrecisionPolicy, NothingWidensAndNoIntegerNarrows)
{
    EXPECT_EQ(chosen(Ops::K_MATMUL.id, DType::Half), DType::Half);
    EXPECT_EQ(chosen(Ops::K_ADD.id, DType::Int32), DType::Int32);
}

/** @brief Tests that make refuses a type that is no real float. */
TEST(Small_InferencePrecisionPolicy, MakeRefusesATypeThatIsNoRealFloat)
{
    SA_EXPECT_FAILURE(InferencePrecisionPolicy::make(DType::Int32), StatusCode::InvalidDescription,
                      "narrows to half, float32 or float64");
}
