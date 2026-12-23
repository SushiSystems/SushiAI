/**************************************************************************/
/* test_token_attention.cpp                                               */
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
 * @file test_token_attention.cpp
 * @brief Tests TokenAttention against the softmax of scaled dot products, head by head.
 * @author Mustafa Garip
 */

#include <cmath>
#include <cstddef>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/vision/blocks/token_attention.hpp>
#include "host_state_support.hpp"

using namespace SushiAI;
using Vision::Blocks::TokenAttention;
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief Holds the tokens, the width and the heads of the case. */
    constexpr std::size_t K_TOKENS = 3;
    constexpr std::size_t K_DIM = 4;
    constexpr std::size_t K_HEADS = 2;
    constexpr std::size_t K_HEAD_WIDTH = K_DIM / K_HEADS;

    /** @brief Returns identity blocks of the [rows, K_DIM] weight whose outputs copy the input. */
    std::vector<double> copies(std::size_t rows)
    {
        std::vector<double> weight(rows * K_DIM, 0.0);
        for (std::size_t row = 0; row < rows; ++row)
            weight[row * K_DIM + row % K_DIM] = 1.0;

        return weight;
    }

    /** @brief Writes q = k = v = x, an identity projection and zero biases. */
    std::vector<double> identity_state(const std::string& name, const Shape& shape)
    {
        if (SaTest::ends_with(name, "bias"))
            return SaTest::filled(shape, 0.0);

        return copies(static_cast<std::size_t>(shape[0]));
    }

    /** @brief Returns softmax(q q^T / sqrt(d)) q over the channels of one head of @p x. */
    std::vector<double> attend(const std::vector<double>& x, std::size_t head)
    {
        const std::size_t first = head * K_HEAD_WIDTH;
        std::vector<double> out(K_TOKENS * K_HEAD_WIDTH, 0.0);
        for (std::size_t row = 0; row < K_TOKENS; ++row)
        {
            std::vector<double> score(K_TOKENS, 0.0);
            double total = 0.0;
            for (std::size_t other = 0; other < K_TOKENS; ++other)
            {
                for (std::size_t c = 0; c < K_HEAD_WIDTH; ++c)
                    score[other] += x[row * K_DIM + first + c] * x[other * K_DIM + first + c];
                score[other] = std::exp(score[other] / std::sqrt(double(K_HEAD_WIDTH)));
                total += score[other];
            }
            for (std::size_t other = 0; other < K_TOKENS; ++other)
            {
                for (std::size_t c = 0; c < K_HEAD_WIDTH; ++c)
                    out[row * K_HEAD_WIDTH + c] +=
                        score[other] / total * x[other * K_DIM + first + c];
            }
        }

        return out;
    }
} // namespace

/** @brief Tests that each head attends over its own channels and the heads rejoin in order. */
TEST(Small_BlockTokenAttention, EachHeadAttendsOverItsOwnChannels)
{
    TokenAttention attention(K_DIM, K_HEADS, true);
    attention.rotary = false;
    const std::vector<double> x = {0.5, -0.2, 0.1, 0.3, 0.0, 0.4, -0.5, 0.2,
                                   0.3, 0.1,  0.2, -0.4};

    const std::vector<double> y = SaTest::evaluate_module(
        attention, Shape{1, K_TOKENS, K_DIM}, x, identity_state);

    ASSERT_EQ(y.size(), x.size());
    for (std::size_t head = 0; head < K_HEADS; ++head)
    {
        const std::vector<double> expected = attend(x, head);
        for (std::size_t row = 0; row < K_TOKENS; ++row)
        {
            for (std::size_t c = 0; c < K_HEAD_WIDTH; ++c)
                EXPECT_NEAR(y[row * K_DIM + head * K_HEAD_WIDTH + c],
                            expected[row * K_HEAD_WIDTH + c], 1e-12);
        }
    }
}

/** @brief Tests that a head count that does not divide the width is refused. */
TEST(Small_BlockTokenAttention, AHeadCountThatDoesNotDivideTheWidthIsRefused)
{
    SA_EXPECT_FAILURE(Vision::Blocks::check_token_heads(6, 4), StatusCode::InvalidDescription,
                      "6", "4");
}
