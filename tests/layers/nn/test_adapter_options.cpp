/**************************************************************************/
/* test_adapter_options.cpp                                               */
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
 * @file test_adapter_options.cpp
 * @brief Tests the scale and the checks of the adapter numbers.
 * @author Mustafa Garip
 */

#include <cmath>
#include <gtest/gtest.h>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/nn/adapter_options.hpp>

using namespace SushiAI;

/** @brief Tests that the scale is alpha / rank, and alpha / sqrt(rank) when stabilised. */
TEST(Small_AdapterOptions, TheScaleDividesAlphaByTheRankOrItsRoot)
{
    NN::AdapterOptions options{};
    options.rank = 16;
    options.alpha = 32.0;

    EXPECT_EQ(options.scale(), 2.0);
    options.rank_stabilized = true;
    EXPECT_EQ(options.scale(), 8.0);
}

/** @brief Tests that numbers no adapter can be built from are refused. */
TEST(Small_AdapterOptions, RefusesNumbersNoAdapterCanUse)
{
    NN::AdapterOptions rank{};
    rank.rank = 0;
    NN::AdapterOptions alpha{};
    alpha.alpha = 0.0;
    NN::AdapterOptions dropout{};
    dropout.dropout = 1.0;

    SA_EXPECT_OK(NN::check_adapter_options(NN::AdapterOptions{}));
    SA_EXPECT_FAILURE(NN::check_adapter_options(rank), StatusCode::InvalidDescription, "rank");
    SA_EXPECT_FAILURE(NN::check_adapter_options(alpha), StatusCode::InvalidDescription, "alpha");
    SA_EXPECT_FAILURE(NN::check_adapter_options(dropout), StatusCode::InvalidDescription,
                      "dropout");
}
