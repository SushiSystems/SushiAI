/**************************************************************************/
/* test_fake_quant_options.cpp                                            */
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
 * @file test_fake_quant_options.cpp
 * @brief Tests the bit widths a fake quantisation accepts.
 * @author Mustafa Garip
 */

#include <gtest/gtest.h>

#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/nn/fake_quant_options.hpp>

using namespace SushiAI;

/** @brief Tests that 2 to 8 bits pass and that 0 leaves the activations unquantised. */
TEST(Small_FakeQuantOptions, AcceptsTwoToEightBitsAndNoActivationGrid)
{
    NN::FakeQuantOptions options;
    options.weight_bits = 2;
    options.activation_bits = 0;

    SA_EXPECT_OK(NN::check_fake_quant_options(options));
}

/** @brief Tests that a width outside the range is refused and named. */
TEST(Small_FakeQuantOptions, RefusesAWidthOutsideTheRange)
{
    NN::FakeQuantOptions weights;
    weights.weight_bits = 9;
    NN::FakeQuantOptions activations;
    activations.activation_bits = 1;

    SA_EXPECT_FAILURE(NN::check_fake_quant_options(weights), StatusCode::InvalidDescription,
                      "weight bits");
    SA_EXPECT_FAILURE(NN::check_fake_quant_options(activations),
                      StatusCode::InvalidDescription, "activation bits");
}
