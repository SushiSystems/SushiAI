/**************************************************************************/
/* test_adapter_registry.cpp                                              */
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
 * @file test_adapter_registry.cpp
 * @brief Tests the table of adapter types.
 * @author Mustafa Garip
 */

#include <gtest/gtest.h>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/nn/adapter_registry.hpp>

using namespace SushiAI;

/** @brief Tests that "lora" builds an adapter and that an unknown type names the known ones. */
TEST(Small_AdapterRegistry, BuildsAKnownTypeAndNamesTheKnownOnes)
{
    SA_ASSERT_OK_AND_ASSIGN(const NN::AdapterEntry entry, NN::find_adapter("lora"));

    EXPECT_NE(entry.make(NN::AdapterOptions{}), nullptr);
    SA_EXPECT_FAILURE(NN::find_adapter("ia3").status(), StatusCode::InvalidDescription, "ia3",
                      "lora");
}
