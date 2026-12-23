/**************************************************************************/
/* test_chain_recipe.cpp                                                  */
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
 * @file test_chain_recipe.cpp
 * @brief Tests that a recipe held by its base builds a chain.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/vision/datasets/chain_recipe.hpp>
#include <SushiAI/vision/datasets/preset_recipe.hpp>
#include <SushiAI/vision/imaging/transform_chain.hpp>

using namespace SushiAI;
using namespace SushiAI::Vision::Datasets;
namespace Imaging = SushiAI::Vision::Imaging;
using SushiAI::Test::require_value;

/** @brief Tests that the default preset, held as a recipe, builds a chain of stages. */
TEST(Small_ChainRecipe, ARecipeBuildsItsStages)
{
    const std::unique_ptr<const ChainRecipe> recipe =
        std::make_unique<PresetRecipe>(PresetSettings{});

    SA_ASSERT_OK_AND_ASSIGN(const Imaging::TransformChain chain, recipe->build({16, 16}));

    EXPECT_GT(chain.size(), 0u);
}
