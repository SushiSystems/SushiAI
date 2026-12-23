/**************************************************************************/
/* test_stage_list.cpp                                                    */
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
 * @file test_stage_list.cpp
 * @brief Tests the stage list a compose pipeline states.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <memory>
#include <gtest/gtest.h>
#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/model_text/model_text.hpp>
#include <SushiAI/vision/datasets/compose_recipe.hpp>
#include <SushiAI/vision/imaging/transform_chain.hpp>

using namespace SushiAI;
using namespace SushiAI::Vision::Datasets;
namespace Imaging = SushiAI::Vision::Imaging;
using SushiAI::Test::attributes_from;
using SushiAI::Test::require_value;

/** @brief Tests that a stage of a type no row holds is refused by name. */
TEST(Small_ComposeRecipe, AnUnknownStageTypeIsRefused)
{
    const Config::Value pipeline = attributes_from(R"({"stages": [{"type": "sepia"}]})");

    SA_EXPECT_FAILURE(ComposeRecipe::make(pipeline, "pipeline").status(),
                      StatusCode::InvalidDescription, "sepia");
}

/** @brief Tests that each listed stage becomes one stage of the chain. */
TEST(Small_ComposeRecipe, EachStageIsBuiltOnce)
{
    const Config::Value pipeline =
        attributes_from(R"({"stages": [{"type": "flip"}, {"type": "grayscale"}]})");

    auto recipe = require_value(ComposeRecipe::make(pipeline, "pipeline"));
    SA_ASSERT_OK_AND_ASSIGN(const Imaging::TransformChain chain, recipe->build({16, 16}));

    EXPECT_EQ(chain.size(), 2u);
}
