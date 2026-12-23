/**************************************************************************/
/* test_sampler_config.cpp                                                */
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
 * @file test_sampler_config.cpp
 * @brief Tests the sampler a section states.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <memory>
#include <gtest/gtest.h>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/data/sampler_config.hpp>
#include <SushiAI/config/value.hpp>
#include <SushiAI/data/index_sampler.hpp>
#include <SushiAI/model_text/model_text.hpp>

using namespace SushiAI;
using SushiAI::Test::attributes_from;

/** @brief Tests that "repeated" keeps the epoch at the sample count. */
TEST(Small_SamplerConfig, ARepeatedSamplerKeepsTheEpochLength)
{
    const Config::Value section = attributes_from(R"({"type": "repeated"})");
    Data::SampleCategories categories;
    categories.of.assign(6, {});

    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Data::IndexSampler> sampler,
                            Data::make_sampler(section, "sampler", categories, 1));

    EXPECT_EQ(sampler->size(), 6u);
}
