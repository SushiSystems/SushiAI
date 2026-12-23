/**************************************************************************/
/* test_mixture_dataset.cpp                                               */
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
 * @file test_mixture_dataset.cpp
 * @brief Tests the sample weights of a mixture's sources.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/data/mixture_dataset.hpp>
#include <SushiAI/execution/host_execution_backend.hpp>
#include "held_dataset.hpp"
#include <SushiAI/data/target.hpp>

using namespace SushiAI;
using SushiAI::Test::require_value;

/** @brief Tests that stated loss weights publish "sample_weight" with each source's scale. */
TEST(Small_MixtureDataset, ARowTakesItsSourcesSampleWeight)
{
    HostExecutionBackend backend;
    std::vector<std::unique_ptr<Data::Dataset>> sources;
    sources.push_back(DataTest::held_dataset(backend.engine(), 1, 0.0f));
    sources.push_back(DataTest::held_dataset(backend.engine(), 1, 100.0f));
    auto mixture = require_value(Data::MixtureDataset::make(
        std::move(sources), {1.0, 1.0}, {0.5, 2.0}, 2, backend.engine(), 9));

    for (std::size_t index = 0; index < mixture->batch_count(); ++index)
    {
        Data::Batch batch;
        SA_EXPECT_OK(mixture->read(index, batch));

        const Data::BatchTarget* const weights =
            Data::find_target(batch.targets, "sample_weight");
        ASSERT_NE(weights, nullptr);
        const bool is_first = batch.inputs.data_as<float>()[0] < 100.0f;
        EXPECT_FLOAT_EQ(weights->values.data_as<float>()[0], is_first ? 0.5f : 2.0f);
    }
}
