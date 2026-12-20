/**************************************************************************/
/* test_model_inspection.cpp                                              */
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
 * @file test_model_inspection.cpp
 * @brief Tests the listing and the totals of a model's parameters and buffers.
 * @author Mustafa Garip
 * @see tests/applications/programs/source/test_model_inspection.md
 */

#include "model_inspection.hpp"

#include <filesystem>
#include <sstream>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/config/model_config.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/nn/model_state.hpp>
#include <SushiAI/nn/node_registry.hpp>
#include <SushiAI/shape/shape.hpp>

#include "registries.hpp"

using namespace SushiAI;

namespace
{
    /** @brief Returns the model file of the tiny run: linear 6 to 8, gelu, linear 8 to 4. */
    std::filesystem::path tiny_model_file()
    {
        return std::filesystem::path(SA_REPOSITORY_ROOT) / "tests" / "applications" / "programs"
               / "fixtures" / "tiny_run" / "tiny_model.json";
    }

    /** @brief Returns a record of @p kind named @p name with @p shape and @p dtype. */
    NN::StateEntry make_entry(const char* name, NN::StateKind kind, const Shape& shape,
                              DType dtype)
    {
        NN::StateEntry entry;
        entry.name = name;
        entry.kind = kind;
        entry.shape = shape;
        entry.dtype = dtype;
        return entry;
    }

    /** @brief Returns a float32 [2, 3] and a float64 [4] parameter and an int64 [5] buffer. */
    Apps::ModelInspection mixed_inspection()
    {
        const std::vector<NN::StateEntry> entries = {
            make_entry("weight", NN::StateKind::Parameter, Shape{2, 3}, DType::Float32),
            make_entry("scale", NN::StateKind::Parameter, Shape{4}, DType::Float64),
            make_entry("running", NN::StateKind::Buffer, Shape{5}, DType::Int64)};
        return Apps::total_state(
            SushiRuntime::span<const NN::StateEntry>(entries.data(), entries.size()));
    }

    /** @brief Returns what print_model_inspection writes for @p inspection. */
    std::string printed(const Apps::ModelInspection& inspection)
    {
        std::ostringstream out;
        Apps::print_model_inspection(out, inspection);
        return out.str();
    }
} // namespace

/** @brief Tests that a record takes its elements times the size of its element type. */
TEST(Small_ModelInspection, ARecordTakesItsElementsTimesTheSizeOfItsType)
{
    EXPECT_EQ(Apps::entry_bytes(make_entry("weight", NN::StateKind::Parameter, Shape{2, 3},
                                           DType::Float32)),
              24u);
    EXPECT_EQ(Apps::entry_bytes(make_entry("scale", NN::StateKind::Parameter, Shape{4},
                                           DType::Float64)),
              32u);
}

/** @brief Tests that the totals count each kind on its own. */
TEST(Small_ModelInspection, TheTotalsCountEachKindOnItsOwn)
{
    const Apps::ModelInspection inspection = mixed_inspection();

    ASSERT_EQ(inspection.entries.size(), 3u);
    EXPECT_EQ(inspection.parameters.tensors, 2u);
    EXPECT_EQ(inspection.parameters.scalars, 10);
    EXPECT_EQ(inspection.parameters.bytes, 56u);
    EXPECT_EQ(inspection.buffers.tensors, 1u);
    EXPECT_EQ(inspection.buffers.scalars, 5);
    EXPECT_EQ(inspection.buffers.bytes, 40u);
}

/** @brief Tests that no record gives totals of zero. */
TEST(Small_ModelInspection, NoRecordGivesTotalsOfZero)
{
    const Apps::ModelInspection inspection =
        Apps::total_state(SushiRuntime::span<const NN::StateEntry>());

    EXPECT_TRUE(inspection.entries.empty());
    EXPECT_EQ(inspection.parameters.tensors, 0u);
    EXPECT_EQ(inspection.buffers.bytes, 0u);
}

/** @brief Tests that the tiny model lists four parameters of 92 scalars and no buffer. */
TEST(Small_ModelInspection, TheTinyModelListsFourParametersAndNoBuffer)
{
    SA_ASSERT_OK_AND_ASSIGN(const Apps::Registries registries, Apps::compose_registries());
    SA_ASSERT_OK_AND_ASSIGN(const Config::ModelSpec spec, Config::load_model(tiny_model_file()));

    SA_ASSERT_OK_AND_ASSIGN(const Apps::ModelInspection inspection,
                            Apps::inspect_model(registries.nodes, spec));

    EXPECT_EQ(inspection.parameters.tensors, 4u);
    EXPECT_EQ(inspection.parameters.scalars, 92);
    EXPECT_EQ(inspection.parameters.bytes, 368u);
    EXPECT_EQ(inspection.buffers.tensors, 0u);
}

/** @brief Tests that a registry without the rows of the file refuses the inspection. */
TEST(Small_ModelInspection, ARegistryWithoutTheRowsOfTheFileRefusesTheInspection)
{
    SA_ASSERT_OK_AND_ASSIGN(const Config::ModelSpec spec, Config::load_model(tiny_model_file()));
    const NN::NodeRegistry empty;

    EXPECT_FALSE(Apps::inspect_model(empty, spec).has_value());
}

/** @brief Tests that the table holds one row a record and the totals of each kind. */
TEST(Small_ModelInspection, TheTableHoldsARowARecordAndTheTotals)
{
    const std::string text = printed(mixed_inspection());

    EXPECT_NE(text.find("  name     kind       shape                 type           scalars\n"),
              std::string::npos)
        << text;
    EXPECT_NE(text.find("  weight   parameter  [2, 3]                float32              6\n"),
              std::string::npos)
        << text;
    EXPECT_NE(text.find("  running  buffer     [5]                   int64                5\n"),
              std::string::npos)
        << text;
    EXPECT_NE(text.find("parameters : 2 tensors, 10 scalars, 56 bytes\n"), std::string::npos)
        << text;
    EXPECT_NE(text.find("buffers    : 1 tensors, 5 scalars, 40 bytes\n"), std::string::npos)
        << text;
}
