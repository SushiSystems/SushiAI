/**************************************************************************/
/* test_pipeline_table.cpp                                                */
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
 * @file test_pipeline_table.cpp
 * @brief Tests the pipeline table.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>
#include <gtest/gtest.h>
#include <SushiRuntime/core/span.hpp>
#include "datasets_test_support.hpp"
#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/vision/datasets/darknet_pipeline.hpp>
#include <SushiAI/vision/datasets/augment_pipeline.hpp>
#include <SushiAI/vision/datasets/fit_mask.hpp>
#include <SushiAI/vision/datasets/fit_pipeline.hpp>
#include <SushiAI/vision/datasets/fitted_sample.hpp>
#include <SushiAI/vision/datasets/pipeline_table.hpp>
#include <SushiAI/vision/datasets/sample.hpp>
#include <SushiAI/vision/datasets/sample_pipeline.hpp>
#include <SushiAI/vision/imaging/boxes.hpp>
#include <SushiAI/vision/imaging/image.hpp>
#include <support/test_names.hpp>

using namespace SushiAI;
using namespace SushiAI::Vision::Datasets;
using Vision::Imaging::Image;
using Vision::Imaging::ImageSize;
using Vision::Imaging::NormalizedBox;

namespace
{
    /** @brief Holds the training size of the tests. */
    constexpr std::int32_t K_SIDE = 16;

    /** @brief Holds the seed of every pipeline below. */
    constexpr std::uint64_t K_SEED = 20261011;

    /** @brief Holds the name of each row of the table, one row of a test each. */
    class Small_DatasetsPipelineTableName : public ::testing::TestWithParam<std::string_view>
    {
    };

    /** @brief Names a test after the name of its row. */
    std::string table_row_name(const ::testing::TestParamInfo<std::string_view>& info)
    {
        return ::SushiAI::Test::parameter_name(info.param);
    }

    /** @brief Returns a data section whose "pipeline" is @p pipeline. */
    Config::Value section_of(Config::Value pipeline)
    {
        return Config::Value::object({"pipeline"}, {std::move(pipeline)});
    }

    /** @brief Returns a compose object of the one stage @p stage. */
    Config::Value compose_of(Config::Value stage)
    {
        return Config::Value::object(
            {"type", "stages"},
            {Config::Value::string("compose"), Config::Value::array({std::move(stage)})});
    }

    /** @brief Returns a request of the test size and three channels for @p section. */
    PipelineRequest request_of(Config::Value section)
    {
        PipelineRequest request;
        request.fit.size = ImageSize{K_SIDE, K_SIDE};
        request.channels = 3;
        request.seed = K_SEED;
        request.section = std::move(section);
        request.context = "data";
        return request;
    }
} // namespace

/** @brief Tests that the table lists none, default, darknet, then compose. */
TEST(Small_DatasetsPipelineTable, ItListsNoneDefaultDarknetThenCompose)
{
    const SushiRuntime::span<const PipelineEntry> rows = pipeline_table();

    ASSERT_EQ(rows.size(), 4u);
    EXPECT_EQ(rows[0].name, "none");
    EXPECT_EQ(rows[1].name, "default");
    EXPECT_EQ(rows[2].name, "darknet");
    EXPECT_EQ(rows[3].name, "compose");
}

/** @brief Tests that a pipeline value names its pipeline in each of its three forms. */
TEST(Small_DatasetsPipelineTable, APipelineValueNamesItsPipeline)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::string word,
                            pipeline_name_of(Config::Value::string("darknet"), "pipeline"));
    SA_ASSERT_OK_AND_ASSIGN(
        const std::string preset,
        pipeline_name_of(Config::Value::object({"preset"}, {Config::Value::string("default")}),
                         "pipeline"));
    SA_ASSERT_OK_AND_ASSIGN(
        const std::string composed,
        pipeline_name_of(Config::Value::object({"type"}, {Config::Value::string("compose")}),
                         "pipeline"));

    EXPECT_EQ(word, "darknet");
    EXPECT_EQ(preset, "default");
    EXPECT_EQ(composed, "compose");
}

/** @brief Tests that a pipeline object with neither or both of its naming keys is refused. */
TEST(Small_DatasetsPipelineTable, APipelineObjectStatesOneNamingKey)
{
    SA_EXPECT_FAILURE(pipeline_name_of(Config::Value::object({}, {}), "pipeline"),
                      StatusCode::InvalidDescription, "exactly one of");
    SA_EXPECT_FAILURE(
        pipeline_name_of(Config::Value::object({"type"}, {Config::Value::string("chain")}),
                         "pipeline"),
        StatusCode::InvalidDescription, "'compose'");
}

/** @brief Tests that a preset object refuses an override outside the preset's ranges. */
TEST(Small_DatasetsPipelineTable, APresetRefusesAnOverrideOutOfRange)
{
    const PipelineEntry* const row = find_pipeline(K_PIPELINE_DEFAULT);
    ASSERT_NE(row, nullptr);
    const Config::Value section = section_of(Config::Value::object(
        {"preset", "flipud"}, {Config::Value::string("default"), Config::Value::real(2.0)}));

    SA_EXPECT_FAILURE(row->check(section, "data"), StatusCode::InvalidDescription,
                      "vertical flip");
}

/** @brief Tests that a preset object with overrides builds the default pipeline. */
TEST(Small_DatasetsPipelineTable, APresetWithOverridesBuildsTheDefaultPipeline)
{
    const PipelineEntry* const row = find_pipeline(K_PIPELINE_DEFAULT);
    ASSERT_NE(row, nullptr);
    const PipelineRequest request = request_of(section_of(Config::Value::object(
        {"preset", "mosaic", "degrees"},
        {Config::Value::string("default"), Config::Value::real(0.0), Config::Value::real(5.0)})));

    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<const SamplePipeline> pipeline,
                            row->make(request));

    EXPECT_EQ(pipeline->name(), "default");
}

/** @brief Tests that a compose object of one stage builds the compose pipeline. */
TEST(Small_DatasetsPipelineTable, ComposeBuildsItsStages)
{
    const PipelineEntry* const row = find_pipeline("compose");
    ASSERT_NE(row, nullptr);
    const PipelineRequest request = request_of(section_of(
        compose_of(Config::Value::object({"type"}, {Config::Value::string("rot90")}))));

    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<const SamplePipeline> pipeline,
                            row->make(request));

    EXPECT_EQ(pipeline->name(), "compose");
}

/** @brief Tests that a compose stage of an unknown type is refused with the known ones. */
TEST(Small_DatasetsPipelineTable, ComposeRefusesAnUnknownStage)
{
    const PipelineEntry* const row = find_pipeline("compose");
    ASSERT_NE(row, nullptr);
    const Config::Value section = section_of(
        compose_of(Config::Value::object({"type"}, {Config::Value::string("swirl")})));

    SA_EXPECT_FAILURE(row->check(section, "data"), StatusCode::InvalidDescription, "'swirl'",
                      "'rot90'");
}

/** @brief Tests that a compose stage refuses a key its type does not read. */
TEST(Small_DatasetsPipelineTable, ComposeRefusesAKeyItsStageDoesNotRead)
{
    const PipelineEntry* const row = find_pipeline("compose");
    ASSERT_NE(row, nullptr);
    const Config::Value section = section_of(compose_of(Config::Value::object(
        {"type", "alpha"}, {Config::Value::string("rot90"), Config::Value::real(1.0)})));

    SA_EXPECT_FAILURE(row->check(section, "data"), StatusCode::InvalidDescription, "'alpha'");
}

/** @brief Tests that the darknet row lists its four keys and the other rows list none. */
TEST(Small_DatasetsPipelineTable, OnlyTheDarknetRowListsKeys)
{
    EXPECT_TRUE(find_pipeline(K_PIPELINE_NONE)->keys.empty());
    EXPECT_TRUE(find_pipeline(K_PIPELINE_DEFAULT)->keys.empty());

    const PipelineEntry* const row = find_pipeline(K_PIPELINE_DARKNET);
    ASSERT_NE(row, nullptr);
    EXPECT_EQ(std::vector<std::string_view>(row->keys.begin(), row->keys.end()),
              (std::vector<std::string_view>{"jitter", "hue", "saturation", "exposure"}));
}

/** @brief Tests that the darknet row reads a key as a float32 and refuses what it cannot read. */
TEST(Small_DatasetsPipelineTable, TheDarknetRowRefusesAKeyItCannotUse)
{
    const PipelineEntry* const row = find_pipeline(K_PIPELINE_DARKNET);
    ASSERT_NE(row, nullptr);
    PipelineRequest request;
    request.fit.size = ImageSize{K_SIDE, K_SIDE};
    request.channels = 3;
    request.context = "data";

    request.section = Config::Value::object({"jitter", "hue", "saturation", "exposure"},
                                            {Config::Value::real(0.3), Config::Value::real(0.1),
                                             Config::Value::real(1.5), Config::Value::real(1.5)});
    SA_EXPECT_OK(row->make(request));

    request.section = Config::Value::object({"jitter"}, {Config::Value::string("wide")});
    SA_EXPECT_FAILURE(row->make(request), StatusCode::InvalidDescription, "data 'jitter'");

    request.section = Config::Value::object({"jitter"}, {Config::Value::real(0.5)});
    SA_EXPECT_FAILURE(row->make(request), StatusCode::InvalidDescription, "the jitter is 0.5");

    request.section = Config::Value::object({"exposure"}, {Config::Value::real(0.9)});
    SA_EXPECT_FAILURE(row->make(request), StatusCode::InvalidDescription, "the exposure 0.9");
}

/** @brief Tests that find_pipeline finds the row of a name in the table. */
TEST_P(Small_DatasetsPipelineTableName, FindPipelineFindsEachNameInTheTable)
{
    const PipelineEntry* const found = find_pipeline(GetParam());

    ASSERT_NE(found, nullptr);
    EXPECT_EQ(found->name, GetParam());
}

/** @brief Tests that each row builds the pipeline of its name. */
TEST_P(Small_DatasetsPipelineTableName, ARowBuildsThePipelineOfItsName)
{
    const PipelineEntry* const row = find_pipeline(GetParam());
    ASSERT_NE(row, nullptr);
    PipelineRequest request;
    request.fit.size = ImageSize{K_SIDE, K_SIDE};
    request.channels = 3;
    request.seed = K_SEED;

    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<const SamplePipeline> pipeline,
                            row->make(request));

    EXPECT_EQ(pipeline->name(), row->name);
}

INSTANTIATE_TEST_SUITE_P(Rows, Small_DatasetsPipelineTableName,
                         ::testing::Values(std::string_view("none"), std::string_view("default"),
                                           std::string_view("darknet")),
                         table_row_name);

/** @brief Tests that find_pipeline gives no row for a name the table lacks. */
TEST(Small_DatasetsPipelineTable, AnUnknownNameFindsNoRow)
{
    EXPECT_EQ(find_pipeline("mixup"), nullptr);
}

/** @brief Tests that default refuses an input of another channel count than three. */
TEST(Small_DatasetsPipelineTable, DefaultRefusesAnInputOfOneChannel)
{
    const PipelineEntry* const row = find_pipeline(K_PIPELINE_DEFAULT);
    ASSERT_NE(row, nullptr);
    PipelineRequest request;
    request.fit.size = ImageSize{4, 4};
    request.channels = 1;

    SA_EXPECT_FAILURE(row->make(request), StatusCode::InvalidDescription, "'default'",
                      "3 channels", "has 1");
}

/** @brief Tests that default builds its pipeline for an input that is not square. */
TEST(Small_DatasetsPipelineTable, DefaultBuildsForANonSquareInput)
{
    const PipelineEntry* const row = find_pipeline(K_PIPELINE_DEFAULT);
    ASSERT_NE(row, nullptr);
    PipelineRequest request;
    request.fit.size = ImageSize{4, 6};
    request.channels = 3;
    request.seed = K_SEED;

    SA_EXPECT_OK(row->make(request));
}
