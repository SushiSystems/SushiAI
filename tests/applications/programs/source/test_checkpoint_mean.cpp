/**************************************************************************/
/* test_checkpoint_mean.cpp                                               */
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
 * @file test_checkpoint_mean.cpp
 * @brief Tests the command line of `sushiai average` and the write of its mean.
 * @author Mustafa Garip
 * @see tests/applications/programs/source/test_checkpoint_mean.md
 */

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/io/checkpoint_average.hpp>
#include <SushiAI/io/checkpoint_format.hpp>
#include <SushiAI/io/imported_model_writer.hpp>
#include <SushiAI/scratch_files/scratch_directory.hpp>
#include <SushiAI/shape/shape.hpp>

#include "checkpoint_mean.hpp"

using namespace SushiAI;
using Apps::CheckpointMeanRequest;

namespace
{
    /** @brief Reads @p words as the words behind the program name. */
    Result<CheckpointMeanRequest> read(const std::vector<std::string_view>& words)
    {
        return Apps::read_checkpoint_mean_request(
            SushiRuntime::span<const std::string_view>(words.data(), words.size()));
    }

    /** @brief Writes a checkpoint of one float32 record "w" holding @p value at @p path. */
    Status write_file(const std::filesystem::path& path, float value)
    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        SA_TRY_ASSIGN(IO::CheckpointWriter writer, IO::CheckpointWriter::create(out, 1));
        SA_TRY(writer.write(IO::TensorRecord{"w", DType::Float32, Shape{1}}, &value));
        writer.finish();
        return Status();
    }

    /** @brief Returns the one float32 element of the checkpoint at @p path. */
    Result<float> read_value(const std::filesystem::path& path)
    {
        std::ifstream in(path, std::ios::binary);
        SA_TRY_ASSIGN(IO::CheckpointReader reader, IO::CheckpointReader::open(in));
        SA_TRY_ASSIGN(const IO::TensorRecord record, reader.next());
        float value = 0.0f;
        SA_TRY(reader.read_payload(record, &value));
        return value;
    }

    /** @brief Provides a scratch folder holding the checkpoints "a.sushi" and "b.sushi". */
    class Medium_CheckpointMean : public ::testing::Test
    {
        protected:
            /** @brief Creates the folder and writes a file of 1 and a file of 3. */
            void SetUp() override
            {
                std::filesystem::create_directories(folder.path());
                SA_EXPECT_OK(write_file(folder.path() / "a.sushi", 1.0f));
                SA_EXPECT_OK(write_file(folder.path() / "b.sushi", 3.0f));
            }

            /** @brief Returns a request over the two files that writes @p output. */
            CheckpointMeanRequest request_for(const std::filesystem::path& output) const
            {
                CheckpointMeanRequest request;
                request.inputs = {folder.path() / "a.sushi", folder.path() / "b.sushi"};
                request.output = output;
                return request;
            }

            /** @brief Names the folder after the case, so two shards never share one. */
            const std::string folder_name =
                std::string("sushiai_checkpoint_mean_") +
                ::testing::UnitTest::GetInstance()->current_test_info()->name();

            /** @brief Holds the folder every file of a case lives in. */
            SushiAI::Test::ScratchDirectory folder{folder_name.c_str()};
    };
} // namespace

/** @brief Tests that the words that are no flag are the checkpoints, in the order given. */
TEST(Small_CheckpointMeanRequest, TheWordsThatAreNoFlagAreTheCheckpoints)
{
    SA_ASSERT_OK_AND_ASSIGN(const CheckpointMeanRequest request,
                            read({"a.sushi", "--output", "mean.sushi", "b.sushi"}));

    EXPECT_THAT(request.inputs, ::testing::ElementsAre(std::filesystem::path("a.sushi"),
                                                       std::filesystem::path("b.sushi")));
    EXPECT_EQ(request.output, std::filesystem::path("mean.sushi"));
    EXPECT_EQ(request.existing, IO::ExistingFiles::Refuse);
}

/** @brief Tests that the short output flag and the force flag are read. */
TEST(Small_CheckpointMeanRequest, TheShortOutputFlagAndTheForceFlagAreRead)
{
    SA_ASSERT_OK_AND_ASSIGN(const CheckpointMeanRequest request,
                            read({"--force", "a.sushi", "-o", "mean.sushi"}));

    EXPECT_EQ(request.output, std::filesystem::path("mean.sushi"));
    EXPECT_EQ(request.existing, IO::ExistingFiles::Replace);
}

/** @brief Tests that a command line of no checkpoint is refused with the usage line. */
TEST(Small_CheckpointMeanRequest, NoCheckpointIsRefused)
{
    SA_EXPECT_FAILURE(read({"--output", "mean.sushi"}), StatusCode::InvalidDescription,
                      "no checkpoint was given", "usage: sushiai average");
}

/** @brief Tests that a command line of no output is refused with the usage line. */
TEST(Small_CheckpointMeanRequest, NoOutputIsRefused)
{
    SA_EXPECT_FAILURE(read({"a.sushi", "b.sushi"}), StatusCode::InvalidDescription,
                      "no output file was given", "usage: sushiai average");
}

/** @brief Tests that an output flag at the end of the line is refused. */
TEST(Small_CheckpointMeanRequest, AnOutputFlagWithoutAFileIsRefused)
{
    SA_EXPECT_FAILURE(read({"a.sushi", "--output"}), StatusCode::InvalidDescription,
                      "'--output' names no file");
}

/** @brief Tests that a second output flag is refused. */
TEST(Small_CheckpointMeanRequest, ASecondOutputFlagIsRefused)
{
    SA_EXPECT_FAILURE(read({"a.sushi", "-o", "x.sushi", "--output", "y.sushi"}),
                      StatusCode::InvalidDescription, "'--output' is given twice");
}

/** @brief Tests that the mean is written into a folder the call creates. */
TEST_F(Medium_CheckpointMean, TheMeanIsWrittenIntoAFolderItCreates)
{
    const std::filesystem::path output = folder.path() / "out" / "deep" / "mean.sushi";

    SA_ASSERT_OK_AND_ASSIGN(const IO::AverageReport report,
                            Apps::write_checkpoint_mean(request_for(output)));

    SA_ASSERT_OK_AND_ASSIGN(const float value, read_value(output));
    EXPECT_EQ(value, 2.0f);
    EXPECT_EQ(report.files, 2u);
}

/** @brief Tests that an output that exists is refused and left as it was. */
TEST_F(Medium_CheckpointMean, AnOutputThatExistsIsRefusedAndLeftAsItWas)
{
    const std::filesystem::path output = folder.path() / "mean.sushi";
    SA_EXPECT_OK(write_file(output, 9.0f));

    SA_EXPECT_FAILURE(Apps::write_checkpoint_mean(request_for(output)),
                      StatusCode::Incompatible, "mean.sushi", "exists already");
    SA_ASSERT_OK_AND_ASSIGN(const float value, read_value(output));
    EXPECT_EQ(value, 9.0f);
}

/** @brief Tests that a request told to replace writes over an output that exists. */
TEST_F(Medium_CheckpointMean, ARequestToldToReplaceWritesOverTheOutput)
{
    const std::filesystem::path output = folder.path() / "mean.sushi";
    SA_EXPECT_OK(write_file(output, 9.0f));
    CheckpointMeanRequest request = request_for(output);
    request.existing = IO::ExistingFiles::Replace;

    SA_ASSERT_OK_AND_ASSIGN(const IO::AverageReport report,
                            Apps::write_checkpoint_mean(request));

    SA_ASSERT_OK_AND_ASSIGN(const float value, read_value(output));
    EXPECT_EQ(value, 2.0f);
    EXPECT_EQ(report.averaged, 1u);
}
