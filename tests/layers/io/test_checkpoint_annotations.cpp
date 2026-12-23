/**************************************************************************/
/* test_checkpoint_annotations.cpp                                        */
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
 * @file test_checkpoint_annotations.cpp
 * @brief Tests the reading of the annotations of a checkpoint and the writing of an annotated copy.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/io/checkpoint_annotations.hpp>
#include <SushiAI/io/checkpoint_format.hpp>
#include <SushiAI/scratch_files/scratch_directory.hpp>
#include <SushiAI/shape/shape.hpp>

using namespace SushiAI;
namespace SaTest = SushiAI::Test;
using IO::CheckpointAnnotation;
using IO::CheckpointReader;
using IO::CheckpointWriter;
using IO::TensorRecord;

namespace
{
    /** @brief Holds the payload of the one model record. */
    const std::vector<float> K_WEIGHT{1.0f, 2.0f};

    /** @brief Holds the count 7 as the eight little-endian bytes of an Int64 payload. */
    const std::string K_SEVEN_STEPS{7, 0, 0, 0, 0, 0, 0, 0};

    /** @brief Writes one model record and the run state of an "sgd" holding a step count. */
    Status write_file(const std::filesystem::path& path,
                      const std::vector<CheckpointAnnotation>& annotations)
    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        SA_TRY_ASSIGN(CheckpointWriter writer,
                      CheckpointWriter::create(
                          out, 1, 1,
                          SushiRuntime::span<const CheckpointAnnotation>(annotations.data(),
                                                                         annotations.size())));
        SA_TRY(writer.write(TensorRecord{"w", DType::Float32, Shape{2}}, K_WEIGHT.data()));
        SA_TRY(writer.begin_run_state("sgd"));
        SA_TRY(writer.write(TensorRecord{"step_count", DType::Int64, Shape{1}},
                            K_SEVEN_STEPS.data()));
        writer.finish();
        return Status();
    }

    /** @brief Returns the annotations of @p path, expecting the read to succeed. */
    std::vector<CheckpointAnnotation> annotations_of(const std::filesystem::path& path)
    {
        Result<std::vector<CheckpointAnnotation>> read = IO::read_checkpoint_annotations(path);
        EXPECT_TRUE(read.has_value()) << read.status().message();
        return read.has_value() ? read.value() : std::vector<CheckpointAnnotation>{};
    }

    /** @brief Provides a scratch folder named after the case. */
    class Medium_CheckpointAnnotations : public ::testing::Test
    {
        protected:
            /** @brief Creates the scratch folder, which its owner only names. */
            void SetUp() override
            {
                std::filesystem::create_directories(folder.path());
            }

            /** @brief Names the folder after the case, so two shards never share one. */
            const std::string folder_name =
                std::string("sushiai_checkpoint_annotations_") +
                ::testing::UnitTest::GetInstance()->current_test_info()->name();

            /** @brief Holds the folder every file of a case lives in. */
            SushiAI::Test::ScratchDirectory folder{folder_name.c_str()};
    };
} // namespace

/** @brief Tests that a file written with annotations states them back. */
TEST_F(Medium_CheckpointAnnotations, AnnotationsReadBackFromAFile)
{
    const std::filesystem::path file = folder.path() / "a.sushi";
    ASSERT_TRUE(SaTest::status_is_ok(write_file(file, {{"calibration.temperature", 1.5}})));

    const std::vector<CheckpointAnnotation> read = annotations_of(file);

    ASSERT_EQ(read.size(), 1u);
    EXPECT_EQ(read[0].name, "calibration.temperature");
    EXPECT_EQ(read[0].value, 1.5);
}

/** @brief Tests that the copy keeps records, run state and other annotations, and replaces. */
TEST_F(Medium_CheckpointAnnotations, AnAnnotatedCopyReplacesTheSameNameAndKeepsTheRest)
{
    const std::filesystem::path input = folder.path() / "in.sushi";
    const std::filesystem::path output = folder.path() / "out.sushi";
    ASSERT_TRUE(SaTest::status_is_ok(
        write_file(input, {{"calibration.temperature", 1.5}, {"other", 3.0}})));

    const std::vector<CheckpointAnnotation> given{{"calibration.temperature", 2.5},
                                                  {"added", 4.0}};
    ASSERT_TRUE(SaTest::status_is_ok(IO::annotate_checkpoint(
        input, output,
        SushiRuntime::span<const CheckpointAnnotation>(given.data(), given.size()))));

    const std::vector<CheckpointAnnotation> read = annotations_of(output);
    ASSERT_EQ(read.size(), 3u);
    EXPECT_EQ(read[0].value, 2.5);
    EXPECT_EQ(read[1].name, "other");
    EXPECT_EQ(read[2].name, "added");

    std::ifstream in(output, std::ios::binary);
    SA_ASSERT_OK_AND_ASSIGN(CheckpointReader reader, CheckpointReader::open(in));
    SA_ASSERT_OK_AND_ASSIGN(const TensorRecord weight, reader.next());
    std::vector<float> payload(2, 0.0f);
    SA_EXPECT_OK(reader.read_payload(weight, payload.data()));
    EXPECT_EQ(payload, K_WEIGHT);

    SA_ASSERT_OK_AND_ASSIGN(const std::string owner, reader.begin_run_state());
    EXPECT_EQ(owner, "sgd");
    SA_ASSERT_OK_AND_ASSIGN(const TensorRecord steps, reader.next());
    std::string count(8, '\0');
    SA_EXPECT_OK(reader.read_payload(steps, count.data()));
    EXPECT_EQ(count, K_SEVEN_STEPS);
}

/** @brief Tests that a file may be annotated in place. */
TEST_F(Medium_CheckpointAnnotations, AFileMayBeAnnotatedOverItself)
{
    const std::filesystem::path file = folder.path() / "same.sushi";
    ASSERT_TRUE(SaTest::status_is_ok(write_file(file, {})));
    const CheckpointAnnotation temperature{"calibration.temperature", 1.25};

    ASSERT_TRUE(SaTest::status_is_ok(IO::annotate_checkpoint(
        file, file, SushiRuntime::span<const CheckpointAnnotation>(&temperature, 1))));

    const std::vector<CheckpointAnnotation> read = annotations_of(file);
    ASSERT_EQ(read.size(), 1u);
    EXPECT_EQ(read[0].value, 1.25);
}

/** @brief Tests that an input that is no checkpoint leaves no output. */
TEST_F(Medium_CheckpointAnnotations, AFileThatIsNoCheckpointIsRefusedAndWritesNothing)
{
    const std::filesystem::path input = folder.path() / "text.sushi";
    const std::filesystem::path output = folder.path() / "out.sushi";
    std::ofstream(input) << "not a checkpoint";

    SA_EXPECT_FAILURE(
        IO::annotate_checkpoint(input, output, SushiRuntime::span<const CheckpointAnnotation>()),
        StatusCode::InvalidFile, "not a SushiAI checkpoint");
    EXPECT_FALSE(std::filesystem::exists(output));
}
