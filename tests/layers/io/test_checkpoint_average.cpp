/**************************************************************************/
/* test_checkpoint_average.cpp                                            */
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
 * @file test_checkpoint_average.cpp
 * @brief Tests average_checkpoints: the mean it writes and the files it refuses.
 * @author Mustafa Garip
 * @see tests/layers/io/test_checkpoint_average.md
 */

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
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
#include <SushiAI/scratch_files/scratch_directory.hpp>
#include <SushiAI/shape/shape.hpp>

using namespace SushiAI;
using IO::AverageReport;
using IO::CheckpointReader;
using IO::CheckpointWriter;
using IO::TensorRecord;

namespace
{
    /** @brief Holds one record a test writes: its identity and its payload bytes. */
    struct WrittenRecord
    {
        TensorRecord record;              /**< @brief Holds the name, type and extents. */
        std::vector<unsigned char> bytes; /**< @brief Holds the little-endian payload. */
    };

    /** @brief Returns a record called @p name of @p dtype whose elements are @p values. */
    template<typename Element>
    WrittenRecord record_of(const std::string& name, DType dtype,
                            const std::vector<Element>& values)
    {
        WrittenRecord written;
        written.record =
            TensorRecord{name, dtype, Shape{static_cast<std::int64_t>(values.size())}};
        written.bytes.resize(values.size() * sizeof(Element));
        std::memcpy(written.bytes.data(), values.data(), written.bytes.size());
        return written;
    }

    /** @brief Returns a float32 record called @p name. */
    WrittenRecord floats(const std::string& name, const std::vector<float>& values)
    {
        return record_of<float>(name, DType::Float32, values);
    }

    /** @brief Writes @p records as the model state of a checkpoint at @p path. */
    Status write_file(const std::filesystem::path& path,
                      const std::vector<WrittenRecord>& records)
    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        SA_TRY_ASSIGN(CheckpointWriter writer,
                      CheckpointWriter::create(out,
                                               static_cast<std::uint32_t>(records.size())));
        for (const WrittenRecord& written : records)
        {
            SA_TRY(writer.write(written.record, written.bytes.data()));
        }

        writer.finish();
        return Status();
    }

    /** @brief Writes one float32 record and a run state of one count at @p path. */
    Status write_file_with_run_state(const std::filesystem::path& path,
                                     const WrittenRecord& model)
    {
        const WrittenRecord count = record_of<std::int64_t>("step_count", DType::Int64, {7});
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        SA_TRY_ASSIGN(CheckpointWriter writer, CheckpointWriter::create(out, 1, 1));
        SA_TRY(writer.write(model.record, model.bytes.data()));
        SA_TRY(writer.begin_run_state("sgd"));
        SA_TRY(writer.write(count.record, count.bytes.data()));
        writer.finish();
        return Status();
    }

    /** @brief Holds what a test reads back from a written mean. */
    struct ReadFile
    {
        std::vector<WrittenRecord> records; /**< @brief Holds the model-state records. */
        std::uint32_t run_state_count = 0;  /**< @brief Holds the declared run-state count. */
    };

    /** @brief Reads the model-state records of the checkpoint at @p path. */
    Result<ReadFile> read_file(const std::filesystem::path& path)
    {
        std::ifstream in(path, std::ios::binary);
        SA_TRY_ASSIGN(CheckpointReader reader, CheckpointReader::open(in));
        ReadFile read;
        read.run_state_count = reader.run_state_count();
        while (reader.read_count() < reader.count())
        {
            WrittenRecord held;
            SA_TRY_ASSIGN(held.record, reader.next());
            held.bytes.resize(held.record.payload_bytes());
            SA_TRY(reader.read_payload(held.record, held.bytes.data()));
            read.records.push_back(held);
        }

        return read;
    }

    /** @brief Returns the elements of @p held as @p Element. */
    template<typename Element>
    std::vector<Element> elements_of(const WrittenRecord& held)
    {
        std::vector<Element> values(held.bytes.size() / sizeof(Element));
        std::memcpy(values.data(), held.bytes.data(), held.bytes.size());
        return values;
    }

    /** @brief Provides a scratch folder, and the mean of files written into it. */
    class Medium_CheckpointAverage : public ::testing::Test
    {
        protected:
            /** @brief Creates the scratch folder, which its owner only names. */
            void SetUp() override
            {
                std::filesystem::create_directories(folder.path());
            }

            /** @brief Writes @p records as the file @p name of the folder and returns its path. */
            std::filesystem::path write(const char* name,
                                        const std::vector<WrittenRecord>& records)
            {
                const std::filesystem::path path = folder.path() / name;
                SA_EXPECT_OK(write_file(path, records));
                return path;
            }

            /** @brief Returns the mean of @p inputs, written to "mean.sushi" of the folder. */
            Result<AverageReport> average(const std::vector<std::filesystem::path>& inputs)
            {
                return IO::average_checkpoints(
                    SushiRuntime::span<const std::filesystem::path>(inputs.data(),
                                                                    inputs.size()),
                    output());
            }

            /** @brief Returns the path of the mean. */
            std::filesystem::path output() const
            {
                return folder.path() / "mean.sushi";
            }

            /** @brief Names the folder after the case, so two shards never share one. */
            const std::string folder_name =
                std::string("sushiai_checkpoint_average_") +
                ::testing::UnitTest::GetInstance()->current_test_info()->name();

            /** @brief Holds the folder every file of a case lives in. */
            SushiAI::Test::ScratchDirectory folder{folder_name.c_str()};
    };
} // namespace

/** @brief Tests that a float32 record of the mean holds the mean of each element. */
TEST_F(Medium_CheckpointAverage, AFloat32RecordHoldsTheMeanOfEachElement)
{
    const std::filesystem::path first = write("a.sushi", {floats("w", {1.0f, 2.0f, 3.0f})});
    const std::filesystem::path second = write("b.sushi", {floats("w", {3.0f, 6.0f, -3.0f})});

    SA_ASSERT_OK_AND_ASSIGN(const AverageReport report, average({first, second}));

    SA_ASSERT_OK_AND_ASSIGN(const ReadFile mean, read_file(output()));
    ASSERT_EQ(mean.records.size(), 1u);
    EXPECT_EQ(mean.records[0].record.name, "w");
    EXPECT_THAT(elements_of<float>(mean.records[0]), ::testing::ElementsAre(2.0f, 4.0f, 0.0f));
    EXPECT_EQ(report.files, 2u);
    EXPECT_EQ(report.averaged, 1u);
    EXPECT_EQ(report.copied, 0u);
}

/** @brief Tests that a float64 record is averaged in float64, past what float32 holds. */
TEST_F(Medium_CheckpointAverage, AFloat64RecordIsAveragedInFloat64)
{
    const double step = 1.0 / 1073741824.0;
    const std::filesystem::path first =
        write("a.sushi", {record_of<double>("w", DType::Float64, {1.0})});
    const std::filesystem::path second =
        write("b.sushi", {record_of<double>("w", DType::Float64, {1.0 + step})});

    SA_ASSERT_OK_AND_ASSIGN(const AverageReport report, average({first, second}));

    SA_ASSERT_OK_AND_ASSIGN(const ReadFile mean, read_file(output()));
    ASSERT_EQ(mean.records.size(), 1u);
    EXPECT_EQ(mean.records[0].record.dtype, DType::Float64);
    EXPECT_THAT(elements_of<double>(mean.records[0]), ::testing::ElementsAre(1.0 + step / 2.0));
    EXPECT_EQ(report.averaged, 1u);
}

/** @brief Tests that an integer record is taken from the first file. */
TEST_F(Medium_CheckpointAverage, AnIntegerRecordIsTakenFromTheFirstFile)
{
    const std::filesystem::path first =
        write("a.sushi", {record_of<std::int64_t>("count", DType::Int64, {7})});
    const std::filesystem::path second =
        write("b.sushi", {record_of<std::int64_t>("count", DType::Int64, {9})});

    SA_ASSERT_OK_AND_ASSIGN(const AverageReport report, average({first, second}));

    SA_ASSERT_OK_AND_ASSIGN(const ReadFile mean, read_file(output()));
    ASSERT_EQ(mean.records.size(), 1u);
    EXPECT_THAT(elements_of<std::int64_t>(mean.records[0]), ::testing::ElementsAre(7));
    EXPECT_EQ(report.averaged, 0u);
    EXPECT_EQ(report.copied, 1u);
}

/** @brief Tests that records are matched by name, whatever order a file lists them in. */
TEST_F(Medium_CheckpointAverage, RecordsAreMatchedByNameNotByPosition)
{
    const std::filesystem::path first =
        write("a.sushi", {floats("w", {1.0f}), floats("b", {10.0f})});
    const std::filesystem::path second =
        write("b.sushi", {floats("b", {30.0f}), floats("w", {5.0f})});

    SA_ASSERT_OK_AND_ASSIGN(const AverageReport report, average({first, second}));

    SA_ASSERT_OK_AND_ASSIGN(const ReadFile mean, read_file(output()));
    ASSERT_EQ(mean.records.size(), 2u);
    EXPECT_EQ(mean.records[0].record.name, "w");
    EXPECT_THAT(elements_of<float>(mean.records[0]), ::testing::ElementsAre(3.0f));
    EXPECT_EQ(mean.records[1].record.name, "b");
    EXPECT_THAT(elements_of<float>(mean.records[1]), ::testing::ElementsAre(20.0f));
    EXPECT_EQ(report.averaged, 2u);
}

/** @brief Tests that the mean of three files divides by three. */
TEST_F(Medium_CheckpointAverage, TheMeanOfThreeFilesDividesByThree)
{
    const std::filesystem::path first = write("a.sushi", {floats("w", {3.0f})});
    const std::filesystem::path second = write("b.sushi", {floats("w", {6.0f})});
    const std::filesystem::path third = write("c.sushi", {floats("w", {-3.0f})});

    SA_ASSERT_OK_AND_ASSIGN(const AverageReport report, average({first, second, third}));

    SA_ASSERT_OK_AND_ASSIGN(const ReadFile mean, read_file(output()));
    ASSERT_EQ(mean.records.size(), 1u);
    EXPECT_THAT(elements_of<float>(mean.records[0]), ::testing::ElementsAre(2.0f));
    EXPECT_EQ(report.files, 3u);
}

/** @brief Tests that the mean holds no run state, though its files do. */
TEST_F(Medium_CheckpointAverage, TheMeanHoldsNoRunState)
{
    const std::filesystem::path first = folder.path() / "a.sushi";
    const std::filesystem::path second = folder.path() / "b.sushi";
    SA_EXPECT_OK(write_file_with_run_state(first, floats("w", {1.0f})));
    SA_EXPECT_OK(write_file_with_run_state(second, floats("w", {2.0f})));

    SA_ASSERT_OK_AND_ASSIGN(const AverageReport report, average({first, second}));

    SA_ASSERT_OK_AND_ASSIGN(const ReadFile mean, read_file(output()));
    EXPECT_EQ(mean.run_state_count, 0u);
    ASSERT_EQ(mean.records.size(), 1u);
    EXPECT_THAT(elements_of<float>(mean.records[0]), ::testing::ElementsAre(1.5f));
    EXPECT_EQ(report.averaged, 1u);
}

/** @brief Tests that a mean of no file is refused. */
TEST_F(Medium_CheckpointAverage, NoFileIsRefused)
{
    SA_EXPECT_FAILURE(average({}), StatusCode::InvalidDescription, "at least one checkpoint");
}

/** @brief Tests that a file that is not there is refused by name and no mean is written. */
TEST_F(Medium_CheckpointAverage, AMissingFileIsRefusedAndNoMeanIsWritten)
{
    const std::filesystem::path first = write("a.sushi", {floats("w", {1.0f})});

    SA_EXPECT_FAILURE(average({first, folder.path() / "absent.sushi"}),
                      StatusCode::FileNotFound, "absent.sushi");
    EXPECT_FALSE(std::filesystem::exists(output()));
}

/** @brief Tests that a file with another count of records is refused, naming both files. */
TEST_F(Medium_CheckpointAverage, AnotherCountOfRecordsIsRefused)
{
    const std::filesystem::path first = write("a.sushi", {floats("w", {1.0f})});
    const std::filesystem::path second =
        write("b.sushi", {floats("w", {1.0f}), floats("b", {1.0f})});

    SA_EXPECT_FAILURE(average({first, second}), StatusCode::Incompatible, "b.sushi",
                      "holds 2 model-state records", "a.sushi");
}

/** @brief Tests that a record the first file lacks is refused by name. */
TEST_F(Medium_CheckpointAverage, ARecordTheFirstFileLacksIsRefused)
{
    const std::filesystem::path first = write("a.sushi", {floats("w", {1.0f})});
    const std::filesystem::path second = write("b.sushi", {floats("v", {1.0f})});

    SA_EXPECT_FAILURE(average({first, second}), StatusCode::Incompatible, "'v'",
                      "does not hold");
}

/** @brief Tests that a record of another element type is refused, naming both types. */
TEST_F(Medium_CheckpointAverage, ARecordOfAnotherElementTypeIsRefused)
{
    const std::filesystem::path first = write("a.sushi", {floats("w", {1.0f})});
    const std::filesystem::path second =
        write("b.sushi", {record_of<double>("w", DType::Float64, {1.0})});

    SA_EXPECT_FAILURE(average({first, second}), StatusCode::Incompatible, "'w' as float64",
                      "as float32");
}

/** @brief Tests that a record of other extents is refused, naming both shapes. */
TEST_F(Medium_CheckpointAverage, ARecordOfOtherExtentsIsRefused)
{
    const std::filesystem::path first = write("a.sushi", {floats("w", {1.0f, 2.0f})});
    const std::filesystem::path second = write("b.sushi", {floats("w", {1.0f})});

    SA_EXPECT_FAILURE(average({first, second}), StatusCode::Incompatible, "'w' with shape",
                      "a.sushi");
}

/** @brief Tests that a half record is refused as unsupported, naming it. */
TEST_F(Medium_CheckpointAverage, AHalfRecordIsRefused)
{
    const std::filesystem::path first =
        write("a.sushi", {record_of<std::uint16_t>("w", DType::Half, {0x3C00})});

    SA_EXPECT_FAILURE(average({first}), StatusCode::Unsupported, "'w' as half");
}
