/**************************************************************************/
/* test_checkpoint_format.cpp                                             */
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
 * @file test_checkpoint_format.cpp
 * @brief Tests the checkpoint format's round trip and its refusal of each malformed byte pattern.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <sstream>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/io/checkpoint_format.hpp>

namespace
{
    using SushiAI::Status;
    using SushiAI::StatusCode;
    using SushiAI::IO::CheckpointAnnotation;
    using SushiAI::IO::CheckpointReader;
    using SushiAI::IO::CheckpointWriter;
    using SushiAI::IO::TensorRecord;

    // Offsets index the first record of sample_stream(); see tests/layers/io/README.md.
    constexpr std::size_t K_OFFSET_MAGIC        = 0;
    constexpr std::size_t K_OFFSET_VERSION      = 4;
    constexpr std::size_t K_OFFSET_COUNT        = 8;
    constexpr std::size_t K_OFFSET_RUN_STATE_COUNT = 12;
    constexpr std::size_t K_OFFSET_ANNOTATION_COUNT = 16;
    constexpr std::size_t K_OFFSET_NAME_LENGTH  = 20;
    constexpr std::size_t K_OFFSET_DTYPE        = 32;   // after the 8-byte name
    constexpr std::size_t K_OFFSET_RANK         = 36;
    constexpr std::size_t K_OFFSET_FIRST_DIM    = 40;

    // The owner length of the run state of run_state_stream(), after its one model record.
    constexpr std::size_t K_OFFSET_RUN_STATE_OWNER_LENGTH = 54;

    const std::vector<float> K_WEIGHT{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    const std::vector<float> K_BIAS{7.0f, 8.0f};

    /** @brief Holds the count 7 as the eight little-endian bytes of an Int64 payload. */
    const std::string K_SEVEN_STEPS{7, 0, 0, 0, 0, 0, 0, 0};

    /** @brief Writes a well-formed two-tensor checkpoint to @p out. */
    Status write_sample_stream(std::ostream& out)
    {
        SA_TRY_ASSIGN(CheckpointWriter writer, CheckpointWriter::create(out, 2));
        SA_TRY(writer.write(TensorRecord{"0.weight", SushiAI::DType::Float32, SushiAI::Shape{2, 3}},
                            K_WEIGHT.data()));
        SA_TRY(writer.write(TensorRecord{"0.bias", SushiAI::DType::Float32, SushiAI::Shape{2}},
                            K_BIAS.data()));
        writer.finish();
        return Status();
    }

    /** @brief A well-formed two-tensor checkpoint, as bytes. */
    std::string sample_stream()
    {
        std::ostringstream out;
        SA_EXPECT_OK(write_sample_stream(out));
        return out.str();
    }

    /** @brief Writes one model record and the run state of an "sgd": a count and a tensor. */
    Status write_run_state_stream(std::ostream& out)
    {
        SA_TRY_ASSIGN(CheckpointWriter writer, CheckpointWriter::create(out, 1, 2));
        SA_TRY(writer.write(TensorRecord{"0.bias", SushiAI::DType::Float32, SushiAI::Shape{2}},
                            K_BIAS.data()));
        SA_TRY(writer.begin_run_state("sgd"));
        SA_TRY(writer.write(TensorRecord{"step_count", SushiAI::DType::Int64, SushiAI::Shape{1}},
                            K_SEVEN_STEPS.data()));
        SA_TRY(writer.write(
            TensorRecord{"0.bias.momentum", SushiAI::DType::Float32, SushiAI::Shape{2}},
            K_BIAS.data()));
        writer.finish();
        return Status();
    }

    /** @brief A checkpoint of one model record and two run-state records, as bytes. */
    std::string run_state_stream()
    {
        std::ostringstream out;
        SA_EXPECT_OK(write_run_state_stream(out));
        return out.str();
    }

    /** @brief The sample checkpoint as version 1 wrote it: a header of magic, version and M. */
    std::string version_one_stream()
    {
        std::string bytes = sample_stream();
        bytes.erase(K_OFFSET_RUN_STATE_COUNT, 8);
        bytes[K_OFFSET_VERSION] = 1;
        return bytes;
    }

    /** @brief The sample checkpoint as version 2 wrote it: no annotation count. */
    std::string version_two_stream()
    {
        std::string bytes = sample_stream();
        bytes.erase(K_OFFSET_ANNOTATION_COUNT, 4);
        bytes[K_OFFSET_VERSION] = 2;
        return bytes;
    }

    /** @brief Writes one bias record beside the annotations @p annotations. */
    Status write_annotated_stream(std::ostream& out,
                                  const std::vector<CheckpointAnnotation>& annotations)
    {
        SA_TRY_ASSIGN(CheckpointWriter writer,
                      CheckpointWriter::create(
                          out, 1, 0,
                          SushiRuntime::span<const CheckpointAnnotation>(annotations.data(),
                                                                         annotations.size())));
        SA_TRY(writer.write(TensorRecord{"0.bias", SushiAI::DType::Float32, SushiAI::Shape{2}},
                            K_BIAS.data()));
        writer.finish();
        return Status();
    }

    /** @brief Overwrites the four little-endian bytes at @p offset. */
    void patch_u32(std::string& bytes, std::size_t offset, std::uint32_t value)
    {
        for (int i = 0; i < 4; ++i)
            bytes[offset + static_cast<std::size_t>(i)] =
                static_cast<char>((value >> (8 * i)) & 0xFFu);
    }

    /** @brief Overwrites the eight little-endian bytes at @p offset. */
    void patch_i64(std::string& bytes, std::size_t offset, std::int64_t value)
    {
        const std::uint64_t bits = static_cast<std::uint64_t>(value);
        for (int i = 0; i < 8; ++i)
            bytes[offset + static_cast<std::size_t>(i)] =
                static_cast<char>((bits >> (8 * i)) & 0xFFu);
    }

    /** @brief Reads every record of @p bytes, discarding payloads; returns the first failure. */
    Status read_everything(const std::string& bytes)
    {
        std::istringstream in(bytes);
        SA_TRY_ASSIGN(CheckpointReader reader, CheckpointReader::open(in));
        std::vector<char> sink;
        while (reader.read_count() < reader.count())
        {
            SA_TRY_ASSIGN(const TensorRecord record, reader.next());
            sink.assign(record.payload_bytes(), '\0');
            SA_TRY(reader.read_payload(record, sink.data()));
        }
        return Status();
    }

    /** @brief Reads both sections of @p bytes, discarding payloads; returns the first failure. */
    Status read_run_state(const std::string& bytes)
    {
        std::istringstream in(bytes);
        SA_TRY_ASSIGN(CheckpointReader reader, CheckpointReader::open(in));
        std::vector<char> sink;
        while (reader.read_count() < reader.count())
        {
            SA_TRY_ASSIGN(const TensorRecord record, reader.next());
            sink.assign(record.payload_bytes(), '\0');
            SA_TRY(reader.read_payload(record, sink.data()));
        }

        SA_TRY_ASSIGN(const std::string owner, reader.begin_run_state());
        while (reader.run_state_read_count() < reader.run_state_count())
        {
            SA_TRY_ASSIGN(const TensorRecord record, reader.next());
            sink.assign(record.payload_bytes(), '\0');
            SA_TRY(reader.read_payload(record, sink.data()));
        }
        return Status();
    }
}

TEST(Small_CheckpointFormat, RoundTripsNamesShapesAndPayloads)
{
    std::istringstream in(sample_stream());
    SA_ASSERT_OK_AND_ASSIGN(CheckpointReader reader, CheckpointReader::open(in));

    ASSERT_EQ(reader.count(), 2u);

    SA_ASSERT_OK_AND_ASSIGN(const TensorRecord weight, reader.next());
    EXPECT_EQ(weight.name, "0.weight");
    EXPECT_EQ(weight.dtype, SushiAI::DType::Float32);
    EXPECT_EQ(weight.shape, (SushiAI::Shape{2, 3}));
    EXPECT_EQ(weight.payload_bytes(), 24u);

    std::vector<float> weight_payload(6, 0.0f);
    SA_EXPECT_OK(reader.read_payload(weight, weight_payload.data()));
    EXPECT_EQ(weight_payload, K_WEIGHT);

    SA_ASSERT_OK_AND_ASSIGN(const TensorRecord bias, reader.next());
    EXPECT_EQ(bias.name, "0.bias");
    EXPECT_EQ(bias.shape, (SushiAI::Shape{2}));

    std::vector<float> bias_payload(2, 0.0f);
    SA_EXPECT_OK(reader.read_payload(bias, bias_payload.data()));
    EXPECT_EQ(bias_payload, K_BIAS);

    EXPECT_EQ(reader.read_count(), 2u);
}

TEST(Small_CheckpointFormat, RejectsAForeignMagic)
{
    std::string bytes = sample_stream();
    std::memcpy(&bytes[K_OFFSET_MAGIC], "JUNK", 4);
    SA_EXPECT_FAILURE(read_everything(bytes), StatusCode::InvalidFile, "SACP",
                      "not a SushiAI checkpoint");
}

namespace
{
namespace
{
/** @brief Holds a version number the format cannot read and the words of its refusal. */
struct VersionRow
{
    std::string name;        /**< The row's name. */
    std::uint32_t version;   /**< The version patched into the header. */
    std::string message;     /**< The version the refusal names. */
};
} // namespace

namespace
{
/** @brief Runs the version refusal over each version outside the readable ones. */
class Small_CheckpointFormatVersion : public ::testing::TestWithParam<VersionRow>
{
};
} // namespace
} // namespace

/** @brief Tests that a version outside 1 to 3 is refused with the versions read. */
TEST_P(Small_CheckpointFormatVersion, ARejectedVersionNamesTheVersionsRead)
{
    const VersionRow& row = GetParam();
    std::string bytes = sample_stream();
    patch_u32(bytes, K_OFFSET_VERSION, row.version);
    SA_EXPECT_FAILURE(read_everything(bytes), StatusCode::InvalidFile, row.message,
                      "versions 1 to 3");
}

INSTANTIATE_TEST_SUITE_P(
    Rows, Small_CheckpointFormatVersion,
    ::testing::Values(VersionRow{"Future", 4u, "version 4"},
                      VersionRow{"BelowTheFirst", 0u, "version 0"}),
    [](const ::testing::TestParamInfo<VersionRow>& info) { return info.param.name; });

TEST(Small_CheckpointFormat, RejectsACountOverTheBound)
{
    std::string bytes = sample_stream();
    patch_u32(bytes, K_OFFSET_COUNT, 4097u);
    SA_EXPECT_FAILURE(read_everything(bytes), StatusCode::InvalidFile, "4097", "4096");
}

TEST(Small_CheckpointFormat, RejectsATruncatedHeader)
{
    const std::string bytes = sample_stream().substr(0, 6);
    SA_EXPECT_FAILURE(read_everything(bytes), StatusCode::InvalidFile, "ended while reading",
                      "version");
}

TEST(Small_CheckpointFormat, RejectsATruncatedPayload)
{
    const std::string whole = sample_stream();
    const std::string bytes = whole.substr(0, whole.size() - 4);
    SA_EXPECT_FAILURE(read_everything(bytes), StatusCode::InvalidFile, "ended while reading",
                      "0.bias");
}

TEST(Small_CheckpointFormat, RejectsANameLengthOverTheBound)
{
    std::string bytes = sample_stream();
    patch_u32(bytes, K_OFFSET_NAME_LENGTH, 257u);
    SA_EXPECT_FAILURE(read_everything(bytes), StatusCode::InvalidFile, "257", "256");
}

TEST(Small_CheckpointFormat, RejectsARankOverTheBound)
{
    std::string bytes = sample_stream();
    patch_u32(bytes, K_OFFSET_RANK, 7u);
    SA_EXPECT_FAILURE(read_everything(bytes), StatusCode::InvalidFile, "0.weight", "rank 7", "6");
}

TEST(Small_CheckpointFormat, RejectsANonPositiveDim)
{
    std::string bytes = sample_stream();
    patch_i64(bytes, K_OFFSET_FIRST_DIM, 0);
    SA_EXPECT_FAILURE(read_everything(bytes), StatusCode::InvalidFile, "0.weight",
                      "must be positive");
}

TEST(Small_CheckpointFormat, RejectsAnUnknownDType)
{
    std::string bytes = sample_stream();
    patch_u32(bytes, K_OFFSET_DTYPE, 99u);
    SA_EXPECT_FAILURE(read_everything(bytes), StatusCode::InvalidFile, "0.weight", "99",
                      "does not know");
}

TEST(Small_CheckpointFormat, RejectsACountTypeTheFormatDoesNotCarry)
{
    std::string bytes = sample_stream();
    patch_u32(bytes, K_OFFSET_DTYPE, static_cast<std::uint32_t>(SushiAI::DType::UInt32));
    SA_EXPECT_FAILURE(read_everything(bytes), StatusCode::InvalidFile, "0.weight", "uint32",
                      "does not carry");
}

TEST(Small_CheckpointFormat, RefusesToWriteACountTypeTheFormatDoesNotCarry)
{
    std::ostringstream out;
    SA_ASSERT_OK_AND_ASSIGN(CheckpointWriter writer, CheckpointWriter::create(out, 1));
    SA_EXPECT_FAILURE(
        writer.write(TensorRecord{"counts", SushiAI::DType::UInt32, SushiAI::Shape{2}},
                     K_BIAS.data()),
        StatusCode::InvalidDescription, "counts", "uint32", "does not carry");
}

TEST(Medium_CheckpointFormatDeathTest, RejectsMoreRecordsThanDeclared)
{
    std::ostringstream out;
    SA_ASSERT_OK_AND_ASSIGN(CheckpointWriter writer, CheckpointWriter::create(out, 2));
    SA_EXPECT_OK(writer.write(TensorRecord{"a", SushiAI::DType::Float32, SushiAI::Shape{2}},
                              K_BIAS.data()));
    SA_EXPECT_OK(writer.write(TensorRecord{"b", SushiAI::DType::Float32, SushiAI::Shape{2}},
                              K_BIAS.data()));

    SA_EXPECT_FATAL(
        (void)writer.write(TensorRecord{"c", SushiAI::DType::Float32, SushiAI::Shape{2}},
                           K_BIAS.data()),
        "declared 2", "'c'");
}

TEST(Medium_CheckpointFormatDeathTest, RejectsFewerRecordsThanDeclared)
{
    std::ostringstream out;
    SA_ASSERT_OK_AND_ASSIGN(CheckpointWriter writer, CheckpointWriter::create(out, 2));
    SA_EXPECT_OK(writer.write(TensorRecord{"a", SushiAI::DType::Float32, SushiAI::Shape{2}},
                              K_BIAS.data()));

    SA_EXPECT_FATAL(writer.finish(), "declared 2", "1 were written");
}

TEST(Small_CheckpointFormat, RejectsATensorCountOverTheBoundAtConstruction)
{
    std::ostringstream out;
    SA_EXPECT_FAILURE(CheckpointWriter::create(out, 4097u), StatusCode::InvalidDescription,
                      "4097", "4096");
}

TEST(Medium_CheckpointFormatDeathTest, ReadingPastTheDeclaredCountIsAnError)
{
    std::istringstream in(sample_stream());
    SA_ASSERT_OK_AND_ASSIGN(CheckpointReader reader, CheckpointReader::open(in));

    std::vector<char> sink;
    for (int i = 0; i < 2; ++i)
    {
        SA_ASSERT_OK_AND_ASSIGN(const TensorRecord record, reader.next());
        sink.assign(record.payload_bytes(), '\0');
        SA_EXPECT_OK(reader.read_payload(record, sink.data()));
    }

    SA_EXPECT_FATAL((void)reader.next(), "declared 2");
}

/** @brief Tests the twenty bytes of a version 3 header and the size of the file. */
TEST(Small_CheckpointFormat, WritesTheVersionThreeHeaderByteByByte)
{
    const std::string bytes = sample_stream();

    const std::string expected_header{'S', 'A', 'C', 'P', 3, 0, 0, 0, 2, 0, 0, 0,
                                      0,   0,   0,   0,   0, 0, 0, 0};
    EXPECT_EQ(bytes.substr(0, K_OFFSET_NAME_LENGTH), expected_header);

    // A record is its name length, name, dtype, rank, extents and payload.
    const std::size_t weight_bytes = 4 + 8 + 4 + 4 + 2 * 8 + 6 * 4;
    const std::size_t bias_bytes = 4 + 6 + 4 + 4 + 1 * 8 + 2 * 4;
    EXPECT_EQ(bytes.size(), K_OFFSET_NAME_LENGTH + weight_bytes + bias_bytes);
}

/** @brief Tests that a version 1 file reads as model state with no run state. */
TEST(Small_CheckpointFormat, AVersionOneFileReadsAsModelStateAlone)
{
    std::istringstream in(version_one_stream());
    SA_ASSERT_OK_AND_ASSIGN(CheckpointReader reader, CheckpointReader::open(in));

    EXPECT_EQ(reader.version(), 1u);
    ASSERT_EQ(reader.count(), 2u);
    EXPECT_EQ(reader.run_state_count(), 0u);

    SA_ASSERT_OK_AND_ASSIGN(const TensorRecord weight, reader.next());
    std::vector<float> weight_payload(6, 0.0f);
    SA_EXPECT_OK(reader.read_payload(weight, weight_payload.data()));
    EXPECT_EQ(weight.name, "0.weight");
    EXPECT_EQ(weight_payload, K_WEIGHT);

    SA_ASSERT_OK_AND_ASSIGN(const TensorRecord bias, reader.next());
    std::vector<float> bias_payload(2, 0.0f);
    SA_EXPECT_OK(reader.read_payload(bias, bias_payload.data()));
    EXPECT_EQ(bias_payload, K_BIAS);
}

/** @brief Tests that a version 2 file reads with no annotation. */
TEST(Small_CheckpointFormat, AVersionTwoFileReadsWithNoAnnotation)
{
    std::istringstream in(version_two_stream());
    SA_ASSERT_OK_AND_ASSIGN(CheckpointReader reader, CheckpointReader::open(in));

    EXPECT_EQ(reader.version(), 2u);
    EXPECT_EQ(reader.count(), 2u);
    EXPECT_TRUE(reader.annotations().empty());
    SA_EXPECT_OK(read_everything(version_two_stream()));
}

/** @brief Tests that annotations read back and leave the model records as they were. */
TEST(Small_CheckpointFormat, RoundTripsAnnotationsBesideTheRecords)
{
    std::ostringstream out;
    SA_EXPECT_OK(write_annotated_stream(out, {{"calibration.temperature", 1.5}, {"b", -2.0}}));

    std::istringstream in(out.str());
    SA_ASSERT_OK_AND_ASSIGN(CheckpointReader reader, CheckpointReader::open(in));
    ASSERT_EQ(reader.annotations().size(), 2u);
    EXPECT_EQ(reader.annotations()[0].name, "calibration.temperature");
    EXPECT_EQ(reader.annotations()[0].value, 1.5);
    EXPECT_EQ(reader.annotations()[1].name, "b");
    EXPECT_EQ(reader.annotations()[1].value, -2.0);

    SA_ASSERT_OK_AND_ASSIGN(const TensorRecord bias, reader.next());
    EXPECT_EQ(bias.name, "0.bias");
}

namespace
{
/** @brief Holds annotations the writer refuses and the words of the refusal. */
struct AnnotationRow
{
    std::string name;                               /**< The row's name. */
    std::vector<CheckpointAnnotation> annotations;  /**< The annotations. */
    std::string message;                            /**< What the refusal names. */
};

/** @brief Runs the annotation refusal over each set that does not fit. */
class Small_CheckpointFormatAnnotation : public ::testing::TestWithParam<AnnotationRow>
{
};
} // namespace

/** @brief Tests that annotations without one finite value per name are refused. */
TEST_P(Small_CheckpointFormatAnnotation, AnnotationsThatDoNotFitAreRefused)
{
    std::ostringstream out;
    SA_EXPECT_FAILURE(write_annotated_stream(out, GetParam().annotations),
                      StatusCode::InvalidDescription, GetParam().message);
}

INSTANTIATE_TEST_SUITE_P(
    Rows, Small_CheckpointFormatAnnotation,
    ::testing::Values(
        AnnotationRow{"Twice", {{"a", 1.0}, {"a", 2.0}}, "given twice"},
        AnnotationRow{"Unnamed", {{"", 1.0}}, "has no name"},
        AnnotationRow{"NotFinite",
                      {{"a", std::numeric_limits<double>::infinity()}},
                      "not finite"}),
    [](const ::testing::TestParamInfo<AnnotationRow>& info) { return info.param.name; });

/** @brief Tests that an annotation count above the bound is refused on reading. */
TEST(Small_CheckpointFormat, RejectsAnAnnotationCountOverTheBound)
{
    std::string bytes = sample_stream();
    patch_u32(bytes, K_OFFSET_ANNOTATION_COUNT, 65u);
    SA_EXPECT_FAILURE(read_everything(bytes), StatusCode::InvalidFile, "65", "64");
}

/** @brief Tests the bytes of the run-state section and its round trip. */
TEST(Small_CheckpointFormat, RoundTripsARunStateSection)
{
    const std::string bytes = run_state_stream();

    // The section opens where the one model record ends: 20 + (4 + 6 + 4 + 4 + 8 + 8).
    const std::size_t section = 54;
    const std::string expected_owner{3, 0, 0, 0, 's', 'g', 'd'};
    EXPECT_EQ(bytes.substr(section, expected_owner.size()), expected_owner);
    const std::string expected_count{2, 0, 0, 0};
    EXPECT_EQ(bytes.substr(K_OFFSET_RUN_STATE_COUNT, 4), expected_count);

    std::istringstream in(bytes);
    SA_ASSERT_OK_AND_ASSIGN(CheckpointReader reader, CheckpointReader::open(in));
    EXPECT_EQ(reader.version(), 3u);
    ASSERT_EQ(reader.count(), 1u);
    ASSERT_EQ(reader.run_state_count(), 2u);

    SA_ASSERT_OK_AND_ASSIGN(const TensorRecord bias, reader.next());
    std::vector<float> bias_payload(2, 0.0f);
    SA_EXPECT_OK(reader.read_payload(bias, bias_payload.data()));

    SA_ASSERT_OK_AND_ASSIGN(const std::string owner, reader.begin_run_state());
    EXPECT_EQ(owner, "sgd");

    SA_ASSERT_OK_AND_ASSIGN(const TensorRecord steps, reader.next());
    EXPECT_EQ(steps.name, "step_count");
    EXPECT_EQ(steps.dtype, SushiAI::DType::Int64);
    EXPECT_EQ(steps.shape, (SushiAI::Shape{1}));
    std::string steps_payload(8, '\0');
    SA_EXPECT_OK(reader.read_payload(steps, steps_payload.data()));
    EXPECT_EQ(steps_payload, K_SEVEN_STEPS);

    SA_ASSERT_OK_AND_ASSIGN(const TensorRecord momentum, reader.next());
    EXPECT_EQ(momentum.name, "0.bias.momentum");
    std::vector<float> momentum_payload(2, 0.0f);
    SA_EXPECT_OK(reader.read_payload(momentum, momentum_payload.data()));
    EXPECT_EQ(momentum_payload, K_BIAS);

    EXPECT_EQ(reader.read_count(), 1u);
    EXPECT_EQ(reader.run_state_read_count(), 2u);
}

/** @brief Tests that a reader of the model records alone leaves the run state unread. */
TEST(Small_CheckpointFormat, AReaderOfModelStateLeavesTheRunStateUnread)
{
    // A section whose owner names nothing is malformed, and only a reader of it finds out.
    std::string bytes = run_state_stream();
    patch_u32(bytes, K_OFFSET_RUN_STATE_OWNER_LENGTH, 0u);

    SA_EXPECT_OK(read_everything(bytes));
    SA_EXPECT_FAILURE(read_run_state(bytes), StatusCode::InvalidFile, "names no owner");
}

/** @brief Tests that a run-state count above the bound is refused by reader and writer. */
TEST(Small_CheckpointFormat, RejectsARunStateCountOverTheBound)
{
    std::string bytes = run_state_stream();
    patch_u32(bytes, K_OFFSET_RUN_STATE_COUNT, 16385u);
    SA_EXPECT_FAILURE(read_everything(bytes), StatusCode::InvalidFile, "16385", "16384",
                      "run-state");

    std::ostringstream out;
    SA_EXPECT_FAILURE(CheckpointWriter::create(out, 0u, 16385u),
                      StatusCode::InvalidDescription, "16385", "16384", "run-state");
}

namespace
{
namespace
{
/** @brief Holds one malformed owner, the call that meets it and the words of its refusal. */
struct OwnerRow
{
    std::string name;                 /**< The row's name. */
    std::function<Status()> meet;     /**< Reads or writes the malformed owner. */
    StatusCode code;                  /**< The code of the refusal. */
    std::string first;                /**< A text the message holds. */
    std::string second;               /**< Another text the message holds. */
    std::string third;                /**< A third text the message holds. */
};
} // namespace

namespace
{
/** @brief Runs the owner refusal over each way an owner is malformed. */
class Small_CheckpointFormatOwner : public ::testing::TestWithParam<OwnerRow>
{
};
} // namespace

/** @brief Returns the run-state stream with the owner length replaced by @p length. */
std::string with_owner_length(std::uint32_t length)
{
    std::string bytes = run_state_stream();
    patch_u32(bytes, K_OFFSET_RUN_STATE_OWNER_LENGTH, length);
    return bytes;
}
} // namespace

/** @brief Tests that an owner that is empty, too long or cut short is refused. */
TEST_P(Small_CheckpointFormatOwner, AMalformedRunStateOwnerIsRefused)
{
    const OwnerRow& row = GetParam();
    SA_EXPECT_FAILURE(row.meet(), row.code, row.first, row.second, row.third);
}

INSTANTIATE_TEST_SUITE_P(
    Rows, Small_CheckpointFormatOwner,
    ::testing::Values(
        OwnerRow{"Empty", [] { return read_run_state(with_owner_length(0u)); },
                 StatusCode::InvalidFile, "names no owner", "", ""},
        OwnerRow{"TooLong", [] { return read_run_state(with_owner_length(257u)); },
                 StatusCode::InvalidFile, "run-state section", "257", "256"},
        OwnerRow{"CutShort",
                 [] {
                     return read_run_state(run_state_stream().substr(
                         0, K_OFFSET_RUN_STATE_OWNER_LENGTH + 5));
                 },
                 StatusCode::InvalidFile, "ended while reading", "run-state owner", ""},
        OwnerRow{"WriterEmpty",
                 [] {
                     std::ostringstream out;
                     CheckpointWriter writer =
                         SushiAI::Test::require_value(CheckpointWriter::create(out, 0u, 1u));
                     return writer.begin_run_state("");
                 },
                 StatusCode::InvalidDescription, "owner", "0 bytes", ""}),
    [](const ::testing::TestParamInfo<OwnerRow>& info) { return info.param.name; });

/** @brief Tests that a run-state section cut short in a payload names the record. */
TEST(Small_CheckpointFormat, RejectsATruncatedRunStatePayload)
{
    const std::string whole = run_state_stream();
    SA_EXPECT_FAILURE(read_run_state(whole.substr(0, whole.size() - 3)),
                      StatusCode::InvalidFile, "ended while reading", "0.bias.momentum");
}

/** @brief Tests that the run-state section opens only after every model record. */
TEST(Medium_CheckpointFormatDeathTest, TheRunStateOpensAfterTheModelRecords)
{
    std::ostringstream out;
    SA_ASSERT_OK_AND_ASSIGN(CheckpointWriter writer, CheckpointWriter::create(out, 1u, 1u));
    SA_EXPECT_FATAL((void)writer.begin_run_state("sgd"), "declared 1 records", "0 were written");

    std::istringstream in(run_state_stream());
    SA_ASSERT_OK_AND_ASSIGN(CheckpointReader reader, CheckpointReader::open(in));
    SA_EXPECT_FATAL((void)reader.begin_run_state(), "declared 1 records", "0 were read");
}

/** @brief Tests that a file that declared no run state cannot open the section. */
TEST(Medium_CheckpointFormatDeathTest, ARunStateThatWasNotDeclaredCannotOpen)
{
    std::ostringstream out;
    SA_ASSERT_OK_AND_ASSIGN(CheckpointWriter writer, CheckpointWriter::create(out, 0u));
    SA_EXPECT_FATAL((void)writer.begin_run_state("sgd"), "declared no run-state record");

    std::istringstream in(version_one_stream());
    SA_ASSERT_OK_AND_ASSIGN(CheckpointReader reader, CheckpointReader::open(in));
    for (int i = 0; i < 2; ++i)
    {
        SA_ASSERT_OK_AND_ASSIGN(const TensorRecord record, reader.next());
        std::vector<char> sink(record.payload_bytes(), '\0');
        SA_EXPECT_OK(reader.read_payload(record, sink.data()));
    }
    SA_EXPECT_FATAL((void)reader.begin_run_state(), "declares no run-state record");
}

/** @brief Tests that the run-state section holds exactly the records declared. */
TEST(Medium_CheckpointFormatDeathTest, TheRunStateHoldsExactlyTheRecordsDeclared)
{
    std::ostringstream out;
    SA_ASSERT_OK_AND_ASSIGN(CheckpointWriter writer, CheckpointWriter::create(out, 0u, 1u));
    SA_EXPECT_OK(writer.begin_run_state("sgd"));
    SA_EXPECT_FATAL(writer.finish(), "declared 1 run-state records", "0 were written");

    SA_EXPECT_OK(writer.write(TensorRecord{"a", SushiAI::DType::Float32, SushiAI::Shape{2}},
                              K_BIAS.data()));
    SA_EXPECT_FATAL(
        (void)writer.write(TensorRecord{"b", SushiAI::DType::Float32, SushiAI::Shape{2}},
                           K_BIAS.data()),
        "declared 1 run-state records", "'b'");
}
