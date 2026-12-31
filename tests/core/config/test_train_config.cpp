/**************************************************************************/
/* test_train_config.cpp                                                  */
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
 * @file test_train_config.cpp
 * @brief Tests how train and eval documents parse into their typed blocks and which ones they
 *        refuse.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>
#include <gtest/gtest.h>
#include <support/scratch_names.hpp>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/config/model_config.hpp>
#include <SushiAI/config/train_config.hpp>
#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/model_text/model_text.hpp>

using namespace SushiAI;
using Config::Kind;
using Config::TrainSpec;
using Config::Value;
using SushiAI::Config::Kind;
using SushiAI::Config::Value;
using SushiAI::Config::parse_json;

namespace
{
    /** @brief Holds the members every training file states, without the closing brace. */
    constexpr std::string_view K_REQUIRED_MEMBERS = R"({
        "sushiai_train": 1,
        "model": "model.json",
        "objective": {"type": "anchor"},
        "data": {"type": "rings"},
        "optimizer": {"type": "sgd", "momentum": 0.9})";

    /** @brief Holds a schedule member with a key the section reader does not have. */
    constexpr std::string_view K_SCHEDULE_MEMBER =
        R"("schedule": {"type": "step", "base_rate": 0.001, "unread_here": [1, 2]})";

#if defined(_WIN32)
    /** @brief Holds a directory that is absolute on this platform. */
    constexpr std::string_view K_ABSOLUTE_DIRECTORY = "C:/elsewhere";
#else
    /** @brief Holds a directory that is absolute on this platform. */
    constexpr std::string_view K_ABSOLUTE_DIRECTORY = "/elsewhere";
#endif

    /** @brief Parses @p text as a train document, resolving its paths against @p base. */
    Result<TrainSpec> parse_text(const std::string& text, const std::filesystem::path& base)
    {
        SA_TRY_ASSIGN(const Value root, Config::parse_json(text, "<test>"));
        return Config::parse_train(root, "<test>", base);
    }

    /** @brief Parses the required members followed by @p members, each led by a comma. */
    Result<TrainSpec> parse_with(std::string_view members)
    {
        return parse_text(std::string(K_REQUIRED_MEMBERS) + std::string(members) + "}",
                          std::filesystem::path("."));
    }

    /** @brief Parses parse_with()'s document as a version 7 file. */
    Result<TrainSpec> parse_version_7(std::string_view members)
    {
        std::string text(K_REQUIRED_MEMBERS);
        const std::string_view old_version = R"("sushiai_train": 1)";
        text.replace(text.find(old_version), old_version.size(), R"("sushiai_train": 7)");
        return parse_text(text + std::string(members) + "}", std::filesystem::path("."));
    }
} // namespace

/** @brief Tests that a file without the section parses as before, with a null schedule. */
TEST(Small_TrainConfig, AFileWithoutAScheduleHoldsTheNullValue)
{
    SA_ASSERT_OK_AND_ASSIGN(const TrainSpec spec, parse_with(""));

    EXPECT_TRUE(spec.schedule.is_null());
    EXPECT_EQ(spec.optimizer_type, "sgd");
    EXPECT_EQ(spec.epochs, 1);
}

/** @brief Tests that the section is kept whole, its "type" and an unread key included. */
TEST(Small_TrainConfig, TheScheduleIsCarriedAsTheFileStatesIt)
{
    SA_ASSERT_OK_AND_ASSIGN(const TrainSpec spec,
                            parse_with(", " + std::string(K_SCHEDULE_MEMBER)));

    ASSERT_EQ(spec.schedule.kind(), Kind::Object);
    ASSERT_EQ(spec.schedule.keys().size(), 3u);
    SA_ASSERT_OK_AND_ASSIGN(const Value& type, spec.schedule.at("type", "schedule"));
    SA_ASSERT_OK_AND_ASSIGN(const std::string& type_name, type.as_string("type"));
    EXPECT_EQ(type_name, "step");
    SA_ASSERT_OK_AND_ASSIGN(const Value& base_rate, spec.schedule.at("base_rate", "schedule"));
    EXPECT_EQ(base_rate.kind(), Kind::Real);
    EXPECT_TRUE(spec.schedule.has("unread_here"));
}

/** @brief Tests that the parser accepts a schedule of any kind and leaves the check to optim. */
TEST(Small_TrainConfig, AScheduleOfAnotherKindIsCarriedUnchecked)
{
    SA_ASSERT_OK_AND_ASSIGN(const TrainSpec spec, parse_with(R"(, "schedule": "later")"));

    EXPECT_EQ(spec.schedule.kind(), Kind::String);
}

/** @brief Tests that a key beside the known ones is still refused by name. */
TEST(Small_TrainConfig, AKeyBesideTheScheduleIsStillRefused)
{
    SA_EXPECT_FAILURE(parse_with(R"(, "schedules": {})"), StatusCode::InvalidDescription,
                      "'schedules'");
}

/** @brief Tests that a file without "weights" leaves the path empty. */
TEST(Small_TrainConfig, AFileWithoutWeightsHoldsAnEmptyPath)
{
    SA_ASSERT_OK_AND_ASSIGN(const TrainSpec spec, parse_with(""));
    EXPECT_TRUE(spec.weights.empty());
}

/** @brief Tests that "weights" resolves against the directory of the file, as "model" does. */
TEST(Small_TrainConfig, TheWeightsPathResolvesAgainstTheFile)
{
    const std::string text =
        std::string(K_REQUIRED_MEMBERS) + R"(, "weights": "start.sushi"})";
    SA_ASSERT_OK_AND_ASSIGN(const TrainSpec spec,
                            parse_text(text, std::filesystem::path("runs")));

    EXPECT_EQ(spec.weights, std::filesystem::path("runs") / "start.sushi");
    EXPECT_EQ(spec.model_path, std::filesystem::path("runs") / "model.json");
}

/** @brief Tests that "weights" of another kind than a string is refused by name. */
TEST(Small_TrainConfig, WeightsThatAreNoStringAreRefused)
{
    SA_EXPECT_FAILURE(parse_with(R"(, "weights": 3)"), StatusCode::InvalidDescription, "'weights'");
}

/** @brief Tests that "resume" is empty when left out and resolves against the file. */
TEST(Small_TrainConfig, TheResumePathResolvesAgainstTheFile)
{
    SA_ASSERT_OK_AND_ASSIGN(const TrainSpec bare, parse_with(""));
    EXPECT_TRUE(bare.resume.empty());

    const std::string text =
        std::string(K_REQUIRED_MEMBERS) + R"(, "resume": "last.sushi"})";
    SA_ASSERT_OK_AND_ASSIGN(const TrainSpec spec,
                            parse_text(text, std::filesystem::path("runs")));

    EXPECT_EQ(spec.resume, std::filesystem::path("runs") / "last.sushi");
    EXPECT_TRUE(spec.weights.empty());
}

/** @brief Tests that "resume" of another kind than a string is refused by name. */
TEST(Small_TrainConfig, AResumeThatIsNoStringIsRefused)
{
    SA_EXPECT_FAILURE(parse_with(R"(, "resume": true)"), StatusCode::InvalidDescription,
                      "'resume'");
}

/** @brief Tests that a file states "weights" or "resume", and is refused with both. */
TEST(Small_TrainConfig, WeightsAndResumeTogetherAreRefused)
{
    SA_ASSERT_OK_AND_ASSIGN(const TrainSpec bare, parse_with(""));
    SA_EXPECT_OK(Config::check_start(bare, "train.json"));

    SA_ASSERT_OK_AND_ASSIGN(const TrainSpec weights, parse_with(R"(, "weights": "a.sushi")"));
    SA_EXPECT_OK(Config::check_start(weights, "train.json"));

    SA_ASSERT_OK_AND_ASSIGN(const TrainSpec resume, parse_with(R"(, "resume": "a.sushi")"));
    SA_EXPECT_OK(Config::check_start(resume, "train.json"));

    SA_ASSERT_OK_AND_ASSIGN(
        const TrainSpec both, parse_with(R"(, "weights": "a.sushi", "resume": "b.sushi")"));
    SA_EXPECT_FAILURE(Config::check_start(both, "train.json"), StatusCode::InvalidDescription,
                      "'train.json'", "'weights'", "'resume'");
}

/** @brief Tests that "seed" is 0 when left out and holds the integer the file states. */
TEST(Small_TrainConfig, TheSeedIsZeroUnlessTheFileStatesOne)
{
    SA_ASSERT_OK_AND_ASSIGN(const TrainSpec bare, parse_with(""));
    EXPECT_EQ(bare.seed, 0);

    SA_ASSERT_OK_AND_ASSIGN(const TrainSpec spec, parse_with(R"(, "seed": 20261011)"));
    EXPECT_EQ(spec.seed, 20261011);

    SA_ASSERT_OK_AND_ASSIGN(const std::uint64_t seed, Config::read_run_seed(spec, "train.json"));
    EXPECT_EQ(seed, 20261011u);

    SA_ASSERT_OK_AND_ASSIGN(const std::uint64_t absent,
                            Config::read_run_seed(bare, "train.json"));
    EXPECT_EQ(absent, 0u);
}

/** @brief Tests that a "seed" that is no integer is refused by name. */
TEST(Small_TrainConfig, ASeedThatIsNoIntegerIsRefused)
{
    SA_EXPECT_FAILURE(parse_with(R"(, "seed": "seven")"), StatusCode::InvalidDescription, "'seed'");
    SA_EXPECT_FAILURE(parse_with(R"(, "seed": 0.5)"), StatusCode::InvalidDescription, "'seed'");
}

/** @brief Tests that a negative "seed" parses and is refused with the file and the value. */
TEST(Small_TrainConfig, ANegativeSeedIsRefused)
{
    SA_ASSERT_OK_AND_ASSIGN(const TrainSpec negative, parse_with(R"(, "seed": -3)"));
    SA_EXPECT_FAILURE(Config::read_run_seed(negative, "train.json"),
                      StatusCode::InvalidDescription, "'train.json'", "'seed'", "-3");
}

namespace
{
    /** @brief Parses a training file whose data block is @p data. */
    Result<TrainSpec> parse_with_data(std::string_view data)
    {
        const std::string text = R"({"sushiai_train": 1, "model": "model.json",
            "objective": {"type": "anchor"}, "optimizer": {"type": "sgd"}, "data": )"
            + std::string(data) + "}";
        return parse_text(text, std::filesystem::path("."));
    }
} // namespace

/** @brief Tests that a data block with a reader and no type takes the reader type whole. */
TEST(Small_TrainConfig, ADataBlockWithAReaderTakesTheReaderType)
{
    SA_ASSERT_OK_AND_ASSIGN(
        const TrainSpec spec,
        parse_with_data(R"({"reader": "yolo_txt", "task": "detection", "root": "data"})"));

    EXPECT_EQ(spec.data.type, Config::K_READER_DATA_TYPE);
    ASSERT_EQ(spec.data.attributes.keys().size(), 3u);
    SA_ASSERT_OK_AND_ASSIGN(const Value& reader, spec.data.attributes.at("reader", "data"));
    SA_ASSERT_OK_AND_ASSIGN(const std::string& reader_name, reader.as_string("reader"));
    EXPECT_EQ(reader_name, "yolo_txt");
}

/** @brief Tests that a typed data block is read as before, its type stripped. */
TEST(Small_TrainConfig, ATypedDataBlockKeepsItsType)
{
    SA_ASSERT_OK_AND_ASSIGN(const TrainSpec spec,
                            parse_with_data(R"({"type": "mnist", "directory": "data"})"));

    EXPECT_EQ(spec.data.type, "mnist");
    EXPECT_FALSE(spec.data.attributes.has("type"));
    EXPECT_TRUE(spec.data.attributes.has("directory"));
}

/** @brief Tests that a block with both keys is a typed block that still carries "reader". */
TEST(Small_TrainConfig, ATypeBesideAReaderStaysATypedBlock)
{
    SA_ASSERT_OK_AND_ASSIGN(const TrainSpec spec,
                            parse_with_data(R"({"type": "mnist", "reader": "idx"})"));

    EXPECT_EQ(spec.data.type, "mnist");
    EXPECT_TRUE(spec.data.attributes.has("reader"));
}

/** @brief Tests that a data block with neither key is refused for its missing type. */
TEST(Small_TrainConfig, ADataBlockWithNeitherKeyIsRefused)
{
    SA_EXPECT_FAILURE(parse_with_data(R"({"root": "data"})"), StatusCode::InvalidDescription,
                      "'type'");
}

namespace
{
    /** @brief Parses @p text as a train document, resolving paths against ".". */
    Result<SushiAI::Config::TrainSpec> train_from(std::string_view text)
    {
        SA_TRY_ASSIGN(const Value root, parse_json(text, "train.json"));
        return SushiAI::Config::parse_train(root, "train.json", ".");
    }

    constexpr std::string_view K_GOOD_TRAIN = R"({
        "sushiai_train": 1,
        "model": "model.json",
        "objective": {"type": "cross_entropy"},
        "data": {"type": "rings", "batch_size": 8, "batches": 2, "classes": 4},
        "optimizer": {"type": "adamw", "learning_rate": 0.003},
        "epochs": 3,
        "checkpoint": "out/model.sushi"
    })";

    /**
     * @class TemporaryDirectory
     * @brief A directory that removes itself, so a failing test leaves nothing behind.
     */
    class TemporaryDirectory
    {
        public:
            explicit TemporaryDirectory(const char* name)
                : path_(std::filesystem::temp_directory_path() / SushiAI::Test::unique_scratch_name(name))
            {
                std::filesystem::remove_all(path_);
                std::filesystem::create_directories(path_);
            }

            ~TemporaryDirectory()
            {
                std::error_code ignored;
                std::filesystem::remove_all(path_, ignored);
            }

            TemporaryDirectory(const TemporaryDirectory&) = delete;
            TemporaryDirectory& operator=(const TemporaryDirectory&) = delete;

            const std::filesystem::path& path() const noexcept { return path_; }

            /** @brief Writes @p text into this directory as @p name. */
            std::filesystem::path write(const char* name, std::string_view text) const
            {
                const std::filesystem::path file = path_ / name;
                std::ofstream out(file, std::ios::binary);
                out.write(text.data(), static_cast<std::streamsize>(text.size()));
                return file;
            }

        private:
            std::filesystem::path path_;
    };

} // namespace

TEST(Small_TrainConfig, ParsesATrainDocumentIntoItsFourTypedBlocks)
{
    SA_ASSERT_OK_AND_ASSIGN(const SushiAI::Config::TrainSpec spec, train_from(K_GOOD_TRAIN));

    EXPECT_EQ(spec.objective_type, "cross_entropy");
    EXPECT_EQ(spec.data.type, "rings");
    EXPECT_EQ(spec.optimizer_type, "adamw");
    EXPECT_EQ(spec.epochs, 3);

    // Each block's "type" is separated out, so no factory has to allow it.
    EXPECT_FALSE(spec.optimizer_attributes.has("type"));
    SA_ASSERT_OK_AND_ASSIGN(const Value& rate,
                            spec.optimizer_attributes.at("learning_rate", "optimizer"));
    SA_ASSERT_OK_AND_ASSIGN(const double learning_rate, rate.as_real("learning_rate"));
    EXPECT_DOUBLE_EQ(learning_rate, 0.003);
    SA_ASSERT_OK_AND_ASSIGN(const Value& batch, spec.data.attributes.at("batch_size", "data"));
    SA_ASSERT_OK_AND_ASSIGN(const std::int64_t batch_size, batch.as_int("batch_size"));
    EXPECT_EQ(batch_size, 8);
}

TEST(Medium_TrainConfig, ResolvesRelativePathsAgainstTheConfigsOwnDirectory)
{
    const TemporaryDirectory directory("sushiai_config_paths");
    const std::filesystem::path config = directory.write("train.json", K_GOOD_TRAIN);

    SA_ASSERT_OK_AND_ASSIGN(const SushiAI::Config::TrainSpec spec,
                            SushiAI::Config::load_train(config));

    EXPECT_EQ(spec.model_path, directory.path() / "model.json");
    EXPECT_EQ(spec.checkpoint, directory.path() / "out" / "model.sushi");
}

TEST(Small_TrainConfig, LeavesAnAbsolutePathAlone)
{
    const std::filesystem::path absolute =
        std::filesystem::path(K_ABSOLUTE_DIRECTORY) / "model.json";

    // generic_string() writes '/', which JSON does not escape; see tests/core/config/README.md.
    const std::string text =
        R"({"sushiai_train": 1, "model": ")" + absolute.generic_string() +
        R"(", "objective": {"type": "cross_entropy"},
            "data": {"type": "rings"}, "optimizer": {"type": "adamw"}})";

    SA_ASSERT_OK_AND_ASSIGN(const Value root, parse_json(text, "train.json"));
    SA_ASSERT_OK_AND_ASSIGN(
        const SushiAI::Config::TrainSpec spec,
        SushiAI::Config::parse_train(root, "train.json", "/some/other/place"));
    EXPECT_EQ(spec.model_path, absolute);
}

/** @brief Tests that epochs is one when the file omits it. */
TEST(Small_TrainConfig, EpochsDefaultsToOne)
{
    SA_ASSERT_OK_AND_ASSIGN(const SushiAI::Config::TrainSpec defaulted, train_from(R"({
        "sushiai_train": 1, "model": "m.json",
        "objective": {"type": "cross_entropy"},
        "data": {"type": "rings"},
        "optimizer": {"type": "adamw"}
    })"));
    EXPECT_EQ(defaulted.epochs, 1);
    EXPECT_TRUE(defaulted.checkpoint.empty());
}

/** @brief Tests that a non-positive epochs is refused. */
TEST(Small_TrainConfig, ANonPositiveEpochsIsRefused)
{
    SA_EXPECT_FAILURE(train_from(R"({
        "sushiai_train": 1, "model": "m.json",
        "objective": {"type": "cross_entropy"},
        "data": {"type": "rings"},
        "optimizer": {"type": "adamw"},
        "epochs": 0
    })"), StatusCode::InvalidDescription, "'epochs'", "positive");
}

TEST(Small_TrainConfig, AnUnknownTopLevelTrainKeyIsAnError)
{
    SA_EXPECT_FAILURE(train_from(R"({
        "sushiai_train": 1, "model": "m.json",
        "objective": {"type": "cross_entropy"},
        "data": {"type": "rings"},
        "optimizer": {"type": "adamw"},
        "epochz": 3
    })"), StatusCode::InvalidDescription, "'epochz'", "'epochs'");
}

TEST(Small_TrainConfig, AMissingTrainBlockNamesIt)
{
    SA_EXPECT_FAILURE(train_from(R"({
        "sushiai_train": 1, "model": "m.json",
        "objective": {"type": "cross_entropy"},
        "optimizer": {"type": "adamw"}
    })"), StatusCode::InvalidDescription, "'data'");
}

TEST(Small_TrainConfig, ATypedBlockThatIsNotAnObjectIsAnError)
{
    SA_EXPECT_FAILURE(train_from(R"({
        "sushiai_train": 1, "model": "m.json",
        "objective": "cross_entropy",
        "data": {"type": "rings"},
        "optimizer": {"type": "adamw"}
    })"), StatusCode::InvalidDescription, "'objective'", "a string");
}

TEST(Small_TrainConfig, AFutureTrainVersionIsAnError)
{
    SA_EXPECT_FAILURE(train_from(R"({
        "sushiai_train": 10, "model": "m.json",
        "objective": {"type": "cross_entropy"},
        "data": {"type": "rings"},
        "optimizer": {"type": "adamw"}
    })"), StatusCode::InvalidFile, "version 10", "version 9");
}

namespace
{
    /** @brief Parses a train file of @p version that states @p members after its checkpoint path. */
    Result<TrainSpec> checkpoint_every_file(int version, const std::string& members)
    {
        return train_from("{\"sushiai_train\": " + std::to_string(version) + R"(, "model": "m.json",
            "objective": {"type": "cross_entropy"}, "data": {"type": "rings"},
            "optimizer": {"type": "adamw"}, "checkpoint": "run.sushi")" + members + "}");
    }
} // namespace

/** @brief Tests that a train file without checkpoint_every writes its checkpoint at the end only. */
TEST(Small_TrainConfig, AFileWithoutCheckpointEveryWritesOnlyAtTheEnd)
{
    SA_ASSERT_OK_AND_ASSIGN(const TrainSpec spec, checkpoint_every_file(4, ""));

    EXPECT_EQ(spec.checkpoint_every.unit, Config::CheckpointUnit::None);
    EXPECT_EQ(spec.checkpoint_every.count, 0);
}

/** @brief Tests that checkpoint_every counts epochs when it names epochs. */
TEST(Small_TrainConfig, CheckpointEveryNamesEpochs)
{
    SA_ASSERT_OK_AND_ASSIGN(const TrainSpec spec,
                            checkpoint_every_file(4, R"(, "checkpoint_every": {"epochs": 2})"));

    EXPECT_EQ(spec.checkpoint_every.unit, Config::CheckpointUnit::Epochs);
    EXPECT_EQ(spec.checkpoint_every.count, 2);
}

/** @brief Tests that checkpoint_every counts updates when it names batches. */
TEST(Small_TrainConfig, CheckpointEveryNamesBatches)
{
    SA_ASSERT_OK_AND_ASSIGN(const TrainSpec spec,
                            checkpoint_every_file(4, R"(, "checkpoint_every": {"batches": 3})"));

    EXPECT_EQ(spec.checkpoint_every.unit, Config::CheckpointUnit::Batches);
    EXPECT_EQ(spec.checkpoint_every.count, 3);
}

/** @brief Tests that an object naming neither epochs nor batches is refused. */
TEST(Small_TrainConfig, CheckpointEveryNamingNothingIsRefused)
{
    SA_EXPECT_FAILURE(checkpoint_every_file(4, R"(, "checkpoint_every": {})"),
                      StatusCode::InvalidDescription, "'checkpoint_every'", "exactly one");
}

/** @brief Tests that an object naming both epochs and batches is refused. */
TEST(Small_TrainConfig, CheckpointEveryNamingBothIsRefused)
{
    SA_EXPECT_FAILURE(
        checkpoint_every_file(4, R"(, "checkpoint_every": {"epochs": 1, "batches": 2})"),
        StatusCode::InvalidDescription, "'checkpoint_every'", "exactly one");
}

/** @brief Tests that a count of zero is refused. */
TEST(Small_TrainConfig, ACheckpointEveryOfZeroIsRefused)
{
    SA_EXPECT_FAILURE(checkpoint_every_file(4, R"(, "checkpoint_every": {"batches": 0})"),
                      StatusCode::InvalidDescription, "'checkpoint_every.batches'", "positive");
}

/** @brief Tests that a count that is no integer is refused. */
TEST(Small_TrainConfig, ACheckpointEveryThatIsNoIntegerIsRefused)
{
    SA_EXPECT_FAILURE(checkpoint_every_file(4, R"(, "checkpoint_every": {"epochs": "two"})"),
                      StatusCode::InvalidDescription, "'checkpoint_every.epochs'");
}

/** @brief Tests that a member checkpoint_every does not know is refused. */
TEST(Small_TrainConfig, CheckpointEveryRefusesAnUnknownMember)
{
    SA_EXPECT_FAILURE(checkpoint_every_file(4, R"(, "checkpoint_every": {"seconds": 60})"),
                      StatusCode::InvalidDescription, "'seconds'");
}

/** @brief Tests that a version 3 file naming checkpoint_every is refused as an unknown key. */
TEST(Small_TrainConfig, AVersionThreeFileRefusesCheckpointEvery)
{
    SA_EXPECT_FAILURE(checkpoint_every_file(3, R"(, "checkpoint_every": {"epochs": 1})"),
                      StatusCode::InvalidDescription, "'checkpoint_every'");
}

/** @brief Tests that checkpoint_every without a checkpoint path is refused. */
TEST(Small_TrainConfig, CheckpointEveryWithoutACheckpointPathIsRefused)
{
    SA_EXPECT_FAILURE(train_from(R"({
        "sushiai_train": 4, "model": "m.json",
        "objective": {"type": "cross_entropy"}, "data": {"type": "rings"},
        "optimizer": {"type": "adamw"}, "checkpoint_every": {"epochs": 1}
    })"), StatusCode::InvalidDescription, "'checkpoint_every'", "'checkpoint'");
}

/** @brief Tests that a version 1 file without a cluster section still reads. */
TEST(Small_TrainConfig, AVersionOneFileStillReads)
{
    SA_ASSERT_OK_AND_ASSIGN(const TrainSpec spec, parse_with(""));

    EXPECT_EQ(spec.optimizer_type, "sgd");
    EXPECT_TRUE(spec.cluster.is_null());
}

/** @brief Tests that a version 1 file that states "cluster" is refused, naming the key. */
TEST(Small_TrainConfig, AClusterInAVersionOneFileIsRefused)
{
    SA_EXPECT_FAILURE(parse_with(R"(, "cluster": {})"), StatusCode::InvalidDescription,
                      "'cluster'");
}

/** @brief Tests that a version 2 file carries its cluster section as the file states it. */
TEST(Small_TrainConfig, AVersionTwoFileCarriesTheClusterUnread)
{
    SA_ASSERT_OK_AND_ASSIGN(const TrainSpec spec, train_from(R"({
        "sushiai_train": 2, "model": "m.json",
        "objective": {"type": "cross_entropy"},
        "data": {"type": "rings"},
        "optimizer": {"type": "adamw"},
        "cluster": {"listen": "0.0.0.0:7700", "unread_here": 1}
    })"));

    ASSERT_EQ(spec.cluster.kind(), Kind::Object);
    EXPECT_TRUE(spec.cluster.has("unread_here"));
}

/** @brief Tests that a file that does not state "deterministic" asks for a deterministic run. */
TEST(Small_TrainConfig, ARunIsDeterministicUnlessTheFileSaysOtherwise)
{
    SA_ASSERT_OK_AND_ASSIGN(const TrainSpec spec, train_from(R"({
        "sushiai_train": 3, "model": "m.json",
        "objective": {"type": "cross_entropy"},
        "data": {"type": "rings"},
        "optimizer": {"type": "adamw"}
    })"));

    EXPECT_TRUE(spec.deterministic);
}

/** @brief Tests that "deterministic" reads back as the file states it, true or false. */
TEST(Small_TrainConfig, TheDeterministicKeyReadsBackAsStated)
{
    const std::string head = R"({
        "sushiai_train": 3, "model": "m.json",
        "objective": {"type": "cross_entropy"},
        "data": {"type": "rings"},
        "optimizer": {"type": "adamw"},
        "deterministic": )";

    SA_ASSERT_OK_AND_ASSIGN(const TrainSpec off, train_from(head + "false}"));
    EXPECT_FALSE(off.deterministic);

    SA_ASSERT_OK_AND_ASSIGN(const TrainSpec on, train_from(head + "true}"));
    EXPECT_TRUE(on.deterministic);
}

/** @brief Tests that "deterministic" must be a boolean and names the key when it is not. */
TEST(Small_TrainConfig, ADeterministicKeyThatIsNoBooleanNamesTheKey)
{
    SA_EXPECT_FAILURE(train_from(R"({
        "sushiai_train": 3, "model": "m.json",
        "objective": {"type": "cross_entropy"},
        "data": {"type": "rings"},
        "optimizer": {"type": "adamw"},
        "deterministic": 1
    })"), StatusCode::InvalidDescription, "'deterministic'");
}

/** @brief Tests that a version 2 file that states "deterministic" is refused, naming the key. */
TEST(Small_TrainConfig, ADeterministicKeyInAVersionTwoFileIsRefused)
{
    SA_EXPECT_FAILURE(train_from(R"({
        "sushiai_train": 2, "model": "m.json",
        "objective": {"type": "cross_entropy"},
        "data": {"type": "rings"},
        "optimizer": {"type": "adamw"},
        "deterministic": false
    })"), StatusCode::InvalidDescription, "'deterministic'");
}

TEST(Small_TrainConfig, ParsesAnEvalDocument)
{
    SA_ASSERT_OK_AND_ASSIGN(const Value root, parse_json(R"({
            "sushiai_data": 1,
            "data": {"type": "rings", "batch_size": 512, "batches": 1, "seed": 3735928575}
        })", "eval.json"));
    SA_ASSERT_OK_AND_ASSIGN(const SushiAI::Config::DataSpec data,
                            SushiAI::Config::parse_data(root, "eval.json", {}));

    EXPECT_EQ(data.type, "rings");
    SA_ASSERT_OK_AND_ASSIGN(const Value& batch, data.attributes.at("batch_size", "data"));
    SA_ASSERT_OK_AND_ASSIGN(const std::int64_t batch_size, batch.as_int("batch_size"));
    EXPECT_EQ(batch_size, 512);
    SA_ASSERT_OK_AND_ASSIGN(const Value& seed, data.attributes.at("seed", "data"));
    SA_ASSERT_OK_AND_ASSIGN(const std::int64_t seed_value, seed.as_int("seed"));
    EXPECT_EQ(seed_value, 3735928575);
}

TEST(Small_TrainConfig, AnEvalDocumentCarriesNoModelBlock)
{
    // An eval document naming a model is an error; see tests/core/config/README.md.
    SA_ASSERT_OK_AND_ASSIGN(
        const Value root,
        parse_json(R"({"sushiai_data": 1, "data": {"type": "rings"}, "model": "m.json"})",
                   "eval.json"));
    SA_EXPECT_FAILURE(SushiAI::Config::parse_data(root, "eval.json", {}),
                      StatusCode::InvalidDescription, "'model'", "'data'");
}

namespace
{
    /** @brief Parses a data document that carries a "detection" object with the given body. */
    Result<SushiAI::Config::DataDocument> parse_detection(const std::string& body)
    {
        SA_TRY_ASSIGN(const Value root,
                      parse_json(R"({"sushiai_data": 1, "data": {"type": "rings"},
                                     "detection": )" + body + "}", "eval.json"));
        return SushiAI::Config::parse_data_document(root, "eval.json", {});
    }
} // namespace

TEST(Small_TrainConfig, ADataDocumentCarriesItsDetectionThresholds)
{
    SA_ASSERT_OK_AND_ASSIGN(
        const SushiAI::Config::DataDocument document,
        parse_detection(R"({"score_threshold": 0.5, "suppression_threshold": 0.75,
                            "confidence_floor": 0.25})"));

    EXPECT_EQ(document.detection.score_threshold, std::optional<float>(0.5f));
    EXPECT_EQ(document.detection.suppression_threshold, std::optional<float>(0.75f));
    EXPECT_EQ(document.detection.confidence_floor, std::optional<float>(0.25f));
}

TEST(Small_TrainConfig, ADataDocumentWithoutDetectionLeavesEveryThresholdUnset)
{
    SA_ASSERT_OK_AND_ASSIGN(const Value root, parse_json(
        R"({"sushiai_data": 1, "data": {"type": "rings"}})", "eval.json"));
    SA_ASSERT_OK_AND_ASSIGN(const SushiAI::Config::DataDocument document,
                            SushiAI::Config::parse_data_document(root, "eval.json", {}));

    EXPECT_FALSE(document.detection.score_threshold.has_value());
    EXPECT_FALSE(document.detection.suppression_threshold.has_value());
    EXPECT_FALSE(document.detection.confidence_floor.has_value());
}

TEST(Small_TrainConfig, ADetectionObjectKeepsTheKeysItStates)
{
    SA_ASSERT_OK_AND_ASSIGN(const SushiAI::Config::DataDocument document,
                            parse_detection(R"({"confidence_floor": 0.5})"));

    EXPECT_FALSE(document.detection.score_threshold.has_value());
    EXPECT_FALSE(document.detection.suppression_threshold.has_value());
    EXPECT_EQ(document.detection.confidence_floor, std::optional<float>(0.5f));
}

TEST(Small_TrainConfig, TheDataReaderThatReadsNoThresholdsRefusesTheDetectionKey)
{
    SA_ASSERT_OK_AND_ASSIGN(const Value root, parse_json(
        R"({"sushiai_data": 1, "data": {"type": "rings"}, "detection": {}})", "eval.json"));

    SA_EXPECT_FAILURE(SushiAI::Config::parse_data(root, "eval.json", {}),
                      StatusCode::InvalidDescription, "'detection'");
}

TEST(Small_TrainConfig, ADetectionObjectRefusesAKeyItDoesNotKnow)
{
    SA_EXPECT_FAILURE(parse_detection(R"({"score": 0.5})"), StatusCode::InvalidDescription,
                      "'score'");
}

TEST(Small_TrainConfig, AScoreThresholdAboveOneIsRefused)
{
    SA_EXPECT_FAILURE(parse_detection(R"({"score_threshold": 1.5})"),
                      StatusCode::InvalidDescription, "'detection.score_threshold'", "1.5");
}

TEST(Small_TrainConfig, ASuppressionThresholdOfZeroIsRefused)
{
    SA_EXPECT_FAILURE(parse_detection(R"({"suppression_threshold": 0})"),
                      StatusCode::InvalidDescription, "'detection.suppression_threshold'");
}

TEST(Small_TrainConfig, AConfidenceFloorAboveTheScoreThresholdIsRefused)
{
    SA_EXPECT_FAILURE(parse_detection(R"({"score_threshold": 0.25, "confidence_floor": 0.5})"),
                      StatusCode::InvalidDescription, "'detection.confidence_floor'",
                      "'score_threshold'");
}

TEST(Small_TrainConfig, ADetectionThresholdThatIsNoNumberIsRefused)
{
    SA_EXPECT_FAILURE(parse_detection(R"({"score_threshold": "high"})"),
                      StatusCode::InvalidDescription, "'detection.score_threshold'");
}

TEST(Small_TrainConfig, ADataRootResolvesAgainstTheDocumentsDirectory)
{
    SA_ASSERT_OK_AND_ASSIGN(const SushiAI::Config::TrainSpec spec, parse_text(R"({
        "sushiai_train": 1, "model": "m.json",
        "objective": {"type": "cross_entropy"},
        "data": {"reader": "yolo_txt", "root": "datasets/coco128"},
        "optimizer": {"type": "adamw"}
    })", "examples/yolo"));
    SA_ASSERT_OK_AND_ASSIGN(const Value& root, spec.data.attributes.at("root", "data"));
    SA_ASSERT_OK_AND_ASSIGN(const std::string& text, root.as_string("root"));
    EXPECT_EQ(text, "examples/yolo/datasets/coco128");
}

TEST(Small_TrainConfig, AnAbsoluteDataRootIsKeptAsStated)
{
    const std::filesystem::path absolute = std::filesystem::path(K_ABSOLUTE_DIRECTORY) / "coco128";
    SA_ASSERT_OK_AND_ASSIGN(const Value document, parse_json(
        R"({"sushiai_data": 1, "data": {"type": "rings", "root": ")" + absolute.generic_string()
            + R"("}})", "eval.json"));
    SA_ASSERT_OK_AND_ASSIGN(const SushiAI::Config::DataSpec data,
                            SushiAI::Config::parse_data(document, "eval.json", "examples/yolo"));
    SA_ASSERT_OK_AND_ASSIGN(const Value& root, data.attributes.at("root", "data"));
    SA_ASSERT_OK_AND_ASSIGN(const std::string& text, root.as_string("root"));
    EXPECT_EQ(std::filesystem::path(text), absolute);
}

TEST(Small_TrainConfig, AnEmptyBaseKeepsARelativeDataRoot)
{
    SA_ASSERT_OK_AND_ASSIGN(const Value document, parse_json(
        R"({"sushiai_data": 1, "data": {"reader": "yolo_txt", "root": "datasets/coco128"}})",
        "eval.json"));
    SA_ASSERT_OK_AND_ASSIGN(const SushiAI::Config::DataSpec data,
                            SushiAI::Config::parse_data(document, "eval.json", {}));
    SA_ASSERT_OK_AND_ASSIGN(const Value& root, data.attributes.at("root", "data"));
    SA_ASSERT_OK_AND_ASSIGN(const std::string& text, root.as_string("root"));
    EXPECT_EQ(text, "datasets/coco128");
}

TEST(Medium_TrainConfig, LoadingAnAbsentFileNamesThePath)
{
    SA_EXPECT_FAILURE(SushiAI::Config::load_train("no/such/train.json"),
                      StatusCode::FileNotFound, "no/such/train.json");
}

namespace
{
    /** @brief Parses a version @p version train file that states @p members after its optimizer. */
    Result<TrainSpec> sharing_file(int version, const std::string& members)
    {
        return train_from("{\"sushiai_train\": " + std::to_string(version) + R"(, "model": "m.json",
            "objective": {"type": "cross_entropy"}, "data": {"type": "rings"},
            "optimizer": {"type": "adamw"})" + members + "}");
    }
} // namespace

/** @brief Tests that a file without "work_sharing" leaves sharing off. */
TEST(Small_TrainConfig, AFileWithoutWorkSharingLeavesSharingOff)
{
    SA_ASSERT_OK_AND_ASSIGN(const TrainSpec spec, sharing_file(6, ""));

    EXPECT_EQ(spec.work_sharing, Config::WorkSharing::Off);
}

/** @brief Tests that "time" reads back as time sharing. */
TEST(Small_TrainConfig, WorkSharingTimeReadsAsTime)
{
    SA_ASSERT_OK_AND_ASSIGN(const TrainSpec spec, sharing_file(6, R"(, "work_sharing": "time")"));

    EXPECT_EQ(spec.work_sharing, Config::WorkSharing::Time);
}

/** @brief Tests that "energy" reads back as energy sharing. */
TEST(Small_TrainConfig, WorkSharingEnergyReadsAsEnergy)
{
    SA_ASSERT_OK_AND_ASSIGN(const TrainSpec spec,
                            sharing_file(6, R"(, "work_sharing": "energy")"));

    EXPECT_EQ(spec.work_sharing, Config::WorkSharing::Energy);
}

/** @brief Tests that "off" stated outright reads back as no sharing. */
TEST(Small_TrainConfig, WorkSharingOffReadsAsOff)
{
    SA_ASSERT_OK_AND_ASSIGN(const TrainSpec spec, sharing_file(6, R"(, "work_sharing": "off")"));

    EXPECT_EQ(spec.work_sharing, Config::WorkSharing::Off);
}

/** @brief Tests that a spelling other than off, time and energy is refused, naming it. */
TEST(Small_TrainConfig, AnUnknownWorkSharingIsRefused)
{
    SA_EXPECT_FAILURE(sharing_file(6, R"(, "work_sharing": "fastest")"),
                      StatusCode::InvalidDescription, "'work_sharing'", "'fastest'");
}

/** @brief Tests that a version 5 file that states "work_sharing" is refused, naming the key. */
TEST(Small_TrainConfig, AVersionFiveFileRefusesWorkSharing)
{
    SA_EXPECT_FAILURE(sharing_file(5, R"(, "work_sharing": "time")"),
                      StatusCode::InvalidDescription, "'work_sharing'");
}

/** @brief Tests that a file without "replay" lets a step run as one command graph. */
TEST(Small_TrainConfig, AFileWithoutReplayLetsAStepReplay)
{
    SA_ASSERT_OK_AND_ASSIGN(const TrainSpec spec, sharing_file(8, ""));

    EXPECT_TRUE(spec.replay);
}

/** @brief Tests that "replay": false reads back as false. */
TEST(Small_TrainConfig, AReplayTurnedOffReadsAsFalse)
{
    SA_ASSERT_OK_AND_ASSIGN(const TrainSpec spec, sharing_file(8, R"(, "replay": false)"));

    EXPECT_FALSE(spec.replay);
}

/** @brief Tests that a "replay" that is no boolean is refused, naming the key. */
TEST(Small_TrainConfig, AReplayThatIsNoBooleanIsRefused)
{
    SA_EXPECT_FAILURE(sharing_file(8, R"(, "replay": "off")"), StatusCode::InvalidDescription,
                      "'replay'");
}

/** @brief Tests that a version 7 file that states "replay" is refused, naming the key. */
TEST(Small_TrainConfig, AVersionSevenFileRefusesReplay)
{
    SA_EXPECT_FAILURE(sharing_file(7, R"(, "replay": true)"), StatusCode::InvalidDescription,
                      "'replay'");
}

/** @brief Tests that a file without "product_precision" keeps every bit of a factor. */
TEST(Small_TrainConfig, AFileWithoutAProductPrecisionKeepsEveryBit)
{
    SA_ASSERT_OK_AND_ASSIGN(const TrainSpec spec, sharing_file(9, ""));

    EXPECT_EQ(spec.product_precision, Config::ProductPrecision::Float32);
}

/** @brief Tests that "tensor_float32" reads back as the precision it names. */
TEST(Small_TrainConfig, ATensorFloatFileReadsAsRoundedFactors)
{
    SA_ASSERT_OK_AND_ASSIGN(const TrainSpec spec,
                            sharing_file(9, R"(, "product_precision": "tensor_float32")"));

    EXPECT_EQ(spec.product_precision, Config::ProductPrecision::TensorFloat32);
}

/** @brief Tests that a precision no build has is refused, naming the key and the spelling. */
TEST(Small_TrainConfig, AnUnknownProductPrecisionIsRefused)
{
    SA_EXPECT_FAILURE(sharing_file(9, R"(, "product_precision": "tf32")"),
                      StatusCode::InvalidDescription, "'product_precision'", "'tf32'");
}

/** @brief Tests that a version 8 file that states "product_precision" is refused. */
TEST(Small_TrainConfig, AVersionEightFileRefusesAProductPrecision)
{
    SA_EXPECT_FAILURE(sharing_file(8, R"(, "product_precision": "float32")"),
                      StatusCode::InvalidDescription, "'product_precision'");
}

/** @brief Tests that a file stating "device_split" is refused, naming "work_sharing". */
TEST(Small_TrainConfig, ADeviceSplitIsRefusedNamingWorkSharing)
{
    SA_EXPECT_FAILURE(sharing_file(5, R"(, "device_split": [
        {"device": "gpu", "rows": 4}, {"device": "cpu", "rows": 4}])"),
                      StatusCode::Unsupported, "'device_split'", "work_sharing");
}

/** @brief Tests that a version 7 file without the three graph keys holds three null values. */
TEST(Small_TrainConfig, AFileWithoutTheGraphKeysHoldsNullValues)
{
    SA_ASSERT_OK_AND_ASSIGN(const TrainSpec spec, sharing_file(7, ""));

    EXPECT_TRUE(spec.precision.is_null());
    EXPECT_TRUE(spec.fusion.is_null());
    EXPECT_TRUE(spec.rematerialise.is_null());
}

/** @brief Tests that a version 7 file carries its three graph keys as the file states them. */
TEST(Small_TrainConfig, AVersionSevenFileCarriesTheGraphKeysUnread)
{
    SA_ASSERT_OK_AND_ASSIGN(const TrainSpec spec, sharing_file(7, R"(,
        "precision": {"type": "fp16", "loss_scaling": false},
        "fusion": false, "rematerialise": "off")"));

    ASSERT_EQ(spec.precision.kind(), Kind::Object);
    EXPECT_TRUE(spec.precision.has("type"));
    EXPECT_TRUE(spec.precision.has("loss_scaling"));
    EXPECT_EQ(spec.fusion.kind(), Kind::Bool);
    EXPECT_EQ(spec.rematerialise.kind(), Kind::String);
}

/** @brief Tests that a version 7 file carries its parameter groups as the value it states. */
TEST(Small_TrainConfig, AVersionSevenFileCarriesTheParameterGroupsUnread)
{
    SA_ASSERT_OK_AND_ASSIGN(const TrainSpec spec, sharing_file(7, R"(,
        "parameter_groups": {"type": "llrd", "decay": 0.75})"));

    ASSERT_EQ(spec.parameter_groups.kind(), Kind::Object);
    EXPECT_TRUE(spec.parameter_groups.has("decay"));
}

/** @brief Tests that a file without parameter groups holds a null value for them. */
TEST(Small_TrainConfig, AFileWithoutParameterGroupsHoldsANullValue)
{
    SA_ASSERT_OK_AND_ASSIGN(const TrainSpec spec, sharing_file(7, ""));

    EXPECT_TRUE(spec.parameter_groups.is_null());
}

/** @brief Tests that a version 7 file states how many batches one update reads. */
TEST(Small_TrainConfig, AVersionSevenFileStatesItsAccumulationSteps)
{
    SA_ASSERT_OK_AND_ASSIGN(const TrainSpec spec, sharing_file(7, R"(, "grad_accum_steps": 4)"));

    EXPECT_EQ(spec.grad_accum_steps, 4);
}

/** @brief Tests that a file without the key reads one batch per update. */
TEST(Small_TrainConfig, AFileWithoutAccumulationStepsReadsOneBatchPerUpdate)
{
    SA_ASSERT_OK_AND_ASSIGN(const TrainSpec spec, sharing_file(7, ""));

    EXPECT_EQ(spec.grad_accum_steps, 1);
}

/** @brief Tests that zero accumulation steps are refused, naming the key and the value. */
TEST(Small_TrainConfig, ZeroAccumulationStepsAreRefused)
{
    SA_EXPECT_FAILURE(sharing_file(7, R"(, "grad_accum_steps": 0)"),
                      StatusCode::InvalidDescription, "'grad_accum_steps' must be positive",
                      "it is 0");
}

/** @brief Tests that accumulation steps stated as a number with a fraction are refused. */
TEST(Small_TrainConfig, AccumulationStepsThatAreNoWholeNumberAreRefused)
{
    SA_EXPECT_FAILURE(sharing_file(7, R"(, "grad_accum_steps": 2.5)"),
                      StatusCode::InvalidDescription, "'grad_accum_steps'");
}

/** @brief Tests that a version 7 file hands its "ema" value on unread. */
TEST(Small_TrainConfig, AVersionSevenFileHoldsItsAverageUnread)
{
    SA_ASSERT_OK_AND_ASSIGN(const TrainSpec spec,
                            sharing_file(7, R"(, "ema": {"decay": 0.5, "no_such_key": 1})"));

    ASSERT_EQ(spec.ema.kind(), Kind::Object);
    EXPECT_TRUE(spec.ema.has("no_such_key"));
}

/** @brief Tests that a file without the key holds a null "ema" value. */
TEST(Small_TrainConfig, AFileWithoutAnAverageHoldsANullValue)
{
    SA_ASSERT_OK_AND_ASSIGN(const TrainSpec spec, sharing_file(7, ""));

    EXPECT_TRUE(spec.ema.is_null());
}

/** @brief Tests that the file of the averaged weights is resolved like the checkpoint. */
TEST(Small_TrainConfig, TheFileOfTheAveragedWeightsIsResolvedLikeTheCheckpoint)
{
    SA_ASSERT_OK_AND_ASSIGN(
        const TrainSpec spec,
        sharing_file(7, R"(, "ema": {}, "checkpoint": "out/model.sushi",
                             "averaged_weights": "out/averaged.sushi")"));

    EXPECT_EQ(spec.averaged_weights.filename(), "averaged.sushi");
    EXPECT_EQ(spec.averaged_weights.parent_path(), spec.checkpoint.parent_path());
}

/** @brief Tests that a file without the key names no file for the averaged weights. */
TEST(Small_TrainConfig, AFileWithoutAveragedWeightsNamesNoFileForThem)
{
    SA_ASSERT_OK_AND_ASSIGN(const TrainSpec spec, sharing_file(7, R"(, "ema": {})"));

    EXPECT_TRUE(spec.averaged_weights.empty());
}

/** @brief Tests that a file of averaged weights with no "ema" is read, for the run to judge. */
TEST(Small_TrainConfig, AveragedWeightsWithoutAnEmaKeyAreLeftToTheRun)
{
    SA_ASSERT_OK_AND_ASSIGN(const TrainSpec spec,
                            sharing_file(7, R"(, "averaged_weights": "averaged.sushi")"));

    EXPECT_EQ(spec.averaged_weights.filename(), "averaged.sushi");
}

/** @brief Tests that a file without "validation" holds none. */
TEST(Small_TrainConfig, AFileWithoutValidationHoldsNone)
{
    SA_ASSERT_OK_AND_ASSIGN(const TrainSpec spec, sharing_file(7, ""));

    EXPECT_FALSE(spec.validation.has_value());
}

/** @brief Tests that "validation" reads its data block and its two defaults. */
TEST(Small_TrainConfig, AValidationObjectReadsItsDataBlockAndItsDefaults)
{
    SA_ASSERT_OK_AND_ASSIGN(
        const TrainSpec spec,
        sharing_file(7, R"(, "validation": {"data": {"type": "synthetic"}})"));

    ASSERT_TRUE(spec.validation.has_value());
    EXPECT_EQ(spec.validation->data.type, "synthetic");
    EXPECT_EQ(spec.validation->every_epochs, 1);
    EXPECT_FALSE(spec.validation->use_ema);
}

/** @brief Tests that "every_epochs" and "use_ema" read back as stated. */
TEST(Small_TrainConfig, AValidationObjectReadsItsIntervalAndItsWeights)
{
    SA_ASSERT_OK_AND_ASSIGN(
        const TrainSpec spec,
        sharing_file(7, R"(, "ema": {}, "validation": {"data": {"type": "rings"},
                             "every_epochs": 3, "use_ema": true})"));

    ASSERT_TRUE(spec.validation.has_value());
    EXPECT_EQ(spec.validation->every_epochs, 3);
    EXPECT_TRUE(spec.validation->use_ema);
}

/** @brief Tests that a validation that is no object is refused. */
TEST(Small_TrainConfig, AValidationThatIsNoObjectIsRefused)
{
    SA_EXPECT_FAILURE(sharing_file(7, R"(, "validation": "rings")"),
                      StatusCode::InvalidDescription, "'validation'", "object");
}

/** @brief Tests that a validation without a data block is refused. */
TEST(Small_TrainConfig, AValidationWithoutADataBlockIsRefused)
{
    SA_EXPECT_FAILURE(sharing_file(7, R"(, "validation": {})"),
                      StatusCode::InvalidDescription, "'validation'", "data");
}

/** @brief Tests that a key the validation object does not know is refused. */
TEST(Small_TrainConfig, AValidationRefusesAKeyItDoesNotKnow)
{
    SA_EXPECT_FAILURE(
        sharing_file(7, R"(, "validation": {"data": {"type": "rings"}, "every": 2})"),
        StatusCode::InvalidDescription, "'validation'", "every");
}

/** @brief Tests that an interval of zero epochs is refused. */
TEST(Small_TrainConfig, AValidationEveryZeroEpochsIsRefused)
{
    SA_EXPECT_FAILURE(
        sharing_file(7, R"(, "validation": {"data": {"type": "rings"}, "every_epochs": 0})"),
        StatusCode::InvalidDescription, "'every_epochs'", "positive");
}

/** @brief Tests that validating the averaged weights of a file with no average is refused. */
TEST(Small_TrainConfig, AValidationOfAveragedWeightsWithoutAnAverageIsRefused)
{
    SA_EXPECT_FAILURE(
        sharing_file(7, R"(, "validation": {"data": {"type": "rings"}, "use_ema": true})"),
        StatusCode::InvalidDescription, "'use_ema'", "no 'ema'");
}

/** @brief Tests that a version 7 file hands the four lifecycle values on unread. */
TEST(Small_TrainConfig, AVersionSevenFileHoldsTheLifecycleKeysUnread)
{
    SA_ASSERT_OK_AND_ASSIGN(
        const TrainSpec spec,
        sharing_file(7, R"(, "early_stopping": {"no_such_key": 1},
                             "checkpoint_policy": {"no_such_key": 1},
                             "spike_guard": {"no_such_key": 1},
                             "metric_sinks": [{"no_such_key": 1}])"));

    EXPECT_TRUE(spec.early_stopping.has("no_such_key"));
    EXPECT_TRUE(spec.checkpoint_policy.has("no_such_key"));
    EXPECT_TRUE(spec.spike_guard.has("no_such_key"));
    EXPECT_EQ(spec.metric_sinks.kind(), Kind::Array);
}

/** @brief Tests that a file without the four lifecycle keys holds a null value for each. */
TEST(Small_TrainConfig, AFileWithoutTheLifecycleKeysHoldsNullValues)
{
    SA_ASSERT_OK_AND_ASSIGN(const TrainSpec spec, sharing_file(7, ""));

    EXPECT_TRUE(spec.early_stopping.is_null());
    EXPECT_TRUE(spec.checkpoint_policy.is_null());
    EXPECT_TRUE(spec.spike_guard.is_null());
    EXPECT_TRUE(spec.metric_sinks.is_null());
}

/** @brief Tests that a file without "save_on_signal" does not ask for it. */
TEST(Small_TrainConfig, AFileWithoutSaveOnSignalDoesNotAskForIt)
{
    SA_ASSERT_OK_AND_ASSIGN(const TrainSpec spec,
                            sharing_file(7, R"(, "checkpoint": "out/model.sushi")"));

    EXPECT_FALSE(spec.save_on_signal);
}

/** @brief Tests that "save_on_signal" beside a checkpoint is read as stated. */
TEST(Small_TrainConfig, SaveOnSignalBesideACheckpointIsReadAsStated)
{
    SA_ASSERT_OK_AND_ASSIGN(
        const TrainSpec spec,
        sharing_file(7, R"(, "checkpoint": "out/model.sushi", "save_on_signal": true)"));

    EXPECT_TRUE(spec.save_on_signal);
}

/** @brief Tests that "save_on_signal" without a checkpoint to write is refused. */
TEST(Small_TrainConfig, SaveOnSignalWithoutACheckpointIsRefused)
{
    SA_EXPECT_FAILURE(sharing_file(7, R"(, "save_on_signal": true)"),
                      StatusCode::InvalidDescription, "'save_on_signal'", "no 'checkpoint'");
}

/** @brief Tests that a false "save_on_signal" needs no checkpoint. */
TEST(Small_TrainConfig, AFalseSaveOnSignalNeedsNoCheckpoint)
{
    SA_ASSERT_OK_AND_ASSIGN(const TrainSpec spec,
                            sharing_file(7, R"(, "save_on_signal": false)"));

    EXPECT_FALSE(spec.save_on_signal);
}

/** @brief Tests that a "save_on_signal" that is no boolean is refused, naming the key. */
TEST(Small_TrainConfig, ASaveOnSignalThatIsNoBooleanIsRefused)
{
    SA_EXPECT_FAILURE(
        sharing_file(7, R"(, "checkpoint": "out/model.sushi", "save_on_signal": "yes")"),
        StatusCode::InvalidDescription, "'save_on_signal'");
}

namespace
{
    /** @brief Names one key that a file older than version 7 may not state, with a value. */
    struct GraphKeyRow
    {
        const char* key;    /**< @brief Names the key. */
        const char* member; /**< @brief Holds the member a file states it with. */
    };

    /** @brief Runs once per key that version 7 added. */
    class Small_TrainConfigGraphKeys : public ::testing::TestWithParam<GraphKeyRow> {};
} // namespace

/** @brief Tests that a version 6 file that states a key of version 7 is refused, naming it. */
TEST_P(Small_TrainConfigGraphKeys, AVersionSixFileRefusesTheKey)
{
    SA_EXPECT_FAILURE(sharing_file(6, GetParam().member), StatusCode::InvalidDescription,
                      std::string("'") + GetParam().key + "'");
}

INSTANTIATE_TEST_SUITE_P(
    Keys, Small_TrainConfigGraphKeys,
    ::testing::Values(GraphKeyRow{"precision", R"(, "precision": "fp16")"},
                      GraphKeyRow{"fusion", R"(, "fusion": false)"},
                      GraphKeyRow{"rematerialise", R"(, "rematerialise": "off")"},
                      GraphKeyRow{"parameter_groups", R"(, "parameter_groups": [])"},
                      GraphKeyRow{"grad_accum_steps", R"(, "grad_accum_steps": 2)"},
                      GraphKeyRow{"ema", R"(, "ema": {})"},
                      GraphKeyRow{"averaged_weights", R"(, "averaged_weights": "a.sushi")"},
                      GraphKeyRow{"validation", R"(, "validation": {})"},
                      GraphKeyRow{"early_stopping", R"(, "early_stopping": {})"},
                      GraphKeyRow{"checkpoint_policy", R"(, "checkpoint_policy": {})"},
                      GraphKeyRow{"spike_guard", R"(, "spike_guard": {})"},
                      GraphKeyRow{"metric_sinks", R"(, "metric_sinks": [])"},
                      GraphKeyRow{"save_on_signal", R"(, "save_on_signal": false)"},
                      GraphKeyRow{"initialization", R"(, "initialization": {})"}),
    [](const ::testing::TestParamInfo<GraphKeyRow>& info) { return std::string(info.param.key); });

/** @brief Tests that a version 7 file carries "warmup" unread and reads its nominal batch. */
TEST(Small_TrainConfig, AWarmupIsCarriedAndANominalBatchSizeIsRead)
{
    std::string text(K_REQUIRED_MEMBERS);
    text.replace(text.find(R"("sushiai_train": 1)"), 18, R"("sushiai_train": 7)");

    SA_ASSERT_OK_AND_ASSIGN(
        const TrainSpec spec,
        parse_text(text + R"(, "warmup": {"epochs": 3}, "nominal_batch_size": 64})", "."));

    EXPECT_EQ(spec.warmup.kind(), Kind::Object);
    EXPECT_EQ(spec.nominal_batch_size, 64);
}

/** @brief Tests that a nominal batch size of 0 is refused. */
TEST(Small_TrainConfig, ANominalBatchSizeOfZeroIsRefused)
{
    std::string text(K_REQUIRED_MEMBERS);
    text.replace(text.find(R"("sushiai_train": 1)"), 18, R"("sushiai_train": 7)");

    SA_EXPECT_FAILURE(parse_text(text + R"(, "nominal_batch_size": 0})", "."),
                      StatusCode::InvalidDescription, "'nominal_batch_size'",
                      "must be positive");
}

/** @brief Tests that a version 7 file carries "initialization" unread. */
TEST(Small_TrainConfig, AnInitializationSectionIsCarriedUnread)
{
    std::string text(K_REQUIRED_MEMBERS);
    text.replace(text.find(R"("sushiai_train": 1)"), 18, R"("sushiai_train": 7)");

    SA_ASSERT_OK_AND_ASSIGN(
        const TrainSpec spec,
        parse_text(text + R"(, "initialization": {"family": "xavier"}})", "."));

    EXPECT_EQ(spec.initialization.kind(), Kind::Object);
}

/** @brief Tests that the fresh patterns are kept in the order the file states them. */
TEST(Small_TrainConfig, TheFreshWeightPatternsAreReadInOrder)
{
    SA_ASSERT_OK_AND_ASSIGN(
        const TrainSpec spec,
        parse_version_7(R"(, "weights": "a.sushi", "fresh_weights": ["*.cls_preds.*", "2.bias"])"));

    EXPECT_EQ(spec.fresh_weights, (std::vector<std::string>{"*.cls_preds.*", "2.bias"}));
}

/** @brief Tests that fresh patterns without weights, and an empty pattern, are refused. */
TEST(Small_TrainConfig, FreshWeightsWithoutWeightsOrEmptyPatternsAreRefused)
{
    SA_EXPECT_FAILURE(parse_version_7(R"(, "fresh_weights": ["2.*"])"),
                      StatusCode::InvalidDescription, "no 'weights'");
    SA_EXPECT_FAILURE(parse_version_7(R"(, "weights": "a.sushi", "fresh_weights": [""])"),
                      StatusCode::InvalidDescription, "empty pattern");
}

/** @brief Tests that a file before version 7 does not know the key. */
TEST(Small_TrainConfig, AnOlderFileRefusesFreshWeights)
{
    SA_EXPECT_FAILURE(parse_with(R"(, "weights": "a.sushi", "fresh_weights": ["2.*"])"),
                      StatusCode::InvalidDescription, "fresh_weights");
}
