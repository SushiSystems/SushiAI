/**************************************************************************/
/* test_training_replica_model.cpp                                        */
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
 * @file test_training_replica_model.cpp
 * @brief Tests TrainingReplicaModel and the files every replica is built from.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/config/train_config.hpp>
#include <SushiAI/config/value.hpp>
#include <SushiAI/data/dataset.hpp>
#include <SushiAI/data/dataset_registry.hpp>
#include <SushiAI/data/epoch.hpp>
#include <SushiAI/distribution/replica_draws.hpp>
#include <SushiAI/distribution/replica_model.hpp>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/scratch_files/scratch_file.hpp>
#include <support/test_names.hpp>

#include "cluster_test_files.hpp"
#include "registries.hpp"
#include "training_replica_model.hpp"

namespace
{
    using SushiAI::Test::require_value;
    using namespace SushiAI;
    using namespace SushiAI::Apps::ClusterTest;

    /** @brief Gives each case an engine on the shared test runtime. */
    class Medium_TrainingReplicaModel : public Test::EngineTest
    {
        protected:
            /** @brief Returns the files of @p files as a replica source. */
            static std::shared_ptr<const Apps::ReplicaSource> source_of(
                const ClusterTestFiles& files)
            {
                return Apps::ReplicaSource::load(files.spec).value();
            }

            /** @brief Returns the model of replica 1 over two rows, built from @p source. */
            std::unique_ptr<Distribution::ReplicaModel> model_of(
                const std::shared_ptr<const Apps::ReplicaSource>& source)
            {
                const Distribution::ReplicaDraws draws{K_SEED, 1, 0};
                return Apps::TrainingReplicaModel::make(source, backend(), draws, 2).value();
            }
    };

    /** @brief Returns the rows @p first and @p count of batch 0 of epoch 0. */
    Distribution::ReplicaRows rows_at(std::uint64_t first, std::uint64_t count)
    {
        Distribution::ReplicaRows rows;
        rows.rows.first = first;
        rows.rows.count = count;
        return rows;
    }
} // namespace

/** @brief Tests that an architecture file that cannot be opened is refused by name. */
TEST_F(Medium_TrainingReplicaModel, ASourceWithoutItsModelFileIsRefused)
{
    const ClusterTestFiles files("sushiai_replica_model_missing.json");
    Config::TrainSpec spec = files.spec;
    spec.model_path = spec.model_path.parent_path() / "sushiai_replica_model_absent.json";

    SA_EXPECT_FAILURE(Apps::ReplicaSource::load(spec).status(), StatusCode::FileNotFound);
}

/** @brief Tests that the model a source builds reports the fingerprint of that source. */
TEST_F(Medium_TrainingReplicaModel, AModelReportsTheFingerprintOfItsSource)
{
    const ClusterTestFiles files("sushiai_replica_model_fingerprint.json");
    const std::shared_ptr<const Apps::ReplicaSource> source = source_of(files);

    EXPECT_EQ(model_of(source)->fingerprint(), source->fingerprint);
}

namespace
{
    /** @brief Parses @p text as a training file beside the architecture file of @p files. */
    Config::TrainSpec read_spec(const ClusterTestFiles& files, const std::string& text)
    {
        return require_value(Config::parse_train(require_value(Config::parse_json(text, "<test>")),
                                                 "<test>",
                                   files.model_file.path().parent_path()));
    }

    /** @brief Returns @p text with its one @p from replaced by @p to. */
    std::string replaced(std::string text, const std::string& from, const std::string& to)
    {
        const std::size_t at = text.find(from);
        EXPECT_NE(at, std::string::npos) << from;
        if (at != std::string::npos)
            text.replace(at, from.size(), to);
        return text;
    }

    /** @brief Returns the fingerprint of the source load() builds from @p spec. */
    std::uint64_t fingerprint_of(const Config::TrainSpec& spec)
    {
        return Apps::ReplicaSource::load(spec).value()->fingerprint;
    }

    /** @brief Returns the fingerprint of the source load() builds from the file @p text states. */
    std::uint64_t fingerprint_by_load(const ClusterTestFiles& files, const std::string& text)
    {
        return fingerprint_of(read_spec(files, text));
    }

    /** @brief Returns the fingerprint of the source make() builds from the file @p text states. */
    std::uint64_t fingerprint_by_make(const ClusterTestFiles& files, const std::string& text)
    {
        std::ifstream architecture(files.model_file.path(), std::ios::binary);
        const std::string bytes((std::istreambuf_iterator<char>(architecture)),
                                std::istreambuf_iterator<char>());
        return Apps::ReplicaSource::make(Apps::compose_registries().value(), read_spec(files, text),
                                         files.model_spec, bytes)
            .value()
            ->fingerprint;
    }

    /** @brief Holds a way to build a source from the files and what it is called. */
    struct EntryCase
    {
        /** @brief Names the case. */
        const char* name;

        /** @brief Builds the source from the files and returns its fingerprint. */
        std::uint64_t (*fingerprint)(const ClusterTestFiles&, const std::string&);
    };

    /** @brief Holds a change to the training file or the architecture file. */
    struct ChangeCase
    {
        /** @brief Names the case. */
        const char* name;

        /** @brief The text of the training file that is replaced. */
        const char* from;

        /** @brief The text that takes its place. */
        const char* to;

        /** @brief The text appended to the architecture file. */
        const char* model_suffix;
    };

    /** @brief Runs the rows of the entry points that build a source. */
    class Medium_ReplicaFingerprintEntry : public ::testing::TestWithParam<EntryCase> {};

    /** @brief Runs the rows of the changes that move the fingerprint. */
    class Medium_ReplicaFingerprintChanged : public ::testing::TestWithParam<ChangeCase> {};

    /** @brief Runs the rows of the changes that leave the fingerprint alone. */
    class Medium_ReplicaFingerprintUnchanged : public ::testing::TestWithParam<ChangeCase> {};

    /** @brief Applies @p change to the files: the text it replaces, and the suffix it appends. */
    std::string changed_text(const ClusterTestFiles& files, const std::string& text,
                             const ChangeCase& change)
    {
        std::ofstream(files.model_file.path(), std::ios::app) << change.model_suffix;
        return replaced(text, change.from, change.to);
    }

} // namespace

/** @brief Tests that two reads of the same files give one fingerprint through each entry point. */
TEST_P(Medium_ReplicaFingerprintEntry, TwoReadsOfTheSameFilesGiveOneFingerprint)
{
    const ClusterTestFiles files("sushiai_replica_model_two_reads.json");
    const std::string text = training_file(files.model_file.path());

    EXPECT_EQ(GetParam().fingerprint(files, text), GetParam().fingerprint(files, text));
}

INSTANTIATE_TEST_SUITE_P(Rows, Medium_ReplicaFingerprintEntry,
                         ::testing::Values(EntryCase{"ThroughLoad", &fingerprint_by_load},
                                           EntryCase{"ThroughMake", &fingerprint_by_make}),
                         [](const ::testing::TestParamInfo<EntryCase>& info)
                         {
                             return ::SushiAI::Test::parameter_name(info.param.name);
                         });

/** @brief Tests that each part a replica's result depends on changes the fingerprint. */
TEST_P(Medium_ReplicaFingerprintChanged, AChangedPartChangesTheFingerprint)
{
    const ClusterTestFiles files("sushiai_replica_model_changed.json");
    const std::string text = training_file(files.model_file.path());
    const std::uint64_t master = fingerprint_of(read_spec(files, text));

    const Config::TrainSpec worker = read_spec(files, changed_text(files, text, GetParam()));

    EXPECT_NE(fingerprint_of(worker), master);
}

INSTANTIATE_TEST_SUITE_P(
    Rows, Medium_ReplicaFingerprintChanged,
    ::testing::Values(
        ChangeCase{"TheRunSeed", R"("seed": 7,)", R"("seed": 8,)", ""},
        ChangeCase{"TheDataSeed", R"("seed": 3735928559)", R"("seed": 3735928558)", ""},
        ChangeCase{"TheBatchCount", R"("batches": 1,)", R"("batches": 2,)", ""},
        ChangeCase{"TheObjective", R"({"type": "cross_entropy"})",
                   R"({"type": "cross_entropy", "smoothing": 0.1})", ""},
        ChangeCase{"TheMicroBatch", R"("worker": "worker", "rows": 2, "micro_batch": 2)",
                   R"("worker": "worker", "rows": 2, "micro_batch": 1)", ""},
        ChangeCase{"TheArchitectureFile", "", "", " "}),
    [](const ::testing::TestParamInfo<ChangeCase>& info)
    {
        return ::SushiAI::Test::parameter_name(info.param.name);
    });

/** @brief Tests that what only the master reads, or where output goes, is left out. */
TEST_P(Medium_ReplicaFingerprintUnchanged, AnUnrelatedPartLeavesTheFingerprintAlone)
{
    const ClusterTestFiles files("sushiai_replica_model_unchanged.json");
    const std::string text = training_file(files.model_file.path());
    const std::uint64_t master = fingerprint_of(read_spec(files, text));

    const Config::TrainSpec worker = read_spec(files, changed_text(files, text, GetParam()));

    EXPECT_EQ(fingerprint_of(worker), master);
}

INSTANTIATE_TEST_SUITE_P(
    Rows, Medium_ReplicaFingerprintUnchanged,
    ::testing::Values(
        ChangeCase{"TheOptimizerRate", R"("learning_rate": 0.003)", R"("learning_rate": 0.004)",
                   ""},
        ChangeCase{"TheEpochsAndTheCheckpointPath", R"("epochs": 1,)",
                   R"("epochs": 3, "checkpoint": "elsewhere.sushi",)", ""}),
    [](const ::testing::TestParamInfo<ChangeCase>& info)
    {
        return ::SushiAI::Test::parameter_name(info.param.name);
    });

namespace
{
    /** @brief Returns the replica "worker" of the shared training file with @p if_absent. */
    std::string worker_replica(const std::string& name, const std::string& if_absent)
    {
        return R"("worker": ")" + name + R"(", "rows": 2, "micro_batch": 2, "if_absent": ")" +
               if_absent + R"(")";
    }
} // namespace

namespace
{
    /** @brief Returns the fingerprint make() gives the training file @p text, in memory. */
    std::uint64_t fingerprint_in_memory(const std::string& text)
    {
        const Config::TrainSpec spec = require_value(Config::parse_train(
            require_value(Config::parse_json(text, "<test>")), "<test>",
            std::filesystem::path(".")));
        return Apps::ReplicaSource::make(Apps::compose_registries().value(), spec,
                                         ClusterTestSpec().model_spec, "architecture")
            .value()
            ->fingerprint;
    }
} // namespace

/** @brief Tests that a replica's "if_absent" leaves the fingerprint alone. */
TEST(Small_ReplicaSource, TheIfAbsentOfAReplicaLeavesTheFingerprintAlone)
{
    const std::string text = replaced(training_file("model.json"), R"("sushiai_train": 2,)",
                                      R"("sushiai_train": 3, "deterministic": false,)");

    EXPECT_EQ(fingerprint_in_memory(replaced(text, worker_replica("master", "fail"),
                                             worker_replica("master", "local"))),
              fingerprint_in_memory(text));
}

/** @brief Tests that rows inside their batch, of the traced count, are fed. */
TEST_F(Medium_TrainingReplicaModel, FeedsRowsOfItsBatch)
{
    const ClusterTestFiles files("sushiai_replica_model_feed.json");
    const std::unique_ptr<Distribution::ReplicaModel> model = model_of(source_of(files));

    SA_EXPECT_OK(model->feed(rows_at(2, 2)));
}

/** @brief Tests that rows of another count than the traced one are refused. */
TEST(Small_ReplicaRows, RefusesRowsOfAnotherCount)
{
    SA_EXPECT_FAILURE(Apps::check_replica_rows(rows_at(0, 3), 2, 4, 1),
                      StatusCode::InvalidDescription);
}

/** @brief Tests that rows that run past the end of their batch are refused. */
TEST(Small_ReplicaRows, RefusesRowsOutsideTheirBatch)
{
    SA_EXPECT_FAILURE(Apps::check_replica_rows(rows_at(3, 2), 2, 4, 1),
                      StatusCode::InvalidDescription);
}

/** @brief Tests that rows of the traced count inside their batch are accepted. */
TEST(Small_ReplicaRows, AcceptsRowsOfTheTracedCountInsideTheirBatch)
{
    SA_EXPECT_OK(Apps::check_replica_rows(rows_at(2, 2), 2, 4, 1));
}

namespace
{
    /** @brief Holds the run length the last RunLengthRecorder was told. */
    std::int64_t recorded_run_length = 0;

    /** @brief Forwards a dataset and records the run length it is told. */
    class RunLengthRecorder final : public Data::Dataset, public Data::EpochAware
    {
        public:
            /** @brief Wraps @p inner. */
            explicit RunLengthRecorder(std::unique_ptr<Data::Dataset> inner) noexcept
                : inner_(std::move(inner))
            {

            }

            std::int64_t batch_size() const noexcept override
            {
                return inner_->batch_size();
            }

            Shape sample_shape() const override
            {
                return inner_->sample_shape();
            }

            DType sample_dtype() const noexcept override
            {
                return inner_->sample_dtype();
            }

            const std::vector<Data::TargetDescription>& targets() const noexcept override
            {
                return inner_->targets();
            }

            std::size_t batch_count() const noexcept override
            {
                return inner_->batch_count();
            }

            Status read(std::size_t index, Data::Batch& batch) const override
            {
                return inner_->read(index, batch);
            }

            Status read_rows(std::size_t index, Data::RowRange rows,
                             Data::Batch& batch) const override
            {
                return inner_->read_rows(index, rows, batch);
            }

            std::string_view name() const noexcept override
            {
                return inner_->name();
            }

            void begin_epoch(std::int64_t epoch) const noexcept override
            {
                Data::begin_epoch(*inner_, epoch);
            }

            void begin_run(std::int64_t epochs) const noexcept override
            {
                recorded_run_length = epochs;
                Data::begin_run(*inner_, epochs);
            }

        private:
            /** @brief Holds the dataset the calls go to. */
            std::unique_ptr<Data::Dataset> inner_;
    };

    /** @brief Builds the rings dataset behind a recorder. */
    Result<std::unique_ptr<Data::Dataset>> make_recorded_rings(SushiBLAS::Engine& engine,
                                                               const Config::Value& attributes,
                                                               std::string_view context)
    {
        SA_TRY_ASSIGN(std::unique_ptr<Data::Dataset> rings,
                      Data::make_rings(engine, attributes, context));
        return Result<std::unique_ptr<Data::Dataset>>(
            std::unique_ptr<Data::Dataset>(new RunLengthRecorder(std::move(rings))));
    }
} // namespace

/** @brief Tests that a replica tells its data the run length its rows name. */
TEST_F(Medium_TrainingReplicaModel, AReplicaTellsItsDataTheRunLengthOfItsRows)
{
    ClusterTestSpec files;
    files.spec.data.type = "recorded_rings";
    Apps::Registries registries = require_value(Apps::compose_registries());
    SA_EXPECT_OK(registries.datasets.add(
        Data::DatasetEntry{"recorded_rings", &make_recorded_rings}));
    const std::shared_ptr<const Apps::ReplicaSource> source = require_value(
        Apps::ReplicaSource::make(std::move(registries), files.spec, files.model_spec,
                                  "architecture"));
    Distribution::ReplicaRows rows = rows_at(2, 2);
    rows.run_epochs = 9;

    SA_EXPECT_OK(model_of(source)->feed(rows));

    EXPECT_EQ(recorded_run_length, 9);
}
