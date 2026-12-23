/**************************************************************************/
/* test_classification_report.cpp                                         */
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
 * @file test_classification_report.cpp
 * @brief Tests the calibration that the report of a classifier prints and writes.
 * @author Mustafa Garip
 */

#include "classification_report.hpp"

#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <system_error>
#include <vector>

#include <gtest/gtest.h>

#include <SushiAI/config/model_config.hpp>
#include <SushiAI/config/train_config.hpp>
#include <SushiAI/config/value.hpp>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/io/checkpoint_annotations.hpp>
#include <SushiAI/scratch_files/scratch_directory.hpp>

#include "inference_program.hpp"
#include "training_program.hpp"

using namespace SushiAI;
// SaTest stays reachable inside a TEST_F body; see tests/applications/programs/README.md.
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief Holds a classifier of six features over the four classes of the rings data. */
    constexpr const char* K_MODEL = R"({
        "sushiai_model": 1, "input": { "features": 6 },
        "layers": [ { "type": "linear", "units": 8 }, { "type": "gelu" },
                    { "type": "linear", "units": 4 } ] })";

    /** @brief Holds the same classifier with its logits turned into shares. */
    constexpr const char* K_SOFTMAX_MODEL = R"({
        "sushiai_model": 1, "input": { "features": 6 },
        "layers": [ { "type": "linear", "units": 8 }, { "type": "gelu" },
                    { "type": "linear", "units": 4 }, { "type": "softmax" } ] })";

    /** @brief Holds the training file, its model and checkpoint in the folder of the file. */
    constexpr const char* K_TRAIN = R"({
        "sushiai_train": 1, "model": "model.json", "objective": { "type": "cross_entropy" },
        "data": { "type": "rings", "batch_size": 8, "batches": 2, "classes": 4, "seed": 11 },
        "optimizer": { "type": "adamw", "learning_rate": 3e-3 },
        "epochs": 2, "checkpoint": "trained.sushi" })";

    /** @brief Holds the data a report reads. */
    constexpr const char* K_DATA = R"({ "sushiai_data": 1,
        "data": { "type": "rings", "batch_size": 8, "batches": 2, "classes": 4, "seed": 12 } })";

    /** @brief Trains the classifier once per case and reports its checkpoint. */
    class Medium_ClassificationReport : public SaTest::EngineTest
    {
        protected:
            /** @brief Writes the files of the classifier and trains it. */
            void SetUp() override
            {
                SaTest::EngineTest::SetUp();
                std::filesystem::create_directories(folder.path());
                std::ofstream(folder.path() / "model.json") << K_MODEL;
                std::ofstream(folder.path() / "softmax.json") << K_SOFTMAX_MODEL;
                std::ofstream(folder.path() / "train.json") << K_TRAIN;

                testing::internal::CaptureStdout();
                const Status trained = train();
                testing::internal::GetCapturedStdout();
                ASSERT_TRUE(SaTest::status_is_ok(trained));
            }

            /** @brief Runs `sushiai train` over the training file of the folder. */
            Status train()
            {
                SA_TRY_ASSIGN(const Config::TrainSpec spec,
                              Config::load_train(folder.path() / "train.json"));
                SA_TRY(Apps::run_training_file("<test>", spec, backend()));
                return Status();
            }

            /** @brief Reports @p weights under @p model_file and returns what it printed. */
            std::string report(const char* model_file, const std::filesystem::path& weights,
                               const std::optional<std::filesystem::path>& calibrated,
                               Status& status,
                               const std::optional<Apps::AugmentedViews>& views = std::nullopt)
            {
                testing::internal::CaptureStdout();
                status = report_quietly(folder.path() / model_file, weights, calibrated, views);
                return testing::internal::GetCapturedStdout();
            }

            /** @brief Returns the status of the report alone. */
            Status report_quietly(const std::filesystem::path& model_path,
                                  const std::filesystem::path& weights,
                                  const std::optional<std::filesystem::path>& calibrated,
                                  const std::optional<Apps::AugmentedViews>& views)
            {
                SA_TRY_ASSIGN(const Config::ModelSpec model, Config::load_model(model_path));
                SA_TRY_ASSIGN(const Config::Value root, Config::parse_json(K_DATA, "<test>"));
                SA_TRY_ASSIGN(const Config::DataSpec data,
                              Config::parse_data(root, "<test>", {}));
                return Apps::run_inference_file(model_path, weights, model, data, backend(), {},
                                                Apps::Comparison::WithTruth, calibrated, {},
                                                views);
            }

            /** @brief Names the folder after the case, so two shards never share one. */
            const std::string folder_name =
                std::string("sushiai_classification_report_") +
                ::testing::UnitTest::GetInstance()->current_test_info()->name();

            /** @brief Holds the folder every file of a case lives in. */
            SaTest::ScratchDirectory folder{folder_name.c_str()};
    };
} // namespace

/** @brief Tests that --calibrate writes a temperature and a later report applies it. */
TEST_F(Medium_ClassificationReport, ACalibratedCopyCarriesItsTemperatureIntoTheNextReport)
{
    const std::filesystem::path trained = folder.path() / "trained.sushi";
    const std::filesystem::path calibrated = folder.path() / "calibrated.sushi";

    Status status;
    const std::string first = report("model.json", trained, calibrated, status);
    ASSERT_TRUE(SaTest::status_is_ok(status)) << first;
    EXPECT_NE(first.find("temperature 1.0000 (none stored)"), std::string::npos) << first;
    EXPECT_NE(first.find("(fitted on this data)"), std::string::npos) << first;

    SA_ASSERT_OK_AND_ASSIGN(const std::vector<IO::CheckpointAnnotation> written,
                            IO::read_checkpoint_annotations(calibrated));
    ASSERT_EQ(written.size(), 1u);
    EXPECT_EQ(written[0].name, IO::K_TEMPERATURE_ANNOTATION);
    EXPECT_GT(written[0].value, 0.0);

    const std::string second = report("model.json", calibrated, std::nullopt, status);
    ASSERT_TRUE(SaTest::status_is_ok(status)) << second;
    EXPECT_NE(second.find("(from the checkpoint)"), std::string::npos) << second;
}

/** @brief Tests that a model ending in softmax is reported without calibration and refuses it. */
TEST_F(Medium_ClassificationReport, AModelThatEndsInSoftmaxIsNotCalibrated)
{
    const std::filesystem::path trained = folder.path() / "trained.sushi";
    const std::filesystem::path calibrated = folder.path() / "calibrated.sushi";

    Status status;
    const std::string plain = report("softmax.json", trained, std::nullopt, status);
    ASSERT_TRUE(SaTest::status_is_ok(status)) << plain;
    EXPECT_EQ(plain.find("temperature"), std::string::npos) << plain;

    report("softmax.json", trained, calibrated, status);
    SA_EXPECT_FAILURE(status, StatusCode::InvalidDescription, "ends in softmax");
    EXPECT_FALSE(std::filesystem::exists(calibrated));
}

/** @brief Tests that views are refused for data that is not images, and with --calibrate. */
TEST_F(Medium_ClassificationReport, ViewsNeedImagesAndNoCalibration)
{
    const std::filesystem::path trained = folder.path() / "trained.sushi";
    const Apps::AugmentedViews views{{1.0f}};

    Status status;
    report("model.json", trained, folder.path() / "calibrated.sushi", status, views);
    SA_EXPECT_FAILURE(status, StatusCode::InvalidDescription, "--calibrate");

    report("model.json", trained, std::nullopt, status, views);
    SA_EXPECT_FAILURE(status, StatusCode::InvalidDescription, "--tta");
}
