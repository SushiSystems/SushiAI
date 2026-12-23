/**************************************************************************/
/* test_detection_validation_pass.cpp                                     */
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
 * @file test_detection_validation_pass.cpp
 * @brief Tests the validation pass of an anchor run: the mAP it reports and the data it refuses.
 * @author Mustafa Garip
 * @see tests/applications/programs/source/test_detection_validation_pass.md
 */

#include <memory>
#include <string>
#include <utility>

#include <gtest/gtest.h>

#include <SushiAI/config/train_config.hpp>
#include <SushiAI/config/value.hpp>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/scratch_files/scratch_file.hpp>
#include <SushiAI/train/metrics.hpp>

#include "prepared_run_harness.hpp"
#include "tiny_yolo_files.hpp"
#include "validation_pass.hpp"

using namespace SushiAI;

// SaTest stays reachable inside a TEST_F body; see tests/applications/programs/README.md.
namespace SaTest = SushiAI::Test;
namespace Prepared = SushiAI::Apps::PreparedTest;
namespace TinyYolo = SushiAI::Apps::TinyYoloTest;

namespace
{
    /** @brief Gives each case an engine on the shared test runtime. */
    class Medium_DetectionValidationPass : public SaTest::EngineTest {};

    /**
     * @brief Returns the tiny_yolo training file with a "validation" that reads the fixture in
     *        batches of @p batch_size.
     */
    Config::TrainSpec validated_spec(const std::filesystem::path& checkpoint, int batch_size)
    {
        std::string data = TinyYolo::data_block();
        const std::string stated = R"("batch_size": 2)";
        data.replace(data.find(stated), stated.size(),
                     R"("batch_size": )" + std::to_string(batch_size));

        std::string text = TinyYolo::training_text(checkpoint);
        const std::string version = R"("sushiai_train": 4)";
        text.replace(text.find(version), version.size(), R"("sushiai_train": 7)");
        text.insert(text.rfind('}'), R"(, "validation": {"data": )" + data + "}");

        const Config::Value root =
            SaTest::require_value(Config::parse_json(text, "<test>"));
        return SaTest::require_value(
            Config::parse_train(root, "<test>", TinyYolo::fixture_directory()));
    }

    /** @brief Builds the pass of @p validated over the setup of @p harness. */
    Result<std::unique_ptr<Apps::ValidationPass>> pass_of(Prepared::RunHarness& harness,
                                                          const Config::TrainSpec& validated,
                                                          ExecutionBackend& backend)
    {
        const Apps::ValidationForm* const form =
            harness.registries->runs.validation_of(validated.objective_type);
        return form->make(Apps::ValidationContext{*harness.registries, validated,
                                                  harness.model_spec, backend,
                                                  harness.build->setup(), nullptr});
    }
} // namespace

/** @brief Tests that a pass reports map50 and map50_95, the second no larger than the first. */
TEST_F(Medium_DetectionValidationPass, APassReportsMapAtHalfAndOverTheThresholds)
{
    const SaTest::ScratchFile checkpoint("sushiai_detection_validation_map.sushi");
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Prepared::RunHarness> harness,
                            Prepared::make_run_harness(backend(), checkpoint.path()));
    const Config::TrainSpec validated = validated_spec(checkpoint.path(), 2);
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Apps::ValidationPass> pass,
                            pass_of(*harness, validated, backend()));

    SA_ASSERT_OK_AND_ASSIGN(const Train::Metrics measured, pass->run());

    ASSERT_EQ(measured.all().size(), 2u);
    EXPECT_EQ(measured.all()[0].name, "map50");
    EXPECT_EQ(measured.all()[1].name, "map50_95");
    EXPECT_GE(measured.all()[1].value, 0.0);
    EXPECT_LE(measured.all()[1].value, measured.all()[0].value);
    EXPECT_LE(measured.all()[0].value, 1.0);
}

/** @brief Tests that data of another batch size than the training's is refused. */
TEST_F(Medium_DetectionValidationPass, DataOfAnotherBatchSizeIsRefused)
{
    const SaTest::ScratchFile checkpoint("sushiai_detection_validation_batch.sushi");
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Prepared::RunHarness> harness,
                            Prepared::make_run_harness(backend(), checkpoint.path()));
    const Config::TrainSpec validated = validated_spec(checkpoint.path(), 4);

    SA_EXPECT_FAILURE(pass_of(*harness, validated, backend()), StatusCode::Incompatible,
                      "a batch of 4", "training data reads 2");
}

/** @brief Tests that a training run prints the mAP of the epoch its validation is due at. */
TEST_F(Medium_DetectionValidationPass, ATrainingRunPrintsTheMapOfItsValidation)
{
    const SaTest::ScratchFile checkpoint("sushiai_detection_validation_run.sushi");
    const Config::TrainSpec validated = validated_spec(checkpoint.path(), 2);

    testing::internal::CaptureStdout();
    const auto outcome = Apps::run_training_file("<test>", validated, backend());
    const std::string printed = testing::internal::GetCapturedStdout();

    ASSERT_TRUE(outcome.has_value()) << outcome.status().message() << printed;
    EXPECT_NE(printed.find("epoch   1 validation   map50 "), std::string::npos) << printed;
}
