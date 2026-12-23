/**************************************************************************/
/* test_dataset_audit.cpp                                                 */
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
 * @file test_dataset_audit.cpp
 * @brief Tests that an audit names each fault of a dataset's values and of its files' digests.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/data/batch_allocator.hpp>
#include <SushiAI/data/dataset_audit.hpp>
#include <SushiAI/data/materialised_dataset.hpp>
#include <SushiAI/data/roles.hpp>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>

using namespace SushiAI;
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief Holds the samples of the one batch of every case. */
    constexpr int64_t K_ROWS = 4;

    /** @brief Holds the values of one sample, which the audit reads as channels. */
    constexpr int64_t K_CHANNELS = 2;

    /** @brief Row r holds r and 10 r. */
    const std::vector<float> K_RAMP{0.0f, 0.0f, 1.0f, 10.0f, 2.0f, 20.0f, 3.0f, 30.0f};

    constexpr double K_TOLERANCE = 1e-9;

    /** @brief Provides the engine the batch is allocated on, and builds the dataset. */
    class Medium_DatasetAudit : public SaTest::EngineTest
    {
        protected:
            /**
             * @brief Returns a dataset of one batch holding @p inputs and @p labels, which
             *        span @p classes classes.
             */
            Result<std::unique_ptr<Data::MaterialisedDataset>> dataset_of(
                const std::vector<float>& inputs, const std::vector<std::int32_t>& labels,
                int64_t classes)
            {
                return dataset_with(inputs, labels,
                                    Data::TargetDescription{std::string(Data::K_ROLE_LABELS),
                                                            Shape{}, DType::Int32, classes});
            }

            /**
             * @brief Returns a dataset of one batch holding @p inputs and @p indices of
             *        @p target, beside the "valid" flags of @p flags when it has any.
             */
            Result<std::unique_ptr<Data::MaterialisedDataset>> dataset_with(
                const std::vector<float>& inputs, const std::vector<std::int32_t>& indices,
                const Data::TargetDescription& target, const std::vector<float>& flags = {})
            {
                const Data::InputDescription input{Shape{K_CHANNELS}, DType::Float32};
                std::vector<Data::TargetDescription> targets{target};
                if (!flags.empty())
                    targets.push_back(Data::TargetDescription{
                        std::string(Data::K_ROLE_VALID), Shape{}, DType::Float32});

                SA_TRY_ASSIGN(Data::Batch batch,
                              Data::allocate_batch(*engine, K_ROWS, input, targets));
                std::copy(inputs.begin(), inputs.end(), batch.inputs.data_as<float>());
                std::copy(indices.begin(), indices.end(),
                          batch.targets[0].values.data_as<std::int32_t>());
                if (!flags.empty())
                    std::copy(flags.begin(), flags.end(),
                              batch.targets[1].values.data_as<float>());

                std::vector<Data::Batch> batches;
                batches.push_back(std::move(batch));
                return std::make_unique<Data::MaterialisedDataset>(
                    std::move(batches), K_ROWS, input, targets, "audited");
            }
    };
} // namespace

/** @brief Tests that the statistics are the mean and deviation along the last axis. */
TEST_F(Medium_DatasetAudit, TheChannelStatisticsAreThoseOfTheLastAxis)
{
    SA_ASSERT_OK_AND_ASSIGN(const auto dataset, dataset_of(K_RAMP, {0, 1, 0, 1}, 2));

    SA_ASSERT_OK_AND_ASSIGN(const Data::DatasetAudit audit, Data::audit_dataset(*dataset));

    ASSERT_EQ(audit.channel_mean.size(), 2u);
    EXPECT_NEAR(audit.channel_mean[0], 1.5, K_TOLERANCE);
    EXPECT_NEAR(audit.channel_mean[1], 15.0, K_TOLERANCE);
    EXPECT_NEAR(audit.channel_deviation[0], 1.1180339887498949, K_TOLERANCE);
    EXPECT_NEAR(audit.channel_deviation[1], 11.180339887498949, K_TOLERANCE);
    EXPECT_TRUE(audit.faults.empty());
}

/** @brief Tests that a class no sample has is reported as skew, with the counts beside it. */
TEST_F(Medium_DatasetAudit, AClassThatNeverOccursIsSkew)
{
    SA_ASSERT_OK_AND_ASSIGN(const auto dataset, dataset_of(K_RAMP, {0, 1, 0, 1}, 3));

    SA_ASSERT_OK_AND_ASSIGN(const Data::DatasetAudit audit, Data::audit_dataset(*dataset));

    ASSERT_EQ(audit.classes.size(), 1u);
    EXPECT_EQ(audit.classes[0].counts, (std::vector<std::uint64_t>{2, 2, 0}));
    ASSERT_EQ(audit.faults.size(), 1u);
    EXPECT_EQ(audit.faults[0].kind, Data::AuditFaultKind::ClassSkew);
    EXPECT_EQ(audit.faults[0].detail, "class 2 never occurs");
}

/** @brief Tests that a label no class has is a fault of its batch. */
TEST_F(Medium_DatasetAudit, ALabelOutsideTheClassesIsAFault)
{
    SA_ASSERT_OK_AND_ASSIGN(const auto dataset, dataset_of(K_RAMP, {0, 1, 0, 5}, 2));

    SA_ASSERT_OK_AND_ASSIGN(const Data::DatasetAudit audit, Data::audit_dataset(*dataset));

    ASSERT_EQ(audit.faults.size(), 1u);
    EXPECT_EQ(audit.faults[0].kind, Data::AuditFaultKind::ClassOutOfRange);
    EXPECT_EQ(audit.faults[0].subject, "batch 0");
}

/** @brief Tests that a target that is not counted is range-checked and not counted. */
TEST_F(Medium_DatasetAudit, ATargetThatIsNotCountedIsOnlyRangeChecked)
{
    Data::TargetDescription tokens{std::string(Data::K_ROLE_LABELS), Shape{}, DType::Int32, 2};
    tokens.is_counted = false;
    SA_ASSERT_OK_AND_ASSIGN(const auto dataset, dataset_with(K_RAMP, {0, 1, 0, 5}, tokens));

    SA_ASSERT_OK_AND_ASSIGN(const Data::DatasetAudit audit, Data::audit_dataset(*dataset));

    EXPECT_TRUE(audit.classes.empty());
    ASSERT_EQ(audit.faults.size(), 1u);
    EXPECT_EQ(audit.faults[0].kind, Data::AuditFaultKind::ClassOutOfRange);
}

/** @brief Tests that a slot the valid role marks unused is neither checked nor counted. */
TEST_F(Medium_DatasetAudit, ASlotMarkedUnusedIsLeftOut)
{
    Data::TargetDescription objects{std::string(Data::K_ROLE_CLASSES), Shape{}, DType::Int32, 2};
    objects.valid_role = std::string(Data::K_ROLE_VALID);
    SA_ASSERT_OK_AND_ASSIGN(const auto dataset,
                            dataset_with(K_RAMP, {0, 1, 5, 5}, objects, {1.0f, 1.0f, 0.0f, 0.0f}));

    SA_ASSERT_OK_AND_ASSIGN(const Data::DatasetAudit audit, Data::audit_dataset(*dataset));

    ASSERT_EQ(audit.classes.size(), 1u);
    EXPECT_EQ(audit.classes[0].counts, (std::vector<std::uint64_t>{1, 1}));
    EXPECT_TRUE(audit.faults.empty());
}

/** @brief Tests that a value that is not finite is a fault and takes no part in the mean. */
TEST_F(Medium_DatasetAudit, ANonFiniteInputIsAFaultLeftOutOfTheMean)
{
    std::vector<float> inputs = K_RAMP;
    inputs[0] = std::numeric_limits<float>::quiet_NaN();
    SA_ASSERT_OK_AND_ASSIGN(const auto dataset, dataset_of(inputs, {0, 1, 0, 1}, 2));

    SA_ASSERT_OK_AND_ASSIGN(const Data::DatasetAudit audit, Data::audit_dataset(*dataset));

    ASSERT_EQ(audit.faults.size(), 1u);
    EXPECT_EQ(audit.faults[0].kind, Data::AuditFaultKind::NonFiniteInput);
    EXPECT_NEAR(audit.channel_mean[0], 2.0, K_TOLERANCE);
}

/** @brief Tests that a file of one split with the bytes of a file of the other is named. */
TEST(Small_SharedFiles, AFileOfTheSameBytesInTheOtherSplitIsNamed)
{
    const std::vector<Data::FileDigest> training{{"train/a.png", 11, 40}, {"train/b.png", 12, 50}};
    const std::vector<Data::FileDigest> held_out{{"val/c.png", 12, 50}, {"val/d.png", 12, 51}};

    SA_ASSERT_OK_AND_ASSIGN(const std::vector<Data::AuditFault> faults,
                            Data::find_shared_files(training, held_out));

    ASSERT_EQ(faults.size(), 1u);
    EXPECT_EQ(faults[0].kind, Data::AuditFaultKind::SharedBetweenSplits);
    EXPECT_EQ(faults[0].subject, "val/c.png");
    EXPECT_EQ(faults[0].detail, "holds the bytes of 'train/b.png'");
}
