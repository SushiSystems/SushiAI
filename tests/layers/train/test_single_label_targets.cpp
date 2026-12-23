/**************************************************************************/
/* test_single_label_targets.cpp                                          */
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
 * @file test_single_label_targets.cpp
 * @brief Tests the roles, the rows and the accuracy of SingleLabelTargets.
 * @author Mustafa Garip
 */

#include <string>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/allocation/allocation.hpp>
#include <SushiAI/data/roles.hpp>
#include <SushiAI/execution/host_execution_backend.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>
#include <SushiAI/train/objective.hpp>
#include <SushiAI/train/single_label_targets.hpp>

#include "class_loss_probe.hpp"

using namespace SushiAI;
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief Provides the host engine the batches and targets live on. */
    class Small_SingleLabelTargets : public ::testing::Test
    {
        protected:
            /** @brief Returns a batch of the int32 labels @p labels. */
            Data::Batch batch_of(const std::vector<double>& labels)
            {
                Data::Batch batch;
                SA_EXPECT_OK(SaTest::add_target(
                    backend, batch, Data::K_ROLE_LABELS,
                    Shape{static_cast<std::int64_t>(labels.size())}, DType::Int32, labels));
                return batch;
            }

            HostExecutionBackend backend;
            Train::SingleLabelTargets targets;
    };
} // namespace

/** @brief Tests that the labels are required and the soft labels accepted. */
TEST_F(Small_SingleLabelTargets, DeclaresTheLabelsAndAcceptsSoftLabels)
{
    Train::ObjectiveLeaves leaves;

    targets.declare(leaves, Train::ObjectiveTarget(), 3);

    ASSERT_EQ(leaves.required().size(), 1u);
    EXPECT_EQ(leaves.required().front().role, Data::K_ROLE_LABELS);
    EXPECT_EQ(leaves.required().front().classes, 3);
    EXPECT_TRUE(leaves.accepts(Data::K_ROLE_SOFT_LABELS));
}

/** @brief Tests that a batch of soft labels replaces the one-hot rows. */
TEST_F(Small_SingleLabelTargets, SoftLabelsReplaceTheOneHotRows)
{
    Data::Batch batch = batch_of({1.0, 0.0});
    SA_ASSERT_OK_AND_ASSIGN(SushiBLAS::Tensor rows,
                            allocate_tensor(backend.engine(), Shape{2, 2}));

    SA_EXPECT_OK(targets.fill(batch, Train::ObjectiveTarget(), rows));
    EXPECT_EQ(SaTest::read_tensor(rows), (std::vector<double>{0.0, 1.0, 1.0, 0.0}));

    SA_EXPECT_OK(SaTest::add_target(backend, batch, Data::K_ROLE_SOFT_LABELS, Shape{2, 2},
                                    DType::Float32, {0.25, 0.75, 0.5, 0.5}));
    SA_EXPECT_OK(targets.fill(batch, Train::ObjectiveTarget(), rows));
    EXPECT_EQ(SaTest::read_tensor(rows), (std::vector<double>{0.25, 0.75, 0.5, 0.5}));
}

/** @brief Tests that accuracy counts the kept rows whose largest logit is the label. */
TEST_F(Small_SingleLabelTargets, AccuracyCountsTheKeptRows)
{
    const Data::Batch batch = batch_of({1.0, 0.0, 1.0});
    const std::vector<double> logits{0.0, 1.0, 0.0, 1.0, 1.0, 0.0};
    Train::Metrics metrics;

    SA_EXPECT_OK(targets.measure(batch, Train::ObjectiveTarget(), logits, 2,
                                 Train::KeptRows(), metrics));

    ASSERT_EQ(metrics.all().size(), 1u);
    EXPECT_EQ(metrics.all()[0].name, "accuracy");
    EXPECT_EQ(metrics.all()[0].value, 1.0 / 3.0);
}
