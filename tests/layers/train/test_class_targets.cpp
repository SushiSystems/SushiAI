/**************************************************************************/
/* test_class_targets.cpp                                                 */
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
 * @file test_class_targets.cpp
 * @brief Tests the multi-label and quality targets of a classification loss.
 * @author Mustafa Garip
 */

#include <memory>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/allocation/allocation.hpp>
#include <SushiAI/data/roles.hpp>
#include <SushiAI/execution/host_execution_backend.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>
#include <SushiAI/train/class_targets.hpp>
#include <SushiAI/train/objective.hpp>

#include "class_loss_probe.hpp"

using namespace SushiAI;
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief Provides the host engine the batches and targets live on. */
    class Small_ClassTargets : public ::testing::Test
    {
        protected:
            /** @brief Returns a batch of [2, 2] float32 @p values under @p role. */
            Data::Batch batch_of(std::string_view role, const std::vector<double>& values)
            {
                Data::Batch batch;
                SA_EXPECT_OK(SaTest::add_target(backend, batch, role, Shape{2, 2},
                                                DType::Float32, values));
                return batch;
            }

            HostExecutionBackend backend;
    };
} // namespace

/** @brief Tests that multi-label targets copy 0 and 1 and score the mean F1 of the classes. */
TEST_F(Small_ClassTargets, MultiLabelTargetsCopyTheLabelsAndScoreMeanF1)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<const Train::ClassTargets> targets,
                            Train::make_multi_label_targets());
    const Data::Batch batch = batch_of(Data::K_ROLE_LABELS, {1.0, 0.0, 1.0, 1.0});
    SA_ASSERT_OK_AND_ASSIGN(SushiBLAS::Tensor rows,
                            allocate_tensor(backend.engine(), Shape{2, 2}));

    SA_EXPECT_OK(targets->fill(batch, Train::ObjectiveTarget(), rows));
    EXPECT_EQ(SaTest::read_tensor(rows), (std::vector<double>{1.0, 0.0, 1.0, 1.0}));

    Train::Metrics metrics;
    const std::vector<double> logits{2.0, -2.0, 2.0, 2.0};
    SA_EXPECT_OK(targets->measure(batch, Train::ObjectiveTarget(), logits, 2, Train::KeptRows(),
                                  metrics));

    ASSERT_EQ(metrics.all().size(), 1u);
    EXPECT_EQ(metrics.all()[0].name, "f1");
    EXPECT_EQ(metrics.all()[0].value, 1.0);
}

/** @brief Tests that quality targets require their role and refuse a quality over 1. */
TEST_F(Small_ClassTargets, QualityTargetsTakeQualitiesInTheUnitInterval)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<const Train::ClassTargets> targets,
                            Train::make_quality_targets());
    Train::ObjectiveLeaves leaves;
    targets->declare(leaves, Train::ObjectiveTarget(), 2);
    SA_ASSERT_OK_AND_ASSIGN(SushiBLAS::Tensor rows,
                            allocate_tensor(backend.engine(), Shape{2, 2}));

    SA_EXPECT_OK(targets->fill(batch_of(Data::K_ROLE_QUALITY_TARGETS, {0.0, 0.5, 1.0, 0.0}),
                               Train::ObjectiveTarget(), rows));
    EXPECT_EQ(leaves.required().front().role, Data::K_ROLE_QUALITY_TARGETS);
    EXPECT_EQ(SaTest::read_tensor(rows), (std::vector<double>{0.0, 0.5, 1.0, 0.0}));
    SA_EXPECT_FAILURE(targets->fill(batch_of(Data::K_ROLE_QUALITY_TARGETS, {0.0, 1.5, 0.0, 0.0}),
                                    Train::ObjectiveTarget(), rows),
                      StatusCode::Incompatible, "[0, 1]");
    EXPECT_TRUE(targets->metric_names().empty());
}
