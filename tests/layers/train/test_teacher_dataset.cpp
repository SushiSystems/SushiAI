/**************************************************************************/
/* test_teacher_dataset.cpp                                               */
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
 * @file test_teacher_dataset.cpp
 * @brief Tests the roles a teacher dataset adds, what the teacher reads and what it refuses.
 * @author Mustafa Garip
 */

#include <memory>
#include <string>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/execution/host_execution_backend.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/data/materialised_dataset.hpp>
#include <SushiAI/data/roles.hpp>
#include <SushiAI/train/teacher_dataset.hpp>

#include "recording_teacher.hpp"

using namespace SushiAI;
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief Returns one batch of inputs {1, 2, 3, 4} holding @p roles of 2 floats each. */
    std::unique_ptr<Data::Dataset> held(SushiBLAS::Engine& engine,
                                        const std::vector<std::string>& roles)
    {
        const Data::InputDescription input{Shape{2}, DType::Float32};
        std::vector<Data::TargetDescription> targets;
        for (const std::string& role : roles)
            targets.push_back(Data::TargetDescription{role, Shape{2}, DType::Float32, 0});

        std::vector<Data::Batch> batches;
        batches.push_back(SaTest::require_value(Data::allocate_batch(engine, 2, input, targets)));
        float* const values = batches[0].inputs.data_as<float>();
        for (int i = 0; i < 4; ++i)
            values[i] = static_cast<float>(i + 1);
        for (Data::BatchTarget& target : batches[0].targets)
        {
            float* const view = target.values.data_as<float>();
            for (int i = 0; i < 4; ++i)
                view[i] = 10.0f;
        }

        return std::make_unique<Data::MaterialisedDataset>(std::move(batches), 2, input, targets,
                                                           "held");
    }

    /** @brief Returns a teacher dataset over held() of @p roles. */
    Result<std::unique_ptr<Train::TeacherDataset>> taught(SushiBLAS::Engine& engine,
                                                          const std::vector<std::string>& roles)
    {
        return Train::TeacherDataset::make(engine, held(engine, roles),
                                           std::make_shared<SaTest::RecordingTeacher>());
    }
} // namespace

/** @brief Tests that a batch holds what the teacher computed from the inputs. */
TEST(Small_TeacherDataset, ABatchHoldsTheTeachersRole)
{
    HostExecutionBackend backend;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Train::TeacherDataset> dataset,
                            taught(backend.engine(), {}));
    Data::Batch batch;

    SA_EXPECT_OK(dataset->read(0, batch));

    ASSERT_NE(Data::find_target(dataset->targets(), "teacher_logits"), nullptr);
    const Data::BatchTarget* const role = Data::find_target(batch.targets, "teacher_logits");
    ASSERT_NE(role, nullptr);
    EXPECT_EQ(role->values.data_as<float>()[3], 8.0f);
}

/** @brief Tests that the teacher reads "teacher_inputs" and the role is not published. */
TEST(Small_TeacherDataset, TheTeacherReadsItsOwnView)
{
    HostExecutionBackend backend;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Train::TeacherDataset> dataset,
                            taught(backend.engine(),
                                   {std::string(Data::K_ROLE_TEACHER_INPUTS)}));
    Data::Batch batch;

    SA_EXPECT_OK(dataset->read(0, batch));

    EXPECT_EQ(Data::find_target(dataset->targets(), Data::K_ROLE_TEACHER_INPUTS), nullptr);
    const Data::BatchTarget* const role = Data::find_target(batch.targets, "teacher_logits");
    ASSERT_NE(role, nullptr);
    EXPECT_EQ(role->values.data_as<float>()[0], 20.0f);
}

/** @brief Tests that a second read writes into the tensor of the first. */
TEST(Small_TeacherDataset, ASecondReadReusesTheTeachersTensor)
{
    HostExecutionBackend backend;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Train::TeacherDataset> dataset,
                            taught(backend.engine(), {}));
    Data::Batch batch;
    SA_EXPECT_OK(dataset->read(0, batch));
    const float* const first =
        Data::find_target(batch.targets, "teacher_logits")->values.data_as<float>();

    SA_EXPECT_OK(dataset->read(0, batch));

    EXPECT_EQ(Data::find_target(batch.targets, "teacher_logits")->values.data_as<float>(),
              first);
    EXPECT_EQ(batch.targets.size(), 1u);
}

/** @brief Tests that a role the data already publishes is refused. */
TEST(Small_TeacherDataset, ARoleTheDataPublishesIsRefused)
{
    HostExecutionBackend backend;

    SA_EXPECT_FAILURE(taught(backend.engine(), {"teacher_logits"}).status(),
                      StatusCode::InvalidDescription, "teacher_logits");
}
