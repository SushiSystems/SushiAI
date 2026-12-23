/**************************************************************************/
/* test_teacher_view_transform.cpp                                        */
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
 * @file test_teacher_view_transform.cpp
 * @brief Tests that the teacher view keeps the batch the student's transform changes.
 * @author Mustafa Garip
 */

#include <algorithm>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/execution/host_execution_backend.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/data/random_erasing_transform.hpp>
#include <SushiAI/data/roles.hpp>
#include <SushiAI/data/teacher_view_transform.hpp>

#include "image_batch.hpp"

using namespace SushiAI;
using SushiAI::Test::require_value;

/** @brief Tests that the student's inputs are erased and the teacher's are not. */
TEST(Small_TeacherViewTransform, TheTeacherKeepsWhatTheStudentLoses)
{
    HostExecutionBackend backend;
    Data::RandomErasingSettings settings;
    settings.min_area = 0.25;
    settings.max_area = 0.25;
    settings.min_aspect = 1.0;
    auto transform = require_value(Data::TeacherViewTransform::make(
        require_value(Data::RandomErasingTransform::make(settings))));
    const Data::Batch source = DataTest::ones_batch(backend.engine());
    SA_ASSERT_OK_AND_ASSIGN(
        const std::vector<Data::TargetDescription> targets,
        transform->describe(DataTest::small_images(), DataTest::image_labels()));
    SA_ASSERT_OK_AND_ASSIGN(Data::Batch out,
                            Data::allocate_batch(backend.engine(), DataTest::K_IMAGE_ROWS,
                                                 DataTest::small_images(), targets));

    SA_EXPECT_OK(transform->apply(source, Data::BatchDraw{}, out));

    const std::int64_t count = DataTest::K_IMAGE_ROWS * DataTest::K_PIXELS;
    const Data::BatchTarget* const view =
        Data::find_target(out.targets, Data::K_ROLE_TEACHER_INPUTS);
    ASSERT_NE(view, nullptr);
    const float* const teacher = view->values.data_as<float>();
    const float* const student = out.inputs.data_as<float>();
    EXPECT_EQ(std::count(teacher, teacher + count, 1.0f), count);
    EXPECT_EQ(std::count(student, student + count, 0.0f), 4 * DataTest::K_IMAGE_ROWS);
}

/** @brief Tests that a teacher view needs the student's transform. */
TEST(Small_TeacherViewTransform, RefusesNoStudentTransform)
{
    SA_EXPECT_FAILURE(Data::TeacherViewTransform::make(nullptr).status(),
                      StatusCode::InvalidDescription, "student");
}
