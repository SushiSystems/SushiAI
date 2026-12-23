/**************************************************************************/
/* test_batch_transform_config.cpp                                        */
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
 * @file test_batch_transform_config.cpp
 * @brief Tests the batch transform a section states.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <memory>
#include <gtest/gtest.h>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/data/batch_transform_config.hpp>
#include <SushiAI/config/value.hpp>
#include <SushiAI/model_text/model_text.hpp>

using namespace SushiAI;
using SushiAI::Test::attributes_from;

/** @brief Tests that "mixup" builds the transform of that name. */
TEST(Small_BatchTransformConfig, MixUpIsBuiltByName)
{
    const Config::Value section = attributes_from(R"({"type": "mixup"})");

    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Data::BatchTransform> made,
                            Data::make_batch_transform(section, "batch_transforms"));

    EXPECT_EQ(made->name(), "mixup");
}

/** @brief Tests that "teacher_view" builds around the transform of its "student". */
TEST(Small_BatchTransformConfig, ATeacherViewBuildsAroundItsStudentTransform)
{
    const Config::Value section = attributes_from(
        R"({"type": "teacher_view", "student": {"type": "random_erasing", "max_area": 0.2}})");

    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Data::BatchTransform> made,
                            Data::make_batch_transform(section, "batch_transforms"));

    EXPECT_EQ(made->name(), "teacher_view");
}

/** @brief Tests that an unknown type is refused by name. */
TEST(Small_BatchTransformConfig, AnUnknownTypeIsRefused)
{
    const Config::Value section = attributes_from(R"({"type": "blend"})");

    SA_EXPECT_FAILURE(Data::make_batch_transform(section, "batch_transforms").status(),
                      StatusCode::InvalidDescription, "blend");
}
