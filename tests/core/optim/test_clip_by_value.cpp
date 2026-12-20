/**************************************************************************/
/* test_clip_by_value.cpp                                                 */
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
 * @file test_clip_by_value.cpp
 * @brief Tests that ClipByValue holds each unscaled gradient element inside its limit.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <limits>
#include <memory>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/optim/clip_by_value.hpp>
#include <SushiAI/optim/gradient_transform.hpp>
#include <SushiAI/optim/parameter_slot.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>

#include "transform_run.hpp"

using namespace SushiAI;
using Optim::ClipByValue;
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief Names the entry a reader is asked about. */
    constexpr const char* K_ENTRY = "optimizer 'gradient_transforms' entry 1";

    /** @brief Provides slots and the run of the transform. */
    class Small_ClipByValue : public TransformTest::TransformRun
    {
    };

    /** @brief Provides one limit that is refused. */
    class Small_ClipByValueLimit : public Small_ClipByValue,
                                   public ::testing::WithParamInterface<double>
    {
    };
} // namespace

/** @brief Tests that elements outside the limit are set to it and the others stay. */
TEST_F(Small_ClipByValue, AnElementOutsideTheLimitIsSetToIt)
{
    const std::vector<Optim::ParameterSlot> slots{
        slot_of({0.0, 0.0, 0.0, 0.0, 0.0}, {-4.0, -1.5, 0.25, 1.5, 3.0})};
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<ClipByValue> transform,
                            ClipByValue::make(backend.engine(), span_of(slots), 1.5));

    EXPECT_EQ(run(*transform), 1u);

    EXPECT_THAT(SaTest::read_tensor(slots[0].gradient),
                ::testing::ElementsAre(-1.5, -1.5, 0.25, 1.5, 1.5));
}

/** @brief Tests that the limit bounds the gradient the loss scale is taken out of. */
TEST_F(Small_ClipByValue, TheLimitBoundsTheUnscaledGradient)
{
    const std::vector<Optim::ParameterSlot> slots{
        slot_of({0.0, 0.0, 0.0, 0.0, 0.0}, {-8.0, -3.0, 0.5, 3.0, 6.0})};
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<ClipByValue> transform,
                            ClipByValue::make(backend.engine(), span_of(slots), 1.5));

    run(*transform, 0.5f);

    EXPECT_THAT(SaTest::read_tensor(slots[0].gradient),
                ::testing::ElementsAre(-3.0, -3.0, 0.5, 3.0, 3.0));
}

/** @brief Tests that the transform keeps its limit, names its type and states no factor. */
TEST_F(Small_ClipByValue, ItKeepsItsLimitAndStatesNoUpdateScale)
{
    const std::vector<Optim::ParameterSlot> slots{slot_of({0.0}, {1.0})};
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<ClipByValue> transform,
                            ClipByValue::make(backend.engine(), span_of(slots), 0.75));

    EXPECT_EQ(transform->limit(), 0.75);
    EXPECT_EQ(transform->type_name(), "clip_by_value");
    EXPECT_EQ(transform->update_scale(), nullptr);
}

/** @brief Tests that a limit that is not positive and finite is refused. */
TEST_P(Small_ClipByValueLimit, ALimitThatIsNotPositiveAndFiniteIsRefused)
{
    const std::vector<Optim::ParameterSlot> slots{slot_of({0.0}, {1.0})};

    SA_EXPECT_FAILURE(ClipByValue::make(backend.engine(), span_of(slots), GetParam()),
                      StatusCode::InvalidDescription, "limit of a clip by value",
                      "positive and finite");
    SA_EXPECT_FAILURE(Optim::check_clip_bound(GetParam(), "The bound"),
                      StatusCode::InvalidDescription, "The bound", "positive and finite");
}

INSTANTIATE_TEST_SUITE_P(Rows, Small_ClipByValueLimit,
                         ::testing::Values(0.0, -1.0,
                                           std::numeric_limits<double>::infinity(),
                                           std::numeric_limits<double>::quiet_NaN()));

/** @brief Tests that a positive finite bound passes the check. */
TEST(Small_ClipByValueCheck, APositiveFiniteBoundPasses)
{
    SA_EXPECT_OK(Optim::check_clip_bound(0.5, "The bound"));
}

/** @brief Tests that a transform over no slot is refused. */
TEST_F(Small_ClipByValue, NoSlotIsRefused)
{
    SA_EXPECT_FAILURE(ClipByValue::make(backend.engine(), span_of({}), 1.0),
                      StatusCode::InvalidDescription, "'clip_by_value'",
                      "at least one parameter");
}

/** @brief Tests that the reader builds the clip its "limit" states. */
TEST_F(Small_ClipByValue, TheReaderBuildsTheClipItsLimitStates)
{
    const std::vector<Optim::ParameterSlot> slots{slot_of({0.0, 0.0}, {5.0, -0.5})};

    SA_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<Optim::GradientTransform> transform,
        Optim::make_clip_by_value(backend.engine(), span_of(slots),
                                  attributes(R"({"limit": 2.0})"), K_ENTRY));
    run(*transform);

    EXPECT_EQ(transform->type_name(), Optim::K_CLIP_BY_VALUE_TYPE);
    EXPECT_THAT(SaTest::read_tensor(slots[0].gradient), ::testing::ElementsAre(2.0, -0.5));
}

/** @brief Tests that the reader refuses an entry with no limit, another key and a bad limit. */
TEST_F(Small_ClipByValue, TheReaderRefusesWhatItCannotBuild)
{
    const std::vector<Optim::ParameterSlot> slots{slot_of({0.0}, {1.0})};

    SA_EXPECT_FAILURE(Optim::make_clip_by_value(backend.engine(), span_of(slots),
                                                attributes("{}"), K_ENTRY),
                      StatusCode::InvalidDescription, "entry 1", "'limit'");
    SA_EXPECT_FAILURE(Optim::make_clip_by_value(backend.engine(), span_of(slots),
                                                attributes(R"({"limit": 1.0, "max": 2})"),
                                                K_ENTRY),
                      StatusCode::InvalidDescription, "entry 1", "'max'");
    SA_EXPECT_FAILURE(Optim::make_clip_by_value(backend.engine(), span_of(slots),
                                                attributes(R"({"limit": -1.0})"), K_ENTRY),
                      StatusCode::InvalidDescription, "entry 1", "positive and finite");
}
