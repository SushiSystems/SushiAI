/**************************************************************************/
/* test_gradient_centralization.cpp                                       */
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
 * @file test_gradient_centralization.cpp
 * @brief Tests that GradientCentralization takes the mean of each unit off its gradient.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <memory>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/optim/gradient_centralization.hpp>
#include <SushiAI/optim/gradient_transform.hpp>
#include <SushiAI/optim/parameter_slot.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>

#include "transform_run.hpp"

using namespace SushiAI;
using Optim::GradientCentralization;
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief Names the entry a reader is asked about. */
    constexpr const char* K_ENTRY = "optimizer 'gradient_transforms' entry 4";

    /** @brief Provides slots, the transform over them and its run. */
    class Small_GradientCentralization : public TransformTest::TransformRun
    {
        protected:
            /** @brief Returns the transform over @p slots. */
            std::unique_ptr<GradientCentralization> centre_over(
                const std::vector<Optim::ParameterSlot>& slots)
            {
                return SaTest::require_value(
                    GradientCentralization::make(backend.engine(), span_of(slots)));
            }

            /** @brief Returns a float32 slot of @p shape that holds @p gradient. */
            Optim::ParameterSlot gradient_slot(const Shape& shape, std::int32_t unit_axis,
                                               const std::vector<double>& gradient)
            {
                return layer_slot(shape, unit_axis, std::vector<double>(gradient.size(), 0.0),
                                  gradient);
            }
    };
} // namespace

/** @brief Tests that each unit along the first axis loses its own mean. */
TEST_F(Small_GradientCentralization, EachUnitLosesItsMean)
{
    const std::vector<Optim::ParameterSlot> slots{
        gradient_slot(Shape{2, 2}, 0, {1.0, 3.0, -2.0, 6.0})};
    const std::unique_ptr<GradientCentralization> transform = centre_over(slots);

    EXPECT_EQ(run(*transform), 2u);

    EXPECT_EQ(transform->centred_count(), 1u);
    EXPECT_THAT(SaTest::read_tensor(slots[0].gradient),
                ::testing::ElementsAre(-1.0, 1.0, -4.0, 4.0));
}

/** @brief Tests that the units are the slices along the stated axis. */
TEST_F(Small_GradientCentralization, TheUnitsFollowTheUnitAxis)
{
    const std::vector<Optim::ParameterSlot> slots{
        gradient_slot(Shape{2, 2}, 1, {1.0, -2.0, 3.0, 6.0})};
    const std::unique_ptr<GradientCentralization> transform = centre_over(slots);

    run(*transform);

    EXPECT_THAT(SaTest::read_tensor(slots[0].gradient),
                ::testing::ElementsAre(-1.0, -4.0, 1.0, 4.0));
}

/** @brief Tests that a unit in the middle of three axes gathers its elements of every block. */
TEST_F(Small_GradientCentralization, AMiddleAxisGathersItsUnitsOverEveryBlock)
{
    const std::vector<Optim::ParameterSlot> slots{
        gradient_slot(Shape{2, 2, 2}, 1, {1.0, 3.0, 10.0, 20.0, 5.0, 7.0, 30.0, 40.0})};
    const std::unique_ptr<GradientCentralization> transform = centre_over(slots);

    run(*transform);

    EXPECT_THAT(SaTest::read_tensor(slots[0].gradient),
                ::testing::ElementsAre(-3.0, -1.0, -15.0, -5.0, 1.0, 3.0, 5.0, 15.0));
}

/** @brief Tests that a vector and a unit of one element are left as they are. */
TEST_F(Small_GradientCentralization, AVectorAndAUnitOfOneElementAreLeftAsTheyAre)
{
    const std::vector<Optim::ParameterSlot> slots{
        slot_of({0.0, 0.0}, {1.0, 3.0}), gradient_slot(Shape{2, 1}, 0, {5.0, 7.0})};
    const std::unique_ptr<GradientCentralization> transform = centre_over(slots);

    EXPECT_EQ(run(*transform), 0u);

    EXPECT_EQ(transform->centred_count(), 0u);
    EXPECT_THAT(SaTest::read_tensor(slots[0].gradient), ::testing::ElementsAre(1.0, 3.0));
    EXPECT_THAT(SaTest::read_tensor(slots[1].gradient), ::testing::ElementsAre(5.0, 7.0));
}

/** @brief Tests that a stated layer shape gives a flat parameter its units. */
TEST_F(Small_GradientCentralization, AStatedLayerShapeGivesAFlatParameterItsUnits)
{
    std::vector<Optim::ParameterSlot> slots{
        slot_of({0.0, 0.0, 0.0, 0.0}, {1.0, 3.0, -2.0, 6.0})};
    slots[0].original_shape = Shape{2, 2};
    const std::unique_ptr<GradientCentralization> transform = centre_over(slots);

    run(*transform);

    EXPECT_THAT(SaTest::read_tensor(slots[0].gradient),
                ::testing::ElementsAre(-1.0, 1.0, -4.0, 4.0));
}

/** @brief Tests that a float64 slot is centred the same way. */
TEST_F(Small_GradientCentralization, ADoubleSlotIsCentredToo)
{
    std::vector<Optim::ParameterSlot> slots{
        slot_of({0.0, 0.0, 0.0, 0.0}, {1.0, 3.0, -2.0, 6.0}, DType::Float64)};
    slots[0].original_shape = Shape{2, 2};
    const std::unique_ptr<GradientCentralization> transform = centre_over(slots);

    run(*transform);

    EXPECT_THAT(SaTest::read_tensor(slots[0].gradient),
                ::testing::ElementsAre(-1.0, 1.0, -4.0, 4.0));
}

/** @brief Tests that the transform names its type and hands the update no factor. */
TEST_F(Small_GradientCentralization, ItNamesItsTypeAndStatesNoUpdateScale)
{
    const std::vector<Optim::ParameterSlot> slots{slot_of({0.0}, {1.0})};
    const std::unique_ptr<GradientCentralization> transform = centre_over(slots);

    EXPECT_EQ(transform->type_name(), "centralize");
    EXPECT_EQ(transform->update_scale(), nullptr);
}

/** @brief Tests that no slot and a unit axis the shape does not have are refused. */
TEST_F(Small_GradientCentralization, WhatItCannotCentreIsRefused)
{
    const std::vector<Optim::ParameterSlot> skewed{
        gradient_slot(Shape{2, 2}, 2, {1.0, 1.0, 1.0, 1.0})};

    SA_EXPECT_FAILURE(GradientCentralization::make(backend.engine(), span_of({})),
                      StatusCode::InvalidDescription, "'centralize'",
                      "at least one parameter");
    SA_EXPECT_FAILURE(GradientCentralization::make(backend.engine(), span_of(skewed)),
                      StatusCode::InvalidDescription, "unit axis 2");
}

/** @brief Tests that the reader builds the transform from an entry with no key. */
TEST_F(Small_GradientCentralization, TheReaderBuildsItFromAnEntryWithNoKey)
{
    const std::vector<Optim::ParameterSlot> slots{
        gradient_slot(Shape{2, 2}, 0, {1.0, 3.0, -2.0, 6.0})};

    SA_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<Optim::GradientTransform> transform,
        Optim::make_gradient_centralization(backend.engine(), span_of(slots),
                                            attributes("{}"), K_ENTRY));
    run(*transform);

    EXPECT_EQ(transform->type_name(), Optim::K_GRADIENT_CENTRALIZATION_TYPE);
    EXPECT_THAT(SaTest::read_tensor(slots[0].gradient),
                ::testing::ElementsAre(-1.0, 1.0, -4.0, 4.0));
}

/** @brief Tests that the reader refuses a key, naming the entry. */
TEST_F(Small_GradientCentralization, TheReaderRefusesAKey)
{
    const std::vector<Optim::ParameterSlot> slots{slot_of({0.0}, {1.0})};

    SA_EXPECT_FAILURE(Optim::make_gradient_centralization(backend.engine(), span_of(slots),
                                                          attributes(R"({"axis": 0})"),
                                                          K_ENTRY),
                      StatusCode::InvalidDescription, "entry 4", "'axis'");
}
