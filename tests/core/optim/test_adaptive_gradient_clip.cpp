/**************************************************************************/
/* test_adaptive_gradient_clip.cpp                                        */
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
 * @file test_adaptive_gradient_clip.cpp
 * @brief Tests that AdaptiveGradientClip bounds each unit's gradient by its weight's norm.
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
#include <SushiAI/optim/adaptive_gradient_clip.hpp>
#include <SushiAI/optim/gradient_transform.hpp>
#include <SushiAI/optim/parameter_slot.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>

#include "transform_run.hpp"

using namespace SushiAI;
using Optim::AdaptiveGradientClip;
using Optim::AdaptiveGradientClipOptions;
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief Names the entry a reader is asked about. */
    constexpr const char* K_ENTRY = "optimizer 'gradient_transforms' entry 3";

    /** @brief Returns options that let a unit's gradient reach half its weight's norm. */
    AdaptiveGradientClipOptions half_of_the_weight(double eps = 1e-3)
    {
        AdaptiveGradientClipOptions options;
        options.clipping = 0.5;
        options.eps = eps;
        return options;
    }

    /** @brief Provides slots, the clip over them and its run. */
    class Small_AdaptiveGradientClip : public TransformTest::TransformRun
    {
        protected:
            /** @brief Returns the clip of @p options over @p slots. */
            std::unique_ptr<AdaptiveGradientClip> clip_over(
                const std::vector<Optim::ParameterSlot>& slots,
                const AdaptiveGradientClipOptions& options = half_of_the_weight())
            {
                return SaTest::require_value(
                    AdaptiveGradientClip::make(backend.engine(), span_of(slots), options));
            }
    };
} // namespace

/** @brief Tests that a unit over half its weight's norm is scaled to it and another stays. */
TEST_F(Small_AdaptiveGradientClip, AUnitOverItsShareIsScaledDownAndAnotherStays)
{
    const std::vector<Optim::ParameterSlot> slots{
        layer_slot(Shape{2, 2}, 0, {3.0, 4.0, 1.0, 0.0}, {6.0, 8.0, 0.125, 0.25})};
    const std::unique_ptr<AdaptiveGradientClip> clip = clip_over(slots);

    EXPECT_EQ(run(*clip), 3u);

    EXPECT_THAT(SaTest::read_tensor(slots[0].gradient),
                ::testing::ElementsAre(1.5, 2.0, 0.125, 0.25));
    EXPECT_THAT(SaTest::read_tensor(slots[0].parameter),
                ::testing::ElementsAre(3.0, 4.0, 1.0, 0.0));
}

/** @brief Tests that the units are the slices along the stated axis. */
TEST_F(Small_AdaptiveGradientClip, TheUnitsFollowTheUnitAxis)
{
    const std::vector<Optim::ParameterSlot> slots{
        layer_slot(Shape{2, 2}, 1, {3.0, 1.0, 4.0, 0.0}, {6.0, 0.125, 8.0, 0.25})};
    const std::unique_ptr<AdaptiveGradientClip> clip = clip_over(slots);

    run(*clip);

    EXPECT_THAT(SaTest::read_tensor(slots[0].gradient),
                ::testing::ElementsAre(1.5, 0.125, 2.0, 0.25));
}

/** @brief Tests that a vector is one unit over all of its elements. */
TEST_F(Small_AdaptiveGradientClip, AVectorIsOneUnit)
{
    const std::vector<Optim::ParameterSlot> slots{slot_of({3.0, 4.0}, {6.0, 8.0})};
    const std::unique_ptr<AdaptiveGradientClip> clip = clip_over(slots);

    run(*clip);

    EXPECT_THAT(SaTest::read_tensor(slots[0].gradient), ::testing::ElementsAre(1.5, 2.0));
}

/** @brief Tests that a weight of zero counts as the floor, so its gradient is bounded by it. */
TEST_F(Small_AdaptiveGradientClip, AZeroWeightCountsAsTheFloor)
{
    const std::vector<Optim::ParameterSlot> slots{slot_of({0.0, 0.0}, {3.0, 4.0})};
    const std::unique_ptr<AdaptiveGradientClip> clip = clip_over(slots, half_of_the_weight(5.0));

    run(*clip);

    EXPECT_THAT(SaTest::read_tensor(slots[0].gradient), ::testing::ElementsAre(1.5, 2.0));
}

/** @brief Tests that the bound judges the gradient the loss scale is taken out of. */
TEST_F(Small_AdaptiveGradientClip, TheBoundJudgesTheUnscaledGradient)
{
    const std::vector<Optim::ParameterSlot> slots{slot_of({3.0, 4.0}, {12.0, 16.0})};
    const std::unique_ptr<AdaptiveGradientClip> clip = clip_over(slots);

    run(*clip, 0.5f);

    EXPECT_THAT(SaTest::read_tensor(slots[0].gradient), ::testing::ElementsAre(3.0, 4.0));
}

/** @brief Tests that a float64 slot is clipped the same way. */
TEST_F(Small_AdaptiveGradientClip, ADoubleSlotIsClippedToo)
{
    const std::vector<Optim::ParameterSlot> slots{
        slot_of({3.0, 4.0}, {6.0, 8.0}, DType::Float64)};
    const std::unique_ptr<AdaptiveGradientClip> clip = clip_over(slots);

    run(*clip);

    EXPECT_THAT(SaTest::read_tensor(slots[0].gradient), ::testing::ElementsAre(1.5, 2.0));
}

/** @brief Tests that the clip keeps its options, names its type and states no factor. */
TEST_F(Small_AdaptiveGradientClip, ItKeepsItsOptionsAndStatesNoUpdateScale)
{
    const std::vector<Optim::ParameterSlot> slots{slot_of({1.0}, {1.0})};
    const std::unique_ptr<AdaptiveGradientClip> clip = clip_over(slots);

    EXPECT_EQ(clip->options().clipping, 0.5);
    EXPECT_EQ(clip->options().eps, 1e-3);
    EXPECT_EQ(clip->type_name(), "adaptive_grad_clip");
    EXPECT_EQ(clip->update_scale(), nullptr);
}

/** @brief Tests that no slot, a bad clipping, a bad eps and a bad unit axis are refused. */
TEST_F(Small_AdaptiveGradientClip, WhatItCannotBoundIsRefused)
{
    const std::vector<Optim::ParameterSlot> one{slot_of({1.0}, {1.0})};
    const std::vector<Optim::ParameterSlot> skewed{
        layer_slot(Shape{2, 2}, 2, {1.0, 1.0, 1.0, 1.0}, {1.0, 1.0, 1.0, 1.0})};

    SA_EXPECT_FAILURE(
        AdaptiveGradientClip::make(backend.engine(), span_of({}), half_of_the_weight()),
        StatusCode::InvalidDescription, "'adaptive_grad_clip'", "at least one parameter");
    SA_EXPECT_FAILURE(
        AdaptiveGradientClip::make(backend.engine(), span_of(one),
                                   AdaptiveGradientClipOptions{}),
        StatusCode::InvalidDescription, "clipping of an adaptive gradient clip",
        "positive and finite");
    SA_EXPECT_FAILURE(
        AdaptiveGradientClip::make(backend.engine(), span_of(one), half_of_the_weight(0.0)),
        StatusCode::InvalidDescription, "eps of an adaptive gradient clip");
    SA_EXPECT_FAILURE(
        AdaptiveGradientClip::make(backend.engine(), span_of(skewed), half_of_the_weight()),
        StatusCode::InvalidDescription, "unit axis 2");
}

/** @brief Tests that the reader builds the clip its "clipping" and "eps" state. */
TEST_F(Small_AdaptiveGradientClip, TheReaderBuildsTheClipItsKeysState)
{
    const std::vector<Optim::ParameterSlot> slots{slot_of({0.0, 0.0}, {3.0, 4.0})};

    SA_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<Optim::GradientTransform> transform,
        Optim::make_adaptive_gradient_clip(backend.engine(), span_of(slots),
                                           attributes(R"({"clipping": 0.5, "eps": 5.0})"),
                                           K_ENTRY));
    run(*transform);

    EXPECT_EQ(transform->type_name(), Optim::K_ADAPTIVE_GRADIENT_CLIP_TYPE);
    EXPECT_THAT(SaTest::read_tensor(slots[0].gradient), ::testing::ElementsAre(1.5, 2.0));
}

/** @brief Tests that the reader refuses an entry with no clipping and another key. */
TEST_F(Small_AdaptiveGradientClip, TheReaderRefusesWhatItCannotBuild)
{
    const std::vector<Optim::ParameterSlot> slots{slot_of({1.0}, {1.0})};

    SA_EXPECT_FAILURE(Optim::make_adaptive_gradient_clip(backend.engine(), span_of(slots),
                                                         attributes(R"({"eps": 0.01})"),
                                                         K_ENTRY),
                      StatusCode::InvalidDescription, "entry 3 has no 'clipping'");
    SA_EXPECT_FAILURE(Optim::make_adaptive_gradient_clip(
                          backend.engine(), span_of(slots),
                          attributes(R"({"clipping": 0.5, "floor": 0.01})"), K_ENTRY),
                      StatusCode::InvalidDescription, "entry 3", "'floor'");
    SA_EXPECT_FAILURE(Optim::make_adaptive_gradient_clip(backend.engine(), span_of(slots),
                                                         attributes(R"({"clipping": -1})"),
                                                         K_ENTRY),
                      StatusCode::InvalidDescription, "entry 3", "positive and finite");
}
