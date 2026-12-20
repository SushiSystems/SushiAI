/**************************************************************************/
/* test_clip_by_block_rms.cpp                                             */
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
 * @file test_clip_by_block_rms.cpp
 * @brief Tests that ClipByBlockRMS scales a gradient down to a root mean square, slot by slot.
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
#include <SushiAI/optim/clip_by_block_rms.hpp>
#include <SushiAI/optim/gradient_transform.hpp>
#include <SushiAI/optim/parameter_slot.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>

#include <tolerance.hpp>

#include "transform_run.hpp"

using namespace SushiAI;
using Optim::ClipByBlockRMS;
namespace SaTest = SushiAI::Test;

namespace
{
    /**
     * @brief Bounds the error of a division and a product in float32 on values up to 4; 16
     *        unit roundoffs of float.
     */
    constexpr double K_TOLERANCE = 16.0 * TestSupport::unit_roundoff<float>();

    /** @brief Names the entry a reader is asked about. */
    constexpr const char* K_ENTRY = "optimizer 'gradient_transforms' entry 0";

    /** @brief Returns a matcher for values within the tolerance of @p expected. */
    auto holds(const std::vector<double>& expected)
    {
        return ::testing::Pointwise(::testing::DoubleNear(K_TOLERANCE), expected);
    }

    /** @brief Provides slots and the run of the transform. */
    class Small_ClipByBlockRMS : public TransformTest::TransformRun
    {
    };
} // namespace

/** @brief Tests that a gradient over the threshold is scaled down to it. */
TEST_F(Small_ClipByBlockRMS, AGradientOverTheThresholdIsScaledDownToIt)
{
    const std::vector<Optim::ParameterSlot> slots{
        slot_of({0.0, 0.0, 0.0, 0.0}, {3.0, 4.0, 0.0, 0.0})};
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<ClipByBlockRMS> transform,
                            ClipByBlockRMS::make(backend.engine(), span_of(slots), 1.0));

    EXPECT_EQ(run(*transform), 2u);

    EXPECT_THAT(SaTest::read_tensor(slots[0].gradient), holds({1.2, 1.6, 0.0, 0.0}));
}

/** @brief Tests that each slot is judged by its own root mean square. */
TEST_F(Small_ClipByBlockRMS, EachSlotIsJudgedByItsOwnRootMeanSquare)
{
    const std::vector<Optim::ParameterSlot> slots{
        slot_of({0.0, 0.0, 0.0, 0.0}, {3.0, 4.0, 0.0, 0.0}),
        slot_of({0.0, 0.0, 0.0, 0.0}, {0.5, 0.5, 0.5, 0.5})};
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<ClipByBlockRMS> transform,
                            ClipByBlockRMS::make(backend.engine(), span_of(slots), 1.0));

    EXPECT_EQ(run(*transform), 4u);

    EXPECT_THAT(SaTest::read_tensor(slots[0].gradient), holds({1.2, 1.6, 0.0, 0.0}));
    EXPECT_THAT(SaTest::read_tensor(slots[1].gradient),
                ::testing::ElementsAre(0.5, 0.5, 0.5, 0.5));
}

/** @brief Tests that the threshold bounds the gradient the loss scale is taken out of. */
TEST_F(Small_ClipByBlockRMS, TheThresholdBoundsTheUnscaledGradient)
{
    const std::vector<Optim::ParameterSlot> slots{
        slot_of({0.0, 0.0, 0.0, 0.0}, {6.0, 8.0, 0.0, 0.0})};
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<ClipByBlockRMS> transform,
                            ClipByBlockRMS::make(backend.engine(), span_of(slots), 1.0));

    run(*transform, 0.5f);

    EXPECT_THAT(SaTest::read_tensor(slots[0].gradient), holds({2.4, 3.2, 0.0, 0.0}));
}

/** @brief Tests that a float64 gradient is scaled the same way. */
TEST_F(Small_ClipByBlockRMS, ADoubleGradientIsScaledToo)
{
    const std::vector<Optim::ParameterSlot> slots{
        slot_of({0.0, 0.0, 0.0, 0.0}, {3.0, 4.0, 0.0, 0.0}, DType::Float64)};
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<ClipByBlockRMS> transform,
                            ClipByBlockRMS::make(backend.engine(), span_of(slots), 1.0));

    run(*transform);

    EXPECT_THAT(SaTest::read_tensor(slots[0].gradient), holds({1.2, 1.6, 0.0, 0.0}));
}

/** @brief Tests that the transform keeps its threshold, names its type and states no factor. */
TEST_F(Small_ClipByBlockRMS, ItKeepsItsThresholdAndStatesNoUpdateScale)
{
    const std::vector<Optim::ParameterSlot> slots{slot_of({0.0}, {1.0})};
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<ClipByBlockRMS> transform,
                            ClipByBlockRMS::make(backend.engine(), span_of(slots), 0.25));

    EXPECT_EQ(transform->threshold(), 0.25);
    EXPECT_EQ(transform->type_name(), "clip_by_block_rms");
    EXPECT_EQ(transform->update_scale(), nullptr);
}

/** @brief Tests that no slot and a threshold that is not positive are each refused. */
TEST_F(Small_ClipByBlockRMS, WhatItCannotBoundIsRefused)
{
    const std::vector<Optim::ParameterSlot> one{slot_of({0.0}, {1.0})};

    SA_EXPECT_FAILURE(ClipByBlockRMS::make(backend.engine(), span_of({}), 1.0),
                      StatusCode::InvalidDescription, "'clip_by_block_rms'",
                      "at least one parameter");
    SA_EXPECT_FAILURE(ClipByBlockRMS::make(backend.engine(), span_of(one), 0.0),
                      StatusCode::InvalidDescription, "threshold of a clip by block RMS",
                      "positive and finite");
}

/** @brief Tests that the reader builds the clip its "threshold" states. */
TEST_F(Small_ClipByBlockRMS, TheReaderBuildsTheClipItsThresholdStates)
{
    const std::vector<Optim::ParameterSlot> slots{
        slot_of({0.0, 0.0, 0.0, 0.0}, {3.0, 4.0, 0.0, 0.0})};

    SA_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<Optim::GradientTransform> transform,
        Optim::make_clip_by_block_rms(backend.engine(), span_of(slots),
                                      attributes(R"({"threshold": 1.0})"), K_ENTRY));
    run(*transform);

    EXPECT_EQ(transform->type_name(), Optim::K_CLIP_BY_BLOCK_RMS_TYPE);
    EXPECT_THAT(SaTest::read_tensor(slots[0].gradient), holds({1.2, 1.6, 0.0, 0.0}));
}

/** @brief Tests that the reader refuses an entry with no threshold and another key. */
TEST_F(Small_ClipByBlockRMS, TheReaderRefusesWhatItCannotBuild)
{
    const std::vector<Optim::ParameterSlot> slots{slot_of({0.0}, {1.0})};

    SA_EXPECT_FAILURE(Optim::make_clip_by_block_rms(backend.engine(), span_of(slots),
                                                    attributes("{}"), K_ENTRY),
                      StatusCode::InvalidDescription, "entry 0", "'threshold'");
    SA_EXPECT_FAILURE(Optim::make_clip_by_block_rms(
                          backend.engine(), span_of(slots),
                          attributes(R"({"threshold": 1.0, "limit": 2})"), K_ENTRY),
                      StatusCode::InvalidDescription, "entry 0", "'limit'");
}
