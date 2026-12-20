/**************************************************************************/
/* test_clip_by_global_norm.cpp                                           */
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
 * @file test_clip_by_global_norm.cpp
 * @brief Tests that ClipByGlobalNorm folds the gradients' norms into the factor of the update.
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
#include <SushiAI/optim/clip_by_global_norm.hpp>
#include <SushiAI/optim/gradient_transform.hpp>
#include <SushiAI/optim/parameter_slot.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>

#include <tolerance.hpp>

#include "transform_run.hpp"

using namespace SushiAI;
using Optim::ClipByGlobalNorm;
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief Bounds the error of one float32 division behind an exact norm. */
    constexpr double K_TOLERANCE = 4.0 * TestSupport::unit_roundoff<float>();

    /** @brief Names the entry a reader is asked about. */
    constexpr const char* K_ENTRY = "optimizer 'gradient_transforms' entry 2";

    /** @brief Provides slots and the run of the transform. */
    class Small_ClipByGlobalNorm : public TransformTest::TransformRun
    {
    };
} // namespace

/** @brief Tests that the factor is the norm clipped to over the norm of every gradient. */
TEST_F(Small_ClipByGlobalNorm, TheFactorHoldsTheNormOfEveryGradientToTheMaximum)
{
    const std::vector<Optim::ParameterSlot> slots{slot_of({0.0, 0.0}, {3.0, 0.0}),
                                                  slot_of({0.0, 0.0}, {0.0, 4.0})};
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<ClipByGlobalNorm> transform,
                            ClipByGlobalNorm::make(backend.engine(), span_of(slots), 1.0));

    EXPECT_EQ(run(*transform), 3u);

    ASSERT_NE(transform->update_scale(), nullptr);
    EXPECT_THAT(SaTest::read_tensor(*transform->update_scale()),
                ::testing::ElementsAre(::testing::DoubleNear(0.2, K_TOLERANCE)));
    EXPECT_NEAR(transform->clip().applied_scale(), 0.2, K_TOLERANCE);
}

/** @brief Tests that the gradients are left as the step wrote them. */
TEST_F(Small_ClipByGlobalNorm, TheGradientsAreLeftAsTheyAre)
{
    const std::vector<Optim::ParameterSlot> slots{slot_of({0.0, 0.0}, {3.0, 4.0})};
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<ClipByGlobalNorm> transform,
                            ClipByGlobalNorm::make(backend.engine(), span_of(slots), 1.0));

    run(*transform);

    EXPECT_THAT(SaTest::read_tensor(slots[0].gradient), ::testing::ElementsAre(3.0, 4.0));
}

/** @brief Tests that a norm under the maximum gives a factor of one. */
TEST_F(Small_ClipByGlobalNorm, ANormUnderTheMaximumGivesAFactorOfOne)
{
    const std::vector<Optim::ParameterSlot> slots{slot_of({0.0, 0.0}, {3.0, 4.0})};
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<ClipByGlobalNorm> transform,
                            ClipByGlobalNorm::make(backend.engine(), span_of(slots), 10.0));

    run(*transform);

    EXPECT_THAT(SaTest::read_tensor(*transform->update_scale()), ::testing::ElementsAre(1.0));
}

/** @brief Tests that the norm compared is the one of the unscaled gradients. */
TEST_F(Small_ClipByGlobalNorm, TheNormIsTakenOfTheUnscaledGradients)
{
    const std::vector<Optim::ParameterSlot> slots{slot_of({0.0, 0.0}, {6.0, 8.0})};
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<ClipByGlobalNorm> transform,
                            ClipByGlobalNorm::make(backend.engine(), span_of(slots), 1.0));

    run(*transform, 0.5f);

    EXPECT_THAT(SaTest::read_tensor(*transform->update_scale()),
                ::testing::ElementsAre(::testing::DoubleNear(0.2, K_TOLERANCE)));
}

/** @brief Tests that the transform names its type and keeps the norm it was made with. */
TEST_F(Small_ClipByGlobalNorm, ItNamesItsTypeAndKeepsItsNorm)
{
    const std::vector<Optim::ParameterSlot> slots{slot_of({0.0}, {1.0})};
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<ClipByGlobalNorm> transform,
                            ClipByGlobalNorm::make(backend.engine(), span_of(slots), 2.5));

    EXPECT_EQ(transform->type_name(), "clip_by_global_norm");
    EXPECT_EQ(transform->clip().max_norm(), 2.5);
    EXPECT_EQ(transform->clip().gradient_count(), 1u);
}

/** @brief Tests that no slot, two element types and a bad norm are each refused. */
TEST_F(Small_ClipByGlobalNorm, WhatItCannotFoldIsRefused)
{
    const std::vector<Optim::ParameterSlot> mixed{
        slot_of({0.0}, {1.0}), slot_of({0.0}, {1.0}, DType::Float64)};
    const std::vector<Optim::ParameterSlot> one{slot_of({0.0}, {1.0})};

    SA_EXPECT_FAILURE(ClipByGlobalNorm::make(backend.engine(), span_of({}), 1.0),
                      StatusCode::InvalidDescription, "at least one parameter");
    SA_EXPECT_FAILURE(ClipByGlobalNorm::make(backend.engine(), span_of(mixed), 1.0),
                      StatusCode::InvalidDescription, "one element type", "float32", "float64");
    SA_EXPECT_FAILURE(ClipByGlobalNorm::make(backend.engine(), span_of(one), 0.0),
                      StatusCode::InvalidDescription, "positive and finite");
}

/** @brief Tests that the reader builds the clip its "max_norm" states. */
TEST_F(Small_ClipByGlobalNorm, TheReaderBuildsTheClipItsMaxNormStates)
{
    const std::vector<Optim::ParameterSlot> slots{slot_of({0.0, 0.0}, {3.0, 4.0})};

    SA_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<Optim::GradientTransform> transform,
        Optim::make_clip_by_global_norm(backend.engine(), span_of(slots),
                                        attributes(R"({"max_norm": 2.5})"), K_ENTRY));
    run(*transform);

    EXPECT_EQ(transform->type_name(), Optim::K_CLIP_BY_GLOBAL_NORM_TYPE);
    ASSERT_NE(transform->update_scale(), nullptr);
    EXPECT_THAT(SaTest::read_tensor(*transform->update_scale()), ::testing::ElementsAre(0.5));
}

/** @brief Tests that the reader refuses an entry with no norm, another key and a bad norm. */
TEST_F(Small_ClipByGlobalNorm, TheReaderRefusesWhatItCannotBuild)
{
    const std::vector<Optim::ParameterSlot> slots{slot_of({0.0}, {1.0})};

    SA_EXPECT_FAILURE(Optim::make_clip_by_global_norm(backend.engine(), span_of(slots),
                                                      attributes("{}"), K_ENTRY),
                      StatusCode::InvalidDescription, "entry 2", "'max_norm'");
    SA_EXPECT_FAILURE(Optim::make_clip_by_global_norm(
                          backend.engine(), span_of(slots),
                          attributes(R"({"max_norm": 1.0, "limit": 2})"), K_ENTRY),
                      StatusCode::InvalidDescription, "entry 2", "'limit'");
    SA_EXPECT_FAILURE(Optim::make_clip_by_global_norm(backend.engine(), span_of(slots),
                                                      attributes(R"({"max_norm": 0.0})"),
                                                      K_ENTRY),
                      StatusCode::InvalidDescription, "entry 2", "positive and finite");
}
