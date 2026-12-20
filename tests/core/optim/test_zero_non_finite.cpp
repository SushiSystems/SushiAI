/**************************************************************************/
/* test_zero_non_finite.cpp                                               */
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
 * @file test_zero_non_finite.cpp
 * @brief Tests that ZeroNonFinite zeroes the elements that are not finite and nothing else.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <limits>
#include <memory>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/optim/gradient_transform.hpp>
#include <SushiAI/optim/parameter_slot.hpp>
#include <SushiAI/optim/zero_non_finite.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>

#include "transform_run.hpp"

using namespace SushiAI;
using Optim::ZeroNonFinite;
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief Holds a quiet NaN. */
    constexpr double K_NAN = std::numeric_limits<double>::quiet_NaN();

    /** @brief Holds positive infinity. */
    constexpr double K_INFINITY = std::numeric_limits<double>::infinity();

    /** @brief Names the entry a reader is asked about. */
    constexpr const char* K_ENTRY = "optimizer 'gradient_transforms' entry 0";

    /** @brief Provides slots and the run of the transform. */
    class Small_ZeroNonFinite : public TransformTest::TransformRun
    {
    };
} // namespace

/** @brief Tests that a NaN and both infinities become zero and the other elements stay. */
TEST_F(Small_ZeroNonFinite, ANaNAndAnInfinityBecomeZero)
{
    const std::vector<Optim::ParameterSlot> slots{
        slot_of({0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, {1.0, K_NAN, -2.0, K_INFINITY, -K_INFINITY, 0.5})};
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<ZeroNonFinite> transform,
                            ZeroNonFinite::make(span_of(slots)));

    run(*transform);

    EXPECT_THAT(SaTest::read_tensor(slots[0].gradient),
                ::testing::ElementsAre(1.0, 0.0, -2.0, 0.0, 0.0, 0.5));
}

/** @brief Tests that a float64 gradient is zeroed the same way. */
TEST_F(Small_ZeroNonFinite, ADoubleGradientIsZeroedToo)
{
    const std::vector<Optim::ParameterSlot> slots{
        slot_of({0.0, 0.0, 0.0}, {K_NAN, 1e300, K_INFINITY}, DType::Float64)};
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<ZeroNonFinite> transform,
                            ZeroNonFinite::make(span_of(slots)));

    run(*transform);

    EXPECT_THAT(SaTest::read_tensor(slots[0].gradient), ::testing::ElementsAre(0.0, 1e300, 0.0));
}

/** @brief Tests that one task is recorded per gradient and the parameters are not touched. */
TEST_F(Small_ZeroNonFinite, EverySlotGetsOneTask)
{
    const std::vector<Optim::ParameterSlot> slots{slot_of({7.0}, {K_NAN}),
                                                  slot_of({8.0, 9.0}, {3.0, K_NAN})};
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<ZeroNonFinite> transform,
                            ZeroNonFinite::make(span_of(slots)));

    EXPECT_EQ(run(*transform), 2u);

    EXPECT_THAT(SaTest::read_tensor(slots[0].gradient), ::testing::ElementsAre(0.0));
    EXPECT_THAT(SaTest::read_tensor(slots[1].gradient), ::testing::ElementsAre(3.0, 0.0));
    EXPECT_THAT(SaTest::read_tensor(slots[1].parameter), ::testing::ElementsAre(8.0, 9.0));
}

/** @brief Tests that the transform names its type and hands the update no factor. */
TEST_F(Small_ZeroNonFinite, ItNamesItsTypeAndStatesNoUpdateScale)
{
    const std::vector<Optim::ParameterSlot> slots{slot_of({0.0}, {1.0})};
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<ZeroNonFinite> transform,
                            ZeroNonFinite::make(span_of(slots)));

    EXPECT_EQ(transform->type_name(), "zero_nans");
    EXPECT_EQ(transform->update_scale(), nullptr);
}

/** @brief Tests that a transform over no slot is refused. */
TEST_F(Small_ZeroNonFinite, NoSlotIsRefused)
{
    SA_EXPECT_FAILURE(ZeroNonFinite::make(span_of({})), StatusCode::InvalidDescription,
                      "'zero_nans'", "at least one parameter");
}

/** @brief Tests that the reader builds the transform from an entry with no key. */
TEST_F(Small_ZeroNonFinite, TheReaderBuildsItFromAnEntryWithNoKey)
{
    const std::vector<Optim::ParameterSlot> slots{slot_of({0.0, 0.0}, {K_NAN, 4.0})};

    SA_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<Optim::GradientTransform> transform,
        Optim::make_zero_non_finite(backend.engine(), span_of(slots), attributes("{}"),
                                    K_ENTRY));
    run(*transform);

    EXPECT_EQ(transform->type_name(), Optim::K_ZERO_NON_FINITE_TYPE);
    EXPECT_THAT(SaTest::read_tensor(slots[0].gradient), ::testing::ElementsAre(0.0, 4.0));
}

/** @brief Tests that the reader refuses a key, naming the entry. */
TEST_F(Small_ZeroNonFinite, TheReaderRefusesAKey)
{
    const std::vector<Optim::ParameterSlot> slots{slot_of({0.0}, {1.0})};

    SA_EXPECT_FAILURE(Optim::make_zero_non_finite(backend.engine(), span_of(slots),
                                                  attributes(R"({"limit": 1.0})"), K_ENTRY),
                      StatusCode::InvalidDescription, "entry 0", "'limit'");
}
