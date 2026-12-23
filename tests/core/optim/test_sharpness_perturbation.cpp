/**************************************************************************/
/* test_sharpness_perturbation.cpp                                        */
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
 * @file test_sharpness_perturbation.cpp
 * @brief Tests SharpnessPerturbation: the perturbation SAM adds and its exact restore.
 * @author Mustafa Garip
 * @see tests/core/optim/test_sharpness_perturbation.md
 */

#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <string>
#include <vector>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <SushiRuntime/report/run_report.hpp>
#include <SushiAI/execution/host_execution_backend.hpp>
#include <SushiAI/execution/step_tasks.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/step_recording.hpp>
#include <SushiAI/optim/parameter_slot.hpp>
#include <SushiAI/optim/sharpness_perturbation.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>
#include <tolerance.hpp>
#include "named_slots.hpp"

using namespace SushiAI;
using Optim::SharpnessOptions;
using Optim::SharpnessPerturbation;
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief Bounds the error of a few float32 operations on values of order one. */
    constexpr double K_TOLERANCE = 32.0 * TestSupport::unit_roundoff<float>();

    /** @brief Provides the host backend and two slots with stated weights and gradients. */
    class Small_SharpnessPerturbation : public ::testing::Test
    {
        protected:
            /** @brief Returns a slot of the values @p weights and the gradients @p gradients. */
            Optim::ParameterSlot slot_of(const std::string& name, std::vector<double> weights,
                                         std::vector<double> gradients)
            {
                Optim::ParameterSlot slot = OptimTest::make_named_slot(
                    backend, name, {static_cast<int64_t>(weights.size())});
                SaTest::write_tensor(slot.parameter, weights);
                SaTest::write_tensor(slot.gradient, gradients);
                return slot;
            }

            /** @brief Records the ascent of @p perturbation and runs it once. */
            void ascend(SharpnessPerturbation& perturbation)
            {
                SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<StepTasks> tasks,
                                        backend.make_tasks());
                const Graph::StepRecording recording(tasks->recorder(),
                                                     tasks->runtime_recorder());
                SA_EXPECT_OK(perturbation.ascent().record_into_step(recording));
                SushiRuntime::RunReport report;
                SA_EXPECT_OK(tasks->replay(report));
            }

            /** @brief The host backend the slots are allocated on. */
            HostExecutionBackend backend;
    };

    /** @brief Returns a matcher for values within K_TOLERANCE of @p expected. */
    auto near(const std::vector<double>& expected)
    {
        return ::testing::Pointwise(::testing::DoubleNear(K_TOLERANCE), expected);
    }
} // namespace

/** @brief Tests that the ascent adds rho times the gradient over the norm of all slots. */
TEST_F(Small_SharpnessPerturbation, AscentAddsRhoTimesTheNormalisedGradient)
{
    const std::vector<Optim::ParameterSlot> slots = {
        slot_of("a", {1.0, 1.0}, {3.0, 0.0}), slot_of("b", {1.0, 1.0}, {0.0, 4.0})};
    SharpnessOptions options;
    options.rho = 0.5;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<SharpnessPerturbation> perturbation,
                            SharpnessPerturbation::make(backend, slots, options));

    ascend(*perturbation);

    EXPECT_THAT(SaTest::read_tensor(slots[0].parameter), near({1.3, 1.0}));
    EXPECT_THAT(SaTest::read_tensor(slots[1].parameter), near({1.0, 1.4}));
}

/** @brief Tests that an adaptive ascent weighs each element's step by its squared magnitude. */
TEST_F(Small_SharpnessPerturbation, AnAdaptiveAscentScalesByTheWeightMagnitude)
{
    const std::vector<Optim::ParameterSlot> slots = {
        slot_of("a", {2.0, -1.0}, {1.0, 2.0}), slot_of("b", {0.5}, {4.0})};
    SharpnessOptions options;
    options.rho = 0.1;
    options.adaptive = true;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<SharpnessPerturbation> perturbation,
                            SharpnessPerturbation::make(backend, slots, options));
    const double unit = 0.1 / std::sqrt(12.0);

    ascend(*perturbation);

    EXPECT_THAT(SaTest::read_tensor(slots[0].parameter),
                near({2.0 + 4.0 * unit, -1.0 + 2.0 * unit}));
    EXPECT_THAT(SaTest::read_tensor(slots[1].parameter), near({0.5 + unit}));
}

/** @brief Tests that a restore copies back the exact weights the ascent kept. */
TEST_F(Small_SharpnessPerturbation, ARestoreCopiesTheKeptWeightsBitForBit)
{
    const std::vector<Optim::ParameterSlot> slots = {
        slot_of("a", {0.1, -7.3, 1e-3}, {0.3, 0.2, -0.9})};
    const std::vector<double> before = SaTest::read_tensor(slots[0].parameter);
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<SharpnessPerturbation> perturbation,
                            SharpnessPerturbation::make(backend, slots, SharpnessOptions{}));
    ascend(*perturbation);

    SA_EXPECT_OK(perturbation->restore_now(backend));

    EXPECT_EQ(SaTest::read_tensor(slots[0].parameter), before);
}

/** @brief Tests that an overflowed gradient perturbs no weight. */
TEST_F(Small_SharpnessPerturbation, AnOverflowedGradientPerturbsNothing)
{
    const double inf = std::numeric_limits<double>::infinity();
    const std::vector<Optim::ParameterSlot> slots = {slot_of("a", {1.0, 2.0}, {inf, 1.0})};
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<SharpnessPerturbation> perturbation,
                            SharpnessPerturbation::make(backend, slots, SharpnessOptions{}));

    ascend(*perturbation);

    EXPECT_EQ(SaTest::read_tensor(slots[0].parameter), (std::vector<double>{1.0, 2.0}));
}

/** @brief Tests that a radius that is not positive is refused. */
TEST_F(Small_SharpnessPerturbation, ARadiusOfZeroIsRefused)
{
    SharpnessOptions options;
    options.rho = 0.0;

    SA_EXPECT_FAILURE(Optim::check_sharpness_options(options), StatusCode::InvalidDescription,
                      "rho");
}

/** @brief Tests that a perturbation of no slot is refused. */
TEST_F(Small_SharpnessPerturbation, NoSlotIsRefused)
{
    SA_EXPECT_FAILURE(SharpnessPerturbation::make(backend, {}, SharpnessOptions{}),
                      StatusCode::InvalidDescription, "at least one");
}
