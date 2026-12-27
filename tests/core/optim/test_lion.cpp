/**************************************************************************/
/* test_lion.cpp                                                          */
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
 * @file test_lion.cpp
 * @brief Tests the options Lion refuses and the sign step, decay and momentum of its update.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <SushiAI/allocation/allocation.hpp>
#include <SushiAI/execution/host_execution_backend.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/optim/lion.hpp>
#include <SushiAI/optim/optimizer.hpp>
#include <SushiAI/optim/run_state.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>
#include <tolerance.hpp>

using namespace SushiAI;
using Optim::Lion;
using Optim::LionOptions;
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief Holds the value every parameter element starts at. */
    constexpr double K_START = 1.0;

    /** @brief Bounds the error of a float32 value of order one after two updates. */
    constexpr double K_UPDATE_TOLERANCE = 8.0 * TestSupport::unit_roundoff<float>();

    /** @brief Provides the host backend and one slot "weight" whose gradient a case writes. */
    class Small_Lion : public ::testing::Test
    {
        protected:
            /** @brief Returns one slot "weight" of @p elements that hold K_START. */
            std::vector<Optim::ParameterSlot> make_slots(int64_t elements, bool decays = true,
                                                         DType dtype = DType::Float32)
            {
                Result<SushiBLAS::Tensor> parameter =
                    allocate_tensor(backend.engine(), Shape{elements}, dtype);
                Result<SushiBLAS::Tensor> gradient =
                    allocate_tensor(backend.engine(), Shape{elements}, dtype);
                EXPECT_TRUE(parameter.status().is_ok());
                EXPECT_TRUE(gradient.status().is_ok());
                SaTest::write_tensor(
                    parameter.value(),
                    std::vector<double>(static_cast<std::size_t>(elements), K_START));
                std::vector<Optim::ParameterSlot> slots;
                slots.push_back(Optim::ParameterSlot{"weight", std::move(parameter).value(),
                                                     std::move(gradient).value(), decays});
                return slots;
            }

            /** @brief Writes @p gradient, steps @p optimizer and returns the parameter. */
            std::vector<double> step(Lion& optimizer, const std::vector<double>& gradient)
            {
                SaTest::write_tensor(optimizer.parameters()[0].gradient, gradient);
                SA_EXPECT_OK(optimizer.step());
                return SaTest::read_tensor(optimizer.parameters()[0].parameter);
            }

            /** @brief Holds the host adapter the optimizer allocates from and runs on. */
            HostExecutionBackend backend;
    };

    /** @brief Names one change to the default options and the refusal it earns. */
    struct OptionRow
    {
        const char* name;              /**< What the row is called in a test's name. */
        void (*change)(LionOptions&);  /**< Changes one option of the defaults. */
        const char* needle;            /**< What the refusal says. */
    };

    /** @brief Checks each refused option without a backend. */
    class Small_LionOptions : public ::testing::TestWithParam<OptionRow>
    {
    };

    /** @brief Names a row's test by the row's own name. */
    std::string option_row_name(const ::testing::TestParamInfo<OptionRow>& info)
    {
        return info.param.name;
    }
} // namespace

/** @brief Tests that a coefficient outside [0, 1) is refused by name. */
TEST_P(Small_LionOptions, ACoefficientOutsideItsRangeIsRefused)
{
    LionOptions options;
    GetParam().change(options);

    SA_EXPECT_FAILURE(Optim::check_lion_options(options), StatusCode::InvalidDescription,
                      GetParam().needle, "[0, 1)");
}

INSTANTIATE_TEST_SUITE_P(
    Rows, Small_LionOptions,
    ::testing::Values(OptionRow{"ABeta1OfOne", [](LionOptions& o) { o.beta1 = 1.0; }, "beta1"},
                      OptionRow{"ANegativeBeta1", [](LionOptions& o) { o.beta1 = -0.1; }, "beta1"},
                      OptionRow{"ABeta2OfOne", [](LionOptions& o) { o.beta2 = 1.0; }, "beta2"},
                      OptionRow{"ANegativeBeta2", [](LionOptions& o) { o.beta2 = -0.1; },
                                "beta2"}),
    option_row_name);

/** @brief Tests that a float64 slot is stepped by the rate in double. */
TEST_F(Small_Lion, AFloat64SlotStepsWithinRoundoffsOfDouble)
{
    LionOptions options;
    options.learning_rate = 0.1;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Lion> optimizer,
                            Lion::make(backend, make_slots(2, true, DType::Float64), options));

    const std::vector<double> stepped = step(*optimizer, {0.5, -2.0});

    constexpr double K_DOUBLE_TOLERANCE = 8.0 * TestSupport::unit_roundoff<double>();
    EXPECT_THAT(stepped, ::testing::Pointwise(::testing::DoubleNear(K_DOUBLE_TOLERANCE),
                                              std::vector<double>{0.9, 1.1}));
}

/** @brief Tests that every element steps by the rate against the sign of its gradient. */
TEST_F(Small_Lion, TheFirstStepIsTheRateAgainstTheSignOfTheGradient)
{
    LionOptions options;
    options.learning_rate = 0.01;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Lion> optimizer,
                            Lion::make(backend, make_slots(3), options));

    const std::vector<double> stepped = step(*optimizer, {0.5, -2.0, 0.0});

    EXPECT_THAT(stepped, ::testing::Pointwise(::testing::DoubleNear(K_UPDATE_TOLERANCE),
                                              std::vector<double>{0.99, 1.01, 1.0}));
}

/** @brief Tests that the sign is taken of the interpolation, which the momentum can decide. */
TEST_F(Small_Lion, TheMomentumDecidesTheSignAgainstASmallGradient)
{
    LionOptions options;
    options.learning_rate = 0.01;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Lion> optimizer,
                            Lion::make(backend, make_slots(1), options));

    step(*optimizer, {1.0});
    const std::vector<double> stepped = step(*optimizer, {-0.05});

    // m = 0.01 after the first step, so 0.9 * 0.01 + 0.1 * -0.05 = 0.004 is positive.
    EXPECT_NEAR(stepped[0], 0.98, K_UPDATE_TOLERANCE);
}

/** @brief Tests that the momentum kept weighs the gradient by one minus beta2. */
TEST_F(Small_Lion, TheMomentumKeepsOneMinusBeta2OfTheGradient)
{
    LionOptions options;
    options.beta2 = 0.75;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Lion> optimizer,
                            Lion::make(backend, make_slots(2), options));

    step(*optimizer, {2.0, -4.0});

    SA_ASSERT_OK_AND_ASSIGN(const Optim::RunState state, optimizer->run_state());
    ASSERT_EQ(state.tensors.size(), 1u);
    EXPECT_EQ(state.tensors[0].name, "weight.momentum");
    EXPECT_THAT(SaTest::read_tensor(state.tensors[0].tensor),
                ::testing::Pointwise(::testing::DoubleNear(K_UPDATE_TOLERANCE),
                                     std::vector<double>{0.5, -1.0}));
}

/** @brief Tests that the decoupled decay shrinks the parameter before the sign step. */
TEST_F(Small_Lion, TheDecayShrinksTheParameterBeforeTheStep)
{
    LionOptions options;
    options.learning_rate = 0.01;
    options.weight_decay = 0.5;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Lion> optimizer,
                            Lion::make(backend, make_slots(1), options));

    const std::vector<double> stepped = step(*optimizer, {1.0});

    // 1 * (1 - 0.01 * 0.5) - 0.01
    EXPECT_NEAR(stepped[0], 0.985, K_UPDATE_TOLERANCE);
}

/** @brief Tests that a slot that does not decay takes the sign step alone. */
TEST_F(Small_Lion, ASlotThatDoesNotDecayKeepsItsScale)
{
    LionOptions options;
    options.learning_rate = 0.01;
    options.weight_decay = 0.5;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Lion> optimizer,
                            Lion::make(backend, make_slots(1, false), options));

    const std::vector<double> stepped = step(*optimizer, {1.0});

    EXPECT_NEAR(stepped[0], 0.99, K_UPDATE_TOLERANCE);
}

/** @brief Tests that decay_all decays a slot that states it does not decay. */
TEST_F(Small_Lion, DecayAllDecaysASlotThatDoesNotDecay)
{
    LionOptions options;
    options.learning_rate = 0.01;
    options.weight_decay = 0.5;
    options.decay_all = true;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Lion> optimizer,
                            Lion::make(backend, make_slots(1, false), options));

    const std::vector<double> stepped = step(*optimizer, {1.0});

    EXPECT_NEAR(stepped[0], 0.985, K_UPDATE_TOLERANCE);
}

/** @brief Tests that the update is replay invariant. */
TEST_F(Small_Lion, TheUpdateReplays)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Lion> optimizer,
                            Lion::make(backend, make_slots(1)));

    EXPECT_TRUE(optimizer->is_replay_invariant());
}
