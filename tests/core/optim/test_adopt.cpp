/**************************************************************************/
/* test_adopt.cpp                                                         */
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
 * @file test_adopt.cpp
 * @brief Tests ADOPT: the step that measures, the normalised step and its bound.
 * @author Mustafa Garip
 * @see tests/core/optim/test_adopt.md
 */

#include <algorithm>
#include <cmath>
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
#include <SushiAI/optim/adopt.hpp>
#include <SushiAI/optim/optimizer.hpp>
#include <SushiAI/optim/run_state.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>

#include <tolerance.hpp>

using namespace SushiAI;
using Optim::Adopt;
using Optim::AdoptOptions;
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief Holds the value every parameter element starts at. */
    constexpr double K_START = 1.0;

    /** @brief Bounds the error of a float32 value of order one after two updates. */
    constexpr double K_UPDATE_TOLERANCE = 8.0 * TestSupport::unit_roundoff<float>();

    /** @brief Bounds the error of a float32 value of order one after five updates. */
    constexpr double K_RUN_TOLERANCE = 64.0 * TestSupport::unit_roundoff<float>();

    /** @brief Provides the host backend and one slot "weight" whose gradient a case writes. */
    class Small_Adopt : public ::testing::Test
    {
        protected:
            /** @brief Returns one slot "weight" of @p elements that hold K_START. */
            std::vector<Optim::ParameterSlot> make_slots(int64_t elements, bool decays = true)
            {
                Result<SushiBLAS::Tensor> parameter =
                    allocate_tensor(backend.engine(), Shape{elements}, DType::Float32);
                Result<SushiBLAS::Tensor> gradient =
                    allocate_tensor(backend.engine(), Shape{elements}, DType::Float32);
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

            /** @brief Returns options with a rate of 0.1, which the cases' sums are written for. */
            static AdoptOptions tenth_rate()
            {
                AdoptOptions options;
                options.learning_rate = 0.1;
                return options;
            }

            /** @brief Writes @p gradient, steps @p optimizer and returns the parameter. */
            std::vector<double> step(Adopt& optimizer, const std::vector<double>& gradient)
            {
                SaTest::write_tensor(optimizer.parameters()[0].gradient, gradient);
                SA_EXPECT_OK(optimizer.step());
                return SaTest::read_tensor(optimizer.parameters()[0].parameter);
            }

            /** @brief Steps @p optimizer once per row of @p gradients; returns the parameter. */
            std::vector<double> run(Adopt& optimizer,
                                    const std::vector<std::vector<double>>& gradients)
            {
                std::vector<double> stepped;
                for (const std::vector<double>& gradient : gradients)
                    stepped = step(optimizer, gradient);
                return stepped;
            }

            /** @brief Returns the state tensor of @p optimizer at @p index, as doubles. */
            std::vector<double> state_values(Adopt& optimizer, std::size_t index)
            {
                const Optim::RunState state = SaTest::require_value(optimizer.run_state());
                return SaTest::read_tensor(state.tensors.at(index).tensor);
            }

            /** @brief Holds the host adapter the optimizer allocates from and runs on. */
            HostExecutionBackend backend;
    };

    /** @brief Names one change to the default options and the refusal it earns. */
    struct OptionRow
    {
        const char* name;              /**< What the row is called in a test's name. */
        void (*change)(AdoptOptions&); /**< Changes one option of the defaults. */
        const char* needle;            /**< What the refusal says. */
    };

    /** @brief Checks each refused option without a backend. */
    class Small_AdoptOptions : public ::testing::TestWithParam<OptionRow>
    {
    };

    /** @brief Names a row's test by the row's own name. */
    std::string option_row_name(const ::testing::TestParamInfo<OptionRow>& info)
    {
        return info.param.name;
    }

    /** @brief Holds one element's parameter and moments in the paper's spelling. */
    struct ReferenceElement
    {
        double theta = K_START; /**< @brief Holds the parameter. */
        double m = 0.0;         /**< @brief Holds the first moment. */
        double v = 0.0;         /**< @brief Holds the second moment. */
    };

    /**
     * @brief Applies update number @p taken + 1 of the paper's algorithm to @p element.
     * @param taken The updates already applied; 0 makes this the measuring one.
     */
    void reference_update(ReferenceElement& element, double gradient, std::uint64_t taken,
                          const AdoptOptions& options)
    {
        if (taken == 0)
        {
            element.v = gradient * gradient;
            return;
        }

        const double bound = std::pow(static_cast<double>(taken), 0.25);
        const double normed = std::clamp(
            gradient / std::max(std::sqrt(element.v), options.eps), -bound, bound);
        element.theta *= 1.0 - options.learning_rate * options.weight_decay;
        element.m = options.beta1 * element.m + (1.0 - options.beta1) * normed;
        element.theta -= options.learning_rate * element.m;
        element.v = options.beta2 * element.v + (1.0 - options.beta2) * gradient * gradient;
    }

    /** @brief Returns where the paper's algorithm leaves each element behind @p gradients. */
    std::vector<double> reference_run(const std::vector<std::vector<double>>& gradients,
                                      const AdoptOptions& options)
    {
        std::vector<ReferenceElement> elements(gradients.front().size());
        for (std::size_t taken = 0; taken < gradients.size(); ++taken)
            for (std::size_t index = 0; index < elements.size(); ++index)
                reference_update(elements[index], gradients[taken][index], taken, options);

        std::vector<double> parameters;
        for (const ReferenceElement& element : elements)
            parameters.push_back(element.theta);
        return parameters;
    }
} // namespace

/** @brief Tests that an option outside its range is refused by name. */
TEST_P(Small_AdoptOptions, AnOptionOutsideItsRangeIsRefused)
{
    AdoptOptions options;
    GetParam().change(options);

    SA_EXPECT_FAILURE(Optim::check_adopt_options(options), StatusCode::InvalidDescription,
                      GetParam().needle);
}

INSTANTIATE_TEST_SUITE_P(
    Rows, Small_AdoptOptions,
    ::testing::Values(OptionRow{"ABeta1OfOne", [](AdoptOptions& o) { o.beta1 = 1.0; }, "beta1"},
                      OptionRow{"ANegativeBeta1", [](AdoptOptions& o) { o.beta1 = -0.1; },
                                "beta1"},
                      OptionRow{"ABeta2OfOne", [](AdoptOptions& o) { o.beta2 = 1.0; }, "beta2"},
                      OptionRow{"ANegativeBeta2", [](AdoptOptions& o) { o.beta2 = -0.1; },
                                "beta2"},
                      OptionRow{"AnEpsOfZero", [](AdoptOptions& o) { o.eps = 0.0; }, "eps"}),
    option_row_name);

/** @brief Tests that the bound of the normalised gradient is the fourth root of the count. */
TEST(Small_AdoptClipBound, TheBoundIsTheFourthRootOfTheUpdatesTaken)
{
    EXPECT_DOUBLE_EQ(Optim::adopt_clip_bound(1), 1.0);
    EXPECT_DOUBLE_EQ(Optim::adopt_clip_bound(16), 2.0);
    EXPECT_DOUBLE_EQ(Optim::adopt_clip_bound(81), 3.0);
}

/** @brief Tests that the first step leaves the parameter where it was. */
TEST_F(Small_Adopt, TheFirstStepMovesNoParameter)
{
    AdoptOptions options = tenth_rate();
    options.weight_decay = 0.5;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Adopt> optimizer,
                            Adopt::make(backend, make_slots(3), options));

    const std::vector<double> stepped = step(*optimizer, {0.5, -2.0, 0.0});

    EXPECT_EQ(stepped, (std::vector<double>{K_START, K_START, K_START}));
}

/** @brief Tests that the first step writes the square of the gradient as the second moment. */
TEST_F(Small_Adopt, TheFirstStepKeepsTheSquareOfTheGradient)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Adopt> optimizer,
                            Adopt::make(backend, make_slots(3)));

    step(*optimizer, {0.5, -2.0, 0.0});

    EXPECT_EQ(state_values(*optimizer, 0), (std::vector<double>{0.0, 0.0, 0.0}));
    EXPECT_EQ(state_values(*optimizer, 1), (std::vector<double>{0.25, 4.0, 0.0}));
}

/** @brief Tests that the state tensors are the two moments of the slot, by name. */
TEST_F(Small_Adopt, TheStateIsTheTwoMomentsOfTheSlot)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Adopt> optimizer,
                            Adopt::make(backend, make_slots(1)));

    SA_ASSERT_OK_AND_ASSIGN(const Optim::RunState state, optimizer->run_state());

    ASSERT_EQ(state.tensors.size(), 2u);
    EXPECT_EQ(state.tensors[0].name, "weight.first_moment");
    EXPECT_EQ(state.tensors[1].name, "weight.second_moment");
}

/** @brief Tests that the second step divides its gradient by the size of the first. */
TEST_F(Small_Adopt, TheSecondStepDividesByTheRootOfTheMomentBeforeIt)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Adopt> optimizer,
                            Adopt::make(backend, make_slots(2), tenth_rate()));

    step(*optimizer, {2.0, 4.0});
    const std::vector<double> stepped = step(*optimizer, {1.0, -2.0});

    // 1 / 2 and -2 / 4 are 0.5 and -0.5, m is a tenth of each, and the rate is 0.1.
    EXPECT_THAT(stepped, ::testing::Pointwise(::testing::DoubleNear(K_UPDATE_TOLERANCE),
                                              std::vector<double>{0.995, 1.005}));
}

/** @brief Tests that the normalised gradient of the second step is held to one. */
TEST_F(Small_Adopt, TheNormalisedGradientIsHeldToTheBoundOfItsStep)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Adopt> optimizer,
                            Adopt::make(backend, make_slots(2), tenth_rate()));

    step(*optimizer, {0.5, 0.5});
    const std::vector<double> stepped = step(*optimizer, {4.0, -4.0});

    // 4 / 0.5 is 8, held to 1: m is 0.1 and the step 0.01.
    EXPECT_THAT(stepped, ::testing::Pointwise(::testing::DoubleNear(K_UPDATE_TOLERANCE),
                                              std::vector<double>{0.99, 1.01}));
}

/** @brief Tests that a second moment under the floor divides by the floor. */
TEST_F(Small_Adopt, ASecondMomentUnderTheFloorDividesByTheFloor)
{
    AdoptOptions options = tenth_rate();
    options.eps = 0.5;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Adopt> optimizer,
                            Adopt::make(backend, make_slots(1), options));

    step(*optimizer, {0.0});
    const std::vector<double> stepped = step(*optimizer, {0.25});

    // 0.25 / 0.5 is 0.5, m is 0.05 and the step 0.005.
    EXPECT_NEAR(stepped[0], 0.995, K_UPDATE_TOLERANCE);
}

/** @brief Tests that the second moment kept weighs the square by one minus beta2. */
TEST_F(Small_Adopt, TheSecondMomentKeepsOneMinusBeta2OfTheSquare)
{
    AdoptOptions options;
    options.beta2 = 0.75;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Adopt> optimizer,
                            Adopt::make(backend, make_slots(1), options));

    step(*optimizer, {2.0});
    step(*optimizer, {4.0});

    // 0.75 * 4 + 0.25 * 16
    EXPECT_NEAR(state_values(*optimizer, 1)[0], 7.0, K_UPDATE_TOLERANCE * 7.0);
}

/** @brief Tests that the decoupled decay shrinks the parameter on the second step. */
TEST_F(Small_Adopt, TheDecayShrinksTheParameterFromTheSecondStepOn)
{
    AdoptOptions options = tenth_rate();
    options.weight_decay = 0.5;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Adopt> optimizer,
                            Adopt::make(backend, make_slots(1), options));

    step(*optimizer, {2.0});
    const std::vector<double> stepped = step(*optimizer, {1.0});

    // 1 * (1 - 0.1 * 0.5) - 0.1 * 0.05
    EXPECT_NEAR(stepped[0], 0.945, K_UPDATE_TOLERANCE);
}

/** @brief Tests that a slot that does not decay takes the step alone. */
TEST_F(Small_Adopt, ASlotThatDoesNotDecayKeepsItsScale)
{
    AdoptOptions options = tenth_rate();
    options.weight_decay = 0.5;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Adopt> optimizer,
                            Adopt::make(backend, make_slots(1, false), options));

    step(*optimizer, {2.0});
    const std::vector<double> stepped = step(*optimizer, {1.0});

    EXPECT_NEAR(stepped[0], 0.995, K_UPDATE_TOLERANCE);
}

/** @brief Tests that decay_all decays a slot that states it does not decay. */
TEST_F(Small_Adopt, DecayAllDecaysASlotThatDoesNotDecay)
{
    AdoptOptions options = tenth_rate();
    options.weight_decay = 0.5;
    options.decay_all = true;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Adopt> optimizer,
                            Adopt::make(backend, make_slots(1, false), options));

    step(*optimizer, {2.0});
    const std::vector<double> stepped = step(*optimizer, {1.0});

    EXPECT_NEAR(stepped[0], 0.945, K_UPDATE_TOLERANCE);
}

/** @brief Tests that five steps end where the paper's algorithm ends in double precision. */
TEST_F(Small_Adopt, FiveStepsEqualThePapersSpelling)
{
    AdoptOptions options = tenth_rate();
    options.beta2 = 0.5;
    options.weight_decay = 0.25;
    const std::vector<std::vector<double>> gradients{
        {0.5, -2.0, 1.0}, {1.5, 0.25, -3.0}, {-0.75, 4.0, 0.5}, {2.0, -1.0, 6.0},
        {0.125, 3.0, -0.5}};
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Adopt> optimizer,
                            Adopt::make(backend, make_slots(3), options));

    const std::vector<double> stepped = run(*optimizer, gradients);

    EXPECT_THAT(stepped, ::testing::Pointwise(::testing::DoubleNear(K_RUN_TOLERANCE),
                                              reference_run(gradients, options)));
}

/** @brief Tests that the update is replay invariant. */
TEST_F(Small_Adopt, TheUpdateReplays)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Adopt> optimizer,
                            Adopt::make(backend, make_slots(1)));

    EXPECT_TRUE(optimizer->is_replay_invariant());
}
