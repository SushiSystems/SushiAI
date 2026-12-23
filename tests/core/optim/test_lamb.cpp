/**************************************************************************/
/* test_lamb.cpp                                                          */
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
 * @file test_lamb.cpp
 * @brief Tests LAMB against a double-precision reference, its trust ratio and its resume.
 * @author Mustafa Garip
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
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
#include <SushiAI/optim/lamb.hpp>
#include <SushiAI/optim/optimizer.hpp>
#include <SushiAI/optim/run_state.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>
#include <tolerance.hpp>

using namespace SushiAI;
using Optim::Lamb;
using Optim::LambOptions;
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief Bounds the error of a float32 value of order five after five updates. */
    constexpr double K_RUN_TOLERANCE = 256.0 * TestSupport::unit_roundoff<float>();

    /** @brief Holds the values a matrix-like slot and a vector-like slot start at. */
    const std::vector<double> K_WEIGHT_START{3.0, 4.0};
    const std::vector<double> K_BIAS_START{0.5, -0.5};

    /** @brief Returns one slot @p name that holds @p values. */
    Optim::ParameterSlot make_slot(ExecutionBackend& backend, const char* name,
                                   const std::vector<double>& values, bool decays)
    {
        const Shape shape{static_cast<int64_t>(values.size())};
        Result<SushiBLAS::Tensor> parameter =
            allocate_tensor(backend.engine(), shape, DType::Float32);
        Result<SushiBLAS::Tensor> gradient =
            allocate_tensor(backend.engine(), shape, DType::Float32);
        EXPECT_TRUE(parameter.status().is_ok());
        EXPECT_TRUE(gradient.status().is_ok());
        SaTest::write_tensor(parameter.value(), values);
        return Optim::ParameterSlot{name, std::move(parameter).value(),
                                    std::move(gradient).value(), decays};
    }

    /** @brief Provides the host backend and the slots "weight", which decays, and "bias". */
    class Small_Lamb : public ::testing::Test
    {
        protected:
            /** @brief Returns "weight" holding @p weight and "bias" holding K_BIAS_START. */
            std::vector<Optim::ParameterSlot> make_slots(
                const std::vector<double>& weight = K_WEIGHT_START)
            {
                std::vector<Optim::ParameterSlot> slots;
                slots.push_back(make_slot(backend, "weight", weight, true));
                slots.push_back(make_slot(backend, "bias", K_BIAS_START, false));
                return slots;
            }

            /** @brief Writes @p gradient to both slots, steps and returns "weight". */
            std::vector<double> step(Lamb& optimizer, const std::vector<double>& gradient)
            {
                for (const Optim::ParameterSlot& slot : optimizer.parameters())
                    SaTest::write_tensor(slot.gradient, gradient);
                SA_EXPECT_OK(optimizer.step());
                return parameter(optimizer, 0);
            }

            /** @brief Returns the parameter of slot @p index as doubles. */
            std::vector<double> parameter(Lamb& optimizer, std::size_t index)
            {
                return SaTest::read_tensor(optimizer.parameters()[index].parameter);
            }

            /** @brief Holds the host adapter the optimizer allocates from and runs on. */
            HostExecutionBackend backend;
    };

    /** @brief Names one change to the default options and the refusal it earns. */
    struct OptionRow
    {
        const char* name;             /**< What the row is called in a test's name. */
        void (*change)(LambOptions&); /**< Changes one option of the defaults. */
        const char* needle;           /**< What the refusal says. */
    };

    /** @brief Checks each refused option without a backend. */
    class Small_LambOptions : public ::testing::TestWithParam<OptionRow>
    {
    };

    /** @brief Names a row's test by the row's own name. */
    std::string option_row_name(const ::testing::TestParamInfo<OptionRow>& info)
    {
        return info.param.name;
    }

    /** @brief Holds one slot of the reference: the parameter and both moments. */
    struct ReferenceSlot
    {
        std::vector<double> theta; /**< @brief Holds the parameter. */
        std::vector<double> m;     /**< @brief Holds the first moment. */
        std::vector<double> v;     /**< @brief Holds the second moment. */
        bool decays;               /**< @brief States whether the slot decays and is scaled. */
    };

    /** @brief Returns the Euclidean norm of @p values. */
    double norm_of(const std::vector<double>& values)
    {
        double sum = 0.0;
        for (const double value : values)
            sum += value * value;
        return std::sqrt(sum);
    }

    /** @brief Applies update number @p t, counted from 1, of LAMB to @p slot. */
    void reference_update(ReferenceSlot& slot, const std::vector<double>& gradient,
                          std::uint64_t t, const LambOptions& options)
    {
        const double first = 1.0 - std::pow(options.beta1, static_cast<double>(t));
        const double second = 1.0 - std::pow(options.beta2, static_cast<double>(t));
        std::vector<double> direction(slot.theta.size());
        for (std::size_t i = 0; i < slot.theta.size(); ++i)
        {
            slot.m[i] = options.beta1 * slot.m[i] + (1.0 - options.beta1) * gradient[i];
            slot.v[i] = options.beta2 * slot.v[i]
                      + (1.0 - options.beta2) * gradient[i] * gradient[i];
            direction[i] = slot.m[i] / first / (std::sqrt(slot.v[i] / second) + options.eps);
            if (slot.decays)
                direction[i] += options.weight_decay * slot.theta[i];
        }

        double ratio = 1.0;
        if (slot.decays)
        {
            const double ceiling = options.weight_norm_ceiling.value_or(
                std::numeric_limits<double>::infinity());
            const double weight =
                std::clamp(norm_of(slot.theta), options.weight_norm_floor, ceiling);
            const double step = norm_of(direction);
            if (weight > 0.0 && step > 0.0)
                ratio = weight / step;
        }

        for (std::size_t i = 0; i < slot.theta.size(); ++i)
            slot.theta[i] -= options.learning_rate * ratio * direction[i];
    }

    /** @brief Returns the options of the five-step runs: fast moments and a strong decay. */
    LambOptions run_options()
    {
        LambOptions options;
        options.learning_rate = 0.1;
        options.beta2 = 0.5;
        options.weight_decay = 0.25;
        return options;
    }

    /** @brief Holds five gradients of two elements. */
    const std::vector<std::vector<double>> K_GRADIENTS{
        {0.5, -2.0}, {1.5, 0.25}, {-0.75, 4.0}, {2.0, -1.0}, {0.125, 3.0}};
} // namespace

/** @brief Tests that an option outside its range is refused by name. */
TEST_P(Small_LambOptions, AnOptionOutsideItsRangeIsRefused)
{
    LambOptions options;
    GetParam().change(options);

    SA_EXPECT_FAILURE(Optim::check_lamb_options(options), StatusCode::InvalidDescription,
                      GetParam().needle);
}

INSTANTIATE_TEST_SUITE_P(
    Rows, Small_LambOptions,
    ::testing::Values(
        OptionRow{"ABeta1OfOne", [](LambOptions& o) { o.beta1 = 1.0; }, "beta1"},
        OptionRow{"ANegativeBeta2", [](LambOptions& o) { o.beta2 = -0.1; }, "beta2"},
        OptionRow{"AnEpsOfZero", [](LambOptions& o) { o.eps = 0.0; }, "eps"},
        OptionRow{"ANegativeFloor", [](LambOptions& o) { o.weight_norm_floor = -1.0; },
                  "weight_norm_floor"},
        OptionRow{"ACeilingUnderTheFloor",
                  [](LambOptions& o)
                  {
                      o.weight_norm_floor = 2.0;
                      o.weight_norm_ceiling = 1.0;
                  },
                  "weight_norm_ceiling"}),
    option_row_name);

/** @brief Tests that five steps end where the reference ends in double precision. */
TEST_F(Small_Lamb, FiveStepsEqualTheReference)
{
    const LambOptions options = run_options();
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Lamb> optimizer,
                            Lamb::make(backend, make_slots(), options));
    ReferenceSlot weight{K_WEIGHT_START, {0.0, 0.0}, {0.0, 0.0}, true};
    ReferenceSlot bias{K_BIAS_START, {0.0, 0.0}, {0.0, 0.0}, false};

    for (std::size_t taken = 0; taken < K_GRADIENTS.size(); ++taken)
    {
        step(*optimizer, K_GRADIENTS[taken]);
        reference_update(weight, K_GRADIENTS[taken], taken + 1, options);
        reference_update(bias, K_GRADIENTS[taken], taken + 1, options);
    }

    EXPECT_THAT(parameter(*optimizer, 0),
                ::testing::Pointwise(::testing::DoubleNear(K_RUN_TOLERANCE), weight.theta));
    EXPECT_THAT(parameter(*optimizer, 1),
                ::testing::Pointwise(::testing::DoubleNear(K_RUN_TOLERANCE), bias.theta));
}

/** @brief Tests that the first step is the rate times the weight norm along the direction. */
TEST_F(Small_Lamb, TheStepIsAsLongAsTheRateTimesTheWeightNorm)
{
    LambOptions options;
    options.learning_rate = 0.01;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Lamb> optimizer,
                            Lamb::make(backend, make_slots(), options));

    const std::vector<double> stepped = step(*optimizer, {1.0, -1.0});

    // The norm of (3, 4) is 5, and the direction is (1, -1) over the square root of 2.
    const double length = 0.05 / std::sqrt(2.0);
    EXPECT_THAT(stepped, ::testing::Pointwise(::testing::DoubleNear(K_RUN_TOLERANCE),
                                              std::vector<double>{3.0 - length, 4.0 + length}));
}

/** @brief Tests that a slot that does not decay takes Adam's step, with a ratio of 1. */
TEST_F(Small_Lamb, ASlotThatDoesNotDecayKeepsARatioOfOne)
{
    LambOptions options;
    options.learning_rate = 0.01;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Lamb> optimizer,
                            Lamb::make(backend, make_slots(), options));

    step(*optimizer, {1.0, -1.0});

    EXPECT_THAT(parameter(*optimizer, 1),
                ::testing::Pointwise(::testing::DoubleNear(K_RUN_TOLERANCE),
                                     std::vector<double>{0.49, -0.49}));
}

/** @brief Tests that the ceiling and the floor bound the weight norm the ratio uses. */
TEST_F(Small_Lamb, TheClampBoundsTheWeightNormOfTheRatio)
{
    LambOptions options;
    options.learning_rate = 0.01;
    options.weight_norm_ceiling = 1.0;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Lamb> ceiled,
                            Lamb::make(backend, make_slots(), options));
    options.weight_norm_ceiling.reset();
    options.weight_norm_floor = 10.0;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Lamb> floored,
                            Lamb::make(backend, make_slots(), options));

    const std::vector<double> short_step = step(*ceiled, {1.0, -1.0});
    const std::vector<double> long_step = step(*floored, {1.0, -1.0});

    const double unit = 0.01 / std::sqrt(2.0);
    EXPECT_NEAR(short_step[0], 3.0 - unit, K_RUN_TOLERANCE);
    EXPECT_NEAR(long_step[0], 3.0 - 10.0 * unit, K_RUN_TOLERANCE);
}

/** @brief Tests that a zero gradient on zero moments moves nothing and divides by no zero. */
TEST_F(Small_Lamb, AZeroDirectionMovesNothing)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Lamb> optimizer,
                            Lamb::make(backend, make_slots()));

    const std::vector<double> stepped = step(*optimizer, {0.0, 0.0});

    EXPECT_EQ(stepped, K_WEIGHT_START);
}

/** @brief Tests that a run resumed from its state ends bit for bit where it would have. */
TEST_F(Small_Lamb, AResumedRunIsBitIdentical)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Lamb> whole,
                            Lamb::make(backend, make_slots(), run_options()));
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Lamb> first,
                            Lamb::make(backend, make_slots(), run_options()));
    for (std::size_t taken = 0; taken < 2; ++taken)
    {
        step(*whole, K_GRADIENTS[taken]);
        step(*first, K_GRADIENTS[taken]);
    }

    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Lamb> second,
                            Lamb::make(backend, make_slots(parameter(*first, 0)),
                                       run_options()));
    SaTest::write_tensor(second->parameters()[1].parameter, parameter(*first, 1));
    SA_ASSERT_OK_AND_ASSIGN(const Optim::RunState saved, first->run_state());
    SA_ASSERT_OK_AND_ASSIGN(const Optim::RunState taken_up, second->run_state());
    ASSERT_EQ(saved.tensors.size(), taken_up.tensors.size());
    for (std::size_t i = 0; i < saved.tensors.size(); ++i)
    {
        SushiBLAS::Tensor target = taken_up.tensors[i].tensor;
        SaTest::write_tensor(target, SaTest::read_tensor(saved.tensors[i].tensor));
    }
    SA_EXPECT_OK(second->restore_scalars(saved.scalars));
    for (std::size_t taken = 2; taken < K_GRADIENTS.size(); ++taken)
    {
        step(*whole, K_GRADIENTS[taken]);
        step(*second, K_GRADIENTS[taken]);
    }

    EXPECT_EQ(parameter(*second, 0), parameter(*whole, 0));
    EXPECT_EQ(parameter(*second, 1), parameter(*whole, 1));
}

/** @brief Tests that the update is replay invariant. */
TEST_F(Small_Lamb, TheUpdateReplays)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Lamb> optimizer,
                            Lamb::make(backend, make_slots()));

    EXPECT_TRUE(optimizer->is_replay_invariant());
}
