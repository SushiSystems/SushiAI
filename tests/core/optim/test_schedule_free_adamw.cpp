/**************************************************************************/
/* test_schedule_free_adamw.cpp                                           */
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
 * @file test_schedule_free_adamw.cpp
 * @brief Tests ScheduleFreeAdamW against a double-precision reference, its average and its resume.
 * @author Mustafa Garip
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
#include <SushiAI/optim/composite_optimizer.hpp>
#include <SushiAI/optim/evaluation_weights.hpp>
#include <SushiAI/optim/lion.hpp>
#include <SushiAI/optim/schedule_free_adamw.hpp>
#include <SushiAI/optim/optimizer.hpp>
#include <SushiAI/optim/run_state.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>
#include <tolerance.hpp>

using namespace SushiAI;
using Optim::ScheduleFreeAdamW;
using Optim::ScheduleFreeAdamWOptions;
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief Bounds the error of a float32 value of order five after five updates. */
    constexpr double K_RUN_TOLERANCE = 256.0 * TestSupport::unit_roundoff<float>();

    /** @brief Holds the values the slot "weight" and the slot "bias" start at. */
    const std::vector<double> K_WEIGHT_START{3.0, 4.0};
    const std::vector<double> K_BIAS_START{0.5, -0.5};

    /** @brief Holds five gradients of two elements. */
    const std::vector<std::vector<double>> K_GRADIENTS{
        {0.5, -2.0}, {1.5, 0.25}, {-0.75, 4.0}, {2.0, -1.0}, {0.125, 3.0}};

    /** @brief Holds the rate of each of the five steps, which rises once and falls. */
    const std::vector<double> K_RATES{0.1, 0.2, 0.05, 0.05, 0.1};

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
    class Small_ScheduleFreeAdamW : public ::testing::Test
    {
        protected:
            /** @brief Returns "weight" holding @p weight and "bias" holding @p bias. */
            std::vector<Optim::ParameterSlot> make_slots(
                const std::vector<double>& weight = K_WEIGHT_START,
                const std::vector<double>& bias = K_BIAS_START)
            {
                std::vector<Optim::ParameterSlot> slots;
                slots.push_back(make_slot(backend, "weight", weight, true));
                slots.push_back(make_slot(backend, "bias", bias, false));
                return slots;
            }

            /** @brief Writes @p gradient to both slots and steps at @p rate. */
            void step(Optim::Optimizer& optimizer, const std::vector<double>& gradient,
                      double rate)
            {
                optimizer.set_learning_rate(rate);
                for (const Optim::ParameterSlot& slot : optimizer.parameters())
                    SaTest::write_tensor(slot.gradient, gradient);
                SA_EXPECT_OK(optimizer.step());
            }

            /** @brief Returns the parameter of slot @p index as doubles. */
            std::vector<double> parameter(Optim::Optimizer& optimizer, std::size_t index)
            {
                return SaTest::read_tensor(optimizer.parameters()[index].parameter);
            }

            /** @brief Copies the parameters and the run state of @p from into @p into. */
            void take_up(Optim::Optimizer& from, Optim::Optimizer& into)
            {
                for (std::size_t i = 0; i < from.parameters().size(); ++i)
                {
                    SushiBLAS::Tensor target = into.parameters()[i].parameter;
                    SaTest::write_tensor(target, parameter(from, i));
                }

                const Optim::RunState saved = SaTest::require_value(from.run_state());
                const Optim::RunState held = SaTest::require_value(into.run_state());
                ASSERT_EQ(saved.tensors.size(), held.tensors.size());
                for (std::size_t i = 0; i < saved.tensors.size(); ++i)
                {
                    SushiBLAS::Tensor target = held.tensors[i].tensor;
                    SaTest::write_tensor(target,
                                         SaTest::read_tensor(saved.tensors[i].tensor));
                }

                SA_EXPECT_OK(into.restore_scalars(saved.scalars));
            }

            /** @brief Holds the host adapter the optimizer allocates from and runs on. */
            HostExecutionBackend backend;
    };

    /** @brief Names one change to the default options and the refusal it earns. */
    struct OptionRow
    {
        const char* name;              /**< What the row is called in a test's name. */
        void (*change)(ScheduleFreeAdamWOptions&); /**< Changes one option of the defaults. */
        const char* needle;            /**< What the refusal says. */
    };

    /** @brief Checks each refused option without a backend. */
    class Small_ScheduleFreeAdamWOptions : public ::testing::TestWithParam<OptionRow>
    {
    };

    /** @brief Names a row's test by the row's own name. */
    std::string option_row_name(const ::testing::TestParamInfo<OptionRow>& info)
    {
        return info.param.name;
    }

    /** @brief Holds one slot of the reference in the paper's y and z, and its second moment. */
    struct ReferenceSlot
    {
        std::vector<double> y; /**< @brief Holds the trained weights. */
        std::vector<double> z; /**< @brief Holds the iterate of the plain step. */
        std::vector<double> v; /**< @brief Holds the second moment. */
        bool decays;           /**< @brief States whether the slot decays. */
    };

    /** @brief Returns a slot of the reference that starts at @p values. */
    ReferenceSlot reference_slot(const std::vector<double>& values, bool decays)
    {
        return ReferenceSlot{values, values, std::vector<double>(values.size(), 0.0), decays};
    }

    /**
     * @brief Applies the paper's update of step @p t, counted from 1, at @p rate to @p slot.
     * @param averaging The step's c.
     */
    void reference_update(ReferenceSlot& slot, const std::vector<double>& gradient,
                          std::uint64_t t, double rate, double averaging,
                          const ScheduleFreeAdamWOptions& options)
    {
        for (std::size_t i = 0; i < slot.y.size(); ++i)
        {
            slot.v[i] = options.beta2 * slot.v[i]
                      + (1.0 - options.beta2) * gradient[i] * gradient[i];
            const double corrected =
                slot.v[i] / (1.0 - std::pow(options.beta2, static_cast<double>(t)));
            double direction = gradient[i] / (std::sqrt(corrected) + options.eps);
            if (slot.decays)
                direction += options.weight_decay * slot.y[i];
            const double beta = options.beta1;
            slot.y[i] = (1.0 - averaging) * slot.y[i] + averaging * slot.z[i]
                      + rate * (beta * (1.0 - averaging) - 1.0) * direction;
            slot.z[i] -= rate * direction;
        }
    }

    /** @brief Returns the paper's averaged weights x of @p slot. */
    std::vector<double> reference_average(const ReferenceSlot& slot, double beta)
    {
        std::vector<double> x(slot.y.size());
        for (std::size_t i = 0; i < x.size(); ++i)
            x[i] = (slot.y[i] - (1.0 - beta) * slot.z[i]) / beta;
        return x;
    }

    /** @brief Returns the options of the runs: fast moments and a strong decay. */
    ScheduleFreeAdamWOptions run_options()
    {
        ScheduleFreeAdamWOptions options;
        options.beta2 = 0.5;
        options.weight_decay = 0.25;
        return options;
    }

    /**
     * @brief Runs the reference over the first @p steps of K_GRADIENTS, with c from the
     *        squared largest rate so far.
     */
    void reference_run(ReferenceSlot& weight, ReferenceSlot& bias, std::size_t steps,
                       const ScheduleFreeAdamWOptions& options)
    {
        double largest = 0.0;
        double sum = 0.0;
        for (std::size_t taken = 0; taken < steps; ++taken)
        {
            largest = std::max(largest, K_RATES[taken]);
            sum += largest * largest;
            const double averaging = largest * largest / sum;
            reference_update(weight, K_GRADIENTS[taken], taken + 1, K_RATES[taken], averaging,
                             options);
            reference_update(bias, K_GRADIENTS[taken], taken + 1, K_RATES[taken], averaging,
                             options);
        }
    }
} // namespace

/** @brief Tests that an option outside its range is refused by name. */
TEST_P(Small_ScheduleFreeAdamWOptions, AnOptionOutsideItsRangeIsRefused)
{
    ScheduleFreeAdamWOptions options;
    GetParam().change(options);

    SA_EXPECT_FAILURE(Optim::check_schedule_free_adamw_options(options), StatusCode::InvalidDescription,
                      GetParam().needle);
}

INSTANTIATE_TEST_SUITE_P(
    Rows, Small_ScheduleFreeAdamWOptions,
    ::testing::Values(
        OptionRow{"ABeta1OfZero", [](ScheduleFreeAdamWOptions& o) { o.beta1 = 0.0; }, "beta1"},
        OptionRow{"ABeta1OfOne", [](ScheduleFreeAdamWOptions& o) { o.beta1 = 1.0; }, "beta1"},
        OptionRow{"ABeta2OfOne", [](ScheduleFreeAdamWOptions& o) { o.beta2 = 1.0; }, "beta2"},
        OptionRow{"AnEpsOfZero", [](ScheduleFreeAdamWOptions& o) { o.eps = 0.0; }, "eps"}),
    option_row_name);

/** @brief Tests that five steps at changing rates end where the reference ends. */
TEST_F(Small_ScheduleFreeAdamW, FiveStepsEqualTheReference)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<ScheduleFreeAdamW> optimizer,
                            ScheduleFreeAdamW::make(backend, make_slots(), run_options()));
    ReferenceSlot weight = reference_slot(K_WEIGHT_START, true);
    ReferenceSlot bias = reference_slot(K_BIAS_START, false);

    for (std::size_t taken = 0; taken < K_GRADIENTS.size(); ++taken)
        step(*optimizer, K_GRADIENTS[taken], K_RATES[taken]);
    reference_run(weight, bias, K_GRADIENTS.size(), run_options());

    EXPECT_THAT(parameter(*optimizer, 0),
                ::testing::Pointwise(::testing::DoubleNear(K_RUN_TOLERANCE), weight.y));
    EXPECT_THAT(parameter(*optimizer, 1),
                ::testing::Pointwise(::testing::DoubleNear(K_RUN_TOLERANCE), bias.y));
}

/** @brief Tests that the evaluation weights are the average, and that leaving restores y. */
TEST_F(Small_ScheduleFreeAdamW, TheEvaluationWeightsAreTheAverageAndLeavingRestoresTheTrained)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<ScheduleFreeAdamW> optimizer,
                            ScheduleFreeAdamW::make(backend, make_slots(), run_options()));
    for (std::size_t taken = 0; taken < 3; ++taken)
        step(*optimizer, K_GRADIENTS[taken], K_RATES[taken]);
    ReferenceSlot weight = reference_slot(K_WEIGHT_START, true);
    ReferenceSlot bias = reference_slot(K_BIAS_START, false);
    reference_run(weight, bias, 3, run_options());
    const std::vector<double> trained = parameter(*optimizer, 0);
    Optim::EvaluationWeights* const average = optimizer->evaluation_weights();
    ASSERT_NE(average, nullptr);

    SA_EXPECT_OK(average->enter_evaluation(backend));
    const std::vector<double> evaluated = parameter(*optimizer, 0);
    SA_EXPECT_OK(average->leave_evaluation(backend));

    EXPECT_THAT(evaluated, ::testing::Pointwise(
                               ::testing::DoubleNear(K_RUN_TOLERANCE),
                               reference_average(weight, run_options().beta1)));
    EXPECT_EQ(parameter(*optimizer, 0), trained);
}

/** @brief Tests that a second entry and an exit without an entry are refused. */
TEST_F(Small_ScheduleFreeAdamW, AnEvaluationIsEnteredOnceAndLeftOnce)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<ScheduleFreeAdamW> optimizer,
                            ScheduleFreeAdamW::make(backend, make_slots()));
    Optim::EvaluationWeights& average = *optimizer->evaluation_weights();

    SA_EXPECT_FAILURE(average.leave_evaluation(backend), StatusCode::InvalidDescription);
    SA_EXPECT_OK(average.enter_evaluation(backend));
    SA_EXPECT_FAILURE(average.enter_evaluation(backend), StatusCode::InvalidDescription);
}

/** @brief Tests that a run resumed from its state ends bit for bit where it would have. */
TEST_F(Small_ScheduleFreeAdamW, AResumedRunIsBitIdentical)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<ScheduleFreeAdamW> whole,
                            ScheduleFreeAdamW::make(backend, make_slots(), run_options()));
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<ScheduleFreeAdamW> first,
                            ScheduleFreeAdamW::make(backend, make_slots(), run_options()));
    for (std::size_t taken = 0; taken < 2; ++taken)
    {
        step(*whole, K_GRADIENTS[taken], K_RATES[taken]);
        step(*first, K_GRADIENTS[taken], K_RATES[taken]);
    }

    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<ScheduleFreeAdamW> second,
                            ScheduleFreeAdamW::make(backend, make_slots(), run_options()));
    take_up(*first, *second);
    for (std::size_t taken = 2; taken < K_GRADIENTS.size(); ++taken)
    {
        step(*whole, K_GRADIENTS[taken], K_RATES[taken]);
        step(*second, K_GRADIENTS[taken], K_RATES[taken]);
    }

    EXPECT_EQ(parameter(*second, 0), parameter(*whole, 0));
    EXPECT_EQ(parameter(*second, 1), parameter(*whole, 1));
}

/** @brief Tests that the update is replay invariant. */
TEST_F(Small_ScheduleFreeAdamW, TheUpdateReplays)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<ScheduleFreeAdamW> optimizer,
                            ScheduleFreeAdamW::make(backend, make_slots()));

    EXPECT_TRUE(optimizer->is_replay_invariant());
}

/** @brief Tests that a composite evaluates with the average of each part that keeps one. */
TEST_F(Small_ScheduleFreeAdamW, ACompositeEvaluatesAndSavesPartByPart)
{
    std::vector<Optim::ParameterSlot> slots = make_slots();
    std::vector<std::unique_ptr<Optim::Optimizer>> parts;
    SA_ASSERT_OK_AND_ASSIGN(std::unique_ptr<ScheduleFreeAdamW> averaging,
                            ScheduleFreeAdamW::make(backend, {slots[0]}, run_options()));
    SA_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Optim::Lion> plain,
                            Optim::Lion::make(backend, {slots[1]}));
    parts.push_back(std::move(averaging));
    parts.push_back(std::move(plain));
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Optim::CompositeOptimizer> composite,
                            Optim::CompositeOptimizer::make(backend, std::move(slots),
                                                            std::move(parts)));

    SA_ASSERT_OK_AND_ASSIGN(const Optim::RunState state, composite->run_state());
    std::vector<std::string> names;
    for (const Optim::StateScalar& scalar : state.scalars)
        names.push_back(scalar.name);

    EXPECT_NE(composite->evaluation_weights(), nullptr);
    EXPECT_THAT(names, ::testing::Contains("part0.schedule_free.weight_sum"));
    EXPECT_THAT(names, ::testing::Contains("part0.schedule_free.rate_maximum"));
}
