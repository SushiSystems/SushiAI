/**************************************************************************/
/* test_lr_finder.cpp                                                     */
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
 * @file test_lr_finder.cpp
 * @brief Tests the sweep of a range test and the finder that restores what the sweep changed.
 * @author Mustafa Garip
 * @see tests/layers/train/test_lr_finder.md
 */

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiRuntime/core/span.hpp>

#include <SushiAI/execution/host_execution_backend.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/optim/optimizer.hpp>
#include <SushiAI/optim/parameter_slot.hpp>
#include <SushiAI/optim/run_state.hpp>
#include <SushiAI/optim/run_state_keeper.hpp>
#include <SushiAI/optim/sgd.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>
#include <SushiAI/train/loss_curve.hpp>
#include <SushiAI/train/lr_finder.hpp>
#include <SushiAI/train/rate_sweep.hpp>
#include <SushiAI/train/sweep_step.hpp>

#include "sweep_fakes.hpp"

using namespace SushiAI;
using SweepTest::ScalarKeeper;
using SweepTest::ScriptedStep;
using Train::LRFinder;
using Train::RateSweepOptions;
using Train::SweepCurve;

namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief Holds the rate the optimizer of a finder case is made with. */
    constexpr double K_OWN_RATE = 0.03125;

    /**
     * @brief Returns a sweep of five steps from 2^-8 to 1 whose smoothed loss is the loss
     *        itself and which ends at four times its lowest loss.
     */
    RateSweepOptions plain_sweep()
    {
        RateSweepOptions options;
        options.min_rate = 0.00390625;
        options.max_rate = 1.0;
        options.steps = 5;
        options.smoothing = 0.0;
        options.stop_factor = 4.0;
        return options;
    }

    /** @brief Returns the loss of every point of @p curve, in order. */
    std::vector<double> losses_of(const SweepCurve& curve)
    {
        std::vector<double> losses;

        for (const Train::SweepPoint& point : curve.points)
            losses.push_back(point.loss);

        return losses;
    }

    /** @brief Returns the rate of every point of @p curve, in order. */
    std::vector<double> rates_of(const SweepCurve& curve)
    {
        std::vector<double> rates;

        for (const Train::SweepPoint& point : curve.points)
            rates.push_back(point.rate);

        return rates;
    }

    /** @brief Names a loss that is no finite number. */
    struct BrokenLossRow
    {
        const char* name; /**< What the row is called in a test's name. */
        double loss;      /**< The loss of the second step. */
    };

    /** @brief Provides the rows of the losses that end a sweep without a point. */
    class Small_SweepRatesBrokenLoss : public ::testing::TestWithParam<BrokenLossRow>
    {

    };

    /** @brief Returns the name of a broken loss row. */
    std::string broken_loss_row_name(const ::testing::TestParamInfo<BrokenLossRow>& info)
    {
        return info.param.name;
    }

    /**
     * @class DescendingStep
     * @brief Steps an SGD over one slot with a fixed gradient and counts on a keeper, as a
     *        training step moves weights, momentum and the state of others.
     */
    class DescendingStep final : public Train::SweepStep
    {
        public:
            /**
             * @brief Builds the step over the three, which outlive it.
             * @param fails_at The call, from 0, that fails behind its update; none when it is
             *                 past every call.
             */
            DescendingStep(Optim::Optimizer& optimizer, const Optim::ParameterSlot& slot,
                           ScalarKeeper& keeper,
                           std::size_t fails_at = static_cast<std::size_t>(-1))
                : optimizer_(&optimizer), gradient_(slot.gradient), keeper_(&keeper),
                  fails_at_(fails_at)
            {

            }

            /** @brief Sets @p rate, steps along the gradient (1, -1) and counts the call. */
            [[nodiscard]] Result<double> run(double rate) noexcept override
            {
                optimizer_->set_learning_rate(rate);
                SaTest::write_tensor(gradient_, std::vector<double>{1.0, -1.0});
                SA_TRY(optimizer_->step());
                ++keeper_->count;
                SA_FAIL_IF(calls_++ == fails_at_, StatusCode::DeviceFailed,
                           "the descending step failed behind its update");

                return 2.0;
            }

        private:
            Optim::Optimizer* optimizer_; /**< The optimizer stepped. */
            SushiBLAS::Tensor gradient_;  /**< The gradient of its slot. */
            ScalarKeeper* keeper_;        /**< The keeper counted on. */
            std::size_t fails_at_;        /**< The call that fails. */
            std::size_t calls_ = 0;       /**< The calls so far. */
    };

    /** @brief Provides an SGD with momentum over one slot, a keeper and the state of both. */
    class FinderCase : public ::testing::Test
    {
        protected:
            /** @brief Builds the slot, the optimizer at K_OWN_RATE and a keeper counting 3. */
            void SetUp() override
            {
                slot = SweepTest::make_pair_slot(backend);
                Optim::SGDOptions options;
                options.learning_rate = K_OWN_RATE;
                options.momentum = 0.5;
                SA_ASSERT_OK_AND_ASSIGN(
                    optimizer,
                    Optim::SGD::make(backend, std::vector<Optim::ParameterSlot>{slot}, options));
                keeper.count = 3;
                keepers = {&keeper};
                state = {slot.parameter};
            }

            /** @brief Runs @p finder over @p step with the state and the keeper of the case. */
            Result<SweepCurve> run(const LRFinder& finder, Train::SweepStep& step)
            {
                return finder.run(
                    *optimizer, step,
                    SushiRuntime::span<const SushiBLAS::Tensor>(state.data(), state.size()),
                    SushiRuntime::span<Optim::RunStateKeeper* const>(keepers.data(),
                                                                     keepers.size()));
            }

            /** @brief Returns the values of the momentum buffer of the optimizer. */
            std::vector<double> momentum()
            {
                const Optim::RunState kept = SaTest::require_value(optimizer->run_state());
                return SaTest::read_tensor(kept.tensors.at(0).tensor);
            }

            HostExecutionBackend backend;                /**< The host adapter of the case. */
            Optim::ParameterSlot slot;                   /**< The slot "weight". */
            std::unique_ptr<Optim::SGD> optimizer;       /**< The optimizer over it. */
            ScalarKeeper keeper;                         /**< Another keeper of run state. */
            std::vector<Optim::RunStateKeeper*> keepers; /**< The keeper, as a finder takes it. */
            std::vector<SushiBLAS::Tensor> state;        /**< The parameter of the slot. */
    };

    /** @brief Provides the case to the tests that return. */
    class Small_LRFinder : public FinderCase
    {

    };

    /** @brief Provides the case to the tests that stop the process. */
    class Medium_LRFinderFatal : public FinderCase
    {

    };
} // namespace

/** @brief Tests that every step runs at the rate of its place in the sweep. */
TEST(Small_SweepRates, EveryStepRunsAtTheRateOfItsPlace)
{
    ScriptedStep step({1.0, 1.0, 1.0, 1.0, 1.0});

    SA_ASSERT_OK_AND_ASSIGN(const SweepCurve curve, Train::sweep_rates(plain_sweep(), step));

    ASSERT_EQ(step.rates.size(), 5u);
    EXPECT_EQ(step.rates[0], 0.00390625);
    EXPECT_DOUBLE_EQ(step.rates[1], 0.015625);
    EXPECT_DOUBLE_EQ(step.rates[2], 0.0625);
    EXPECT_DOUBLE_EQ(step.rates[3], 0.25);
    EXPECT_EQ(step.rates[4], 1.0);
    EXPECT_EQ(rates_of(curve), step.rates);
    EXPECT_FALSE(curve.ended_early);
}

/** @brief Tests that a point holds the loss of its step and the smoothed loss behind it. */
TEST(Small_SweepRates, APointHoldsTheLossAndItsSmoothedValue)
{
    RateSweepOptions options = plain_sweep();
    options.smoothing = 0.5;
    ScriptedStep step({4.0, 2.0, 8.0, 1.0, 1.0});

    SA_ASSERT_OK_AND_ASSIGN(const SweepCurve curve, Train::sweep_rates(options, step));

    ASSERT_EQ(curve.points.size(), 5u);
    EXPECT_EQ(losses_of(curve), (std::vector<double>{4.0, 2.0, 8.0, 1.0, 1.0}));
    EXPECT_DOUBLE_EQ(curve.points[0].smoothed, 4.0);
    EXPECT_DOUBLE_EQ(curve.points[1].smoothed, 2.0 / 0.75);
    EXPECT_DOUBLE_EQ(curve.points[2].smoothed, 5.0 / 0.875);
}

/** @brief Tests that a loss above the stop factor times the lowest ends the sweep behind it. */
TEST(Small_SweepRates, ALossAboveTheStopFactorEndsTheSweepBehindItsPoint)
{
    ScriptedStep step({2.0, 1.0, 3.0, 4.5, 1.0});

    SA_ASSERT_OK_AND_ASSIGN(const SweepCurve curve, Train::sweep_rates(plain_sweep(), step));

    EXPECT_EQ(losses_of(curve), (std::vector<double>{2.0, 1.0, 3.0, 4.5}));
    EXPECT_TRUE(curve.ended_early);
    EXPECT_EQ(step.rates.size(), 4u);
}

/** @brief Tests that a loss at the stop factor times the lowest goes on. */
TEST(Small_SweepRates, ALossAtTheStopFactorGoesOn)
{
    ScriptedStep step({1.0, 4.0, 1.0, 1.0, 1.0});

    SA_ASSERT_OK_AND_ASSIGN(const SweepCurve curve, Train::sweep_rates(plain_sweep(), step));

    EXPECT_EQ(curve.points.size(), 5u);
    EXPECT_FALSE(curve.ended_early);
}

/** @brief Tests that a lowest loss of zero or below never ends the sweep. */
TEST(Small_SweepRates, ALowestLossOfZeroOrBelowNeverEndsTheSweep)
{
    ScriptedStep step({-1.0, 5.0, 100.0, 0.0, 50.0});

    SA_ASSERT_OK_AND_ASSIGN(const SweepCurve curve, Train::sweep_rates(plain_sweep(), step));

    EXPECT_EQ(curve.points.size(), 5u);
    EXPECT_FALSE(curve.ended_early);
}

/** @brief Tests that a loss that is no finite number ends the sweep and is no point. */
TEST_P(Small_SweepRatesBrokenLoss, ALossThatIsNotFiniteEndsTheSweepWithoutAPoint)
{
    ScriptedStep step({2.0, GetParam().loss, 1.0, 1.0, 1.0});

    SA_ASSERT_OK_AND_ASSIGN(const SweepCurve curve, Train::sweep_rates(plain_sweep(), step));

    EXPECT_EQ(losses_of(curve), (std::vector<double>{2.0}));
    EXPECT_TRUE(curve.ended_early);
    EXPECT_EQ(step.rates.size(), 2u);
}

INSTANTIATE_TEST_SUITE_P(
    Rows, Small_SweepRatesBrokenLoss,
    ::testing::Values(BrokenLossRow{"NoNumber", std::numeric_limits<double>::quiet_NaN()},
                      BrokenLossRow{"Infinity", std::numeric_limits<double>::infinity()}),
    broken_loss_row_name);

/** @brief Tests that a step that fails ends the sweep with its failure. */
TEST(Small_SweepRates, AFailedStepEndsTheSweepWithItsFailure)
{
    ScriptedStep step({1.0, 1.0, 1.0, 1.0, 1.0}, 2);

    SA_EXPECT_FAILURE(Train::sweep_rates(plain_sweep(), step), StatusCode::DeviceFailed,
                      "the scripted step failed at call 2");
    EXPECT_EQ(step.rates.size(), 3u);
}

/** @brief Tests that options outside their range are refused before any step runs. */
TEST(Small_SweepRates, OptionsOutsideTheirRangeAreRefusedBeforeAnyStep)
{
    RateSweepOptions options = plain_sweep();
    options.steps = 1;
    ScriptedStep step({});

    SA_EXPECT_FAILURE(Train::sweep_rates(options, step), StatusCode::InvalidDescription,
                      "'steps' is 1");
    EXPECT_TRUE(step.rates.empty());
}

/** @brief Tests that a finder is not made from options outside their range. */
TEST(Small_LRFinderOptions, MakeRefusesOptionsOutsideTheirRange)
{
    RateSweepOptions options;
    options.min_rate = -1.0;

    SA_EXPECT_FAILURE(LRFinder::make(options), StatusCode::InvalidDescription,
                      "'min_rate' is -1");
}

/** @brief Tests that a finder keeps the options it was made with. */
TEST(Small_LRFinderOptions, AFinderKeepsItsOptions)
{
    SA_ASSERT_OK_AND_ASSIGN(const LRFinder finder, LRFinder::make(plain_sweep()));

    EXPECT_EQ(finder.options().steps, 5);
    EXPECT_EQ(finder.options().min_rate, 0.00390625);
}

/** @brief Tests that the finder returns the curve the sweep over its step measures. */
TEST_F(Small_LRFinder, TheFinderReturnsTheCurveOfItsStep)
{
    SA_ASSERT_OK_AND_ASSIGN(const LRFinder finder, LRFinder::make(plain_sweep()));
    ScriptedStep step({3.0, 2.0, 1.0, 2.0, 3.0});

    SA_ASSERT_OK_AND_ASSIGN(const SweepCurve curve, run(finder, step));

    EXPECT_EQ(losses_of(curve), (std::vector<double>{3.0, 2.0, 1.0, 2.0, 3.0}));
    EXPECT_EQ(rates_of(curve), step.rates);
}

/** @brief Tests that the weights, the momentum, the counts and the rate are as before a sweep. */
TEST_F(Small_LRFinder, TheStateIsAsItWasBehindTheSweep)
{
    SA_ASSERT_OK_AND_ASSIGN(const LRFinder finder, LRFinder::make(plain_sweep()));
    const std::vector<double> momentum_before = momentum();
    DescendingStep step(*optimizer, slot, keeper);

    SA_ASSERT_OK_AND_ASSIGN(const SweepCurve curve, run(finder, step));

    EXPECT_EQ(curve.points.size(), 5u);
    EXPECT_EQ(SaTest::read_tensor(slot.parameter), (std::vector<double>{1.0, 1.0}));
    EXPECT_EQ(momentum(), momentum_before);
    EXPECT_EQ(optimizer->step_count(), 0u);
    EXPECT_EQ(optimizer->learning_rate(), K_OWN_RATE);
    EXPECT_EQ(keeper.count, 3u);
}

/** @brief Tests that the step the finder restores from has moved the weights and the counts. */
TEST_F(Small_LRFinder, TheStepOfTheCaseMovesWhatTheFinderRestores)
{
    DescendingStep step(*optimizer, slot, keeper);

    SA_ASSERT_OK_AND_ASSIGN(const double loss, step.run(0.25));

    EXPECT_EQ(loss, 2.0);
    EXPECT_EQ(SaTest::read_tensor(slot.parameter), (std::vector<double>{0.75, 1.25}));
    EXPECT_EQ(momentum(), (std::vector<double>{1.0, -1.0}));
    EXPECT_EQ(optimizer->step_count(), 1u);
    EXPECT_EQ(keeper.count, 4u);
}

/** @brief Tests that a sweep whose step fails still restores what it changed. */
TEST_F(Small_LRFinder, AFailedStepStillRestoresTheState)
{
    SA_ASSERT_OK_AND_ASSIGN(const LRFinder finder, LRFinder::make(plain_sweep()));
    const std::vector<double> momentum_before = momentum();
    DescendingStep step(*optimizer, slot, keeper, 1);

    SA_EXPECT_FAILURE(run(finder, step), StatusCode::DeviceFailed,
                      "the descending step failed behind its update");

    EXPECT_EQ(SaTest::read_tensor(slot.parameter), (std::vector<double>{1.0, 1.0}));
    EXPECT_EQ(momentum(), momentum_before);
    EXPECT_EQ(optimizer->step_count(), 0u);
    EXPECT_EQ(optimizer->learning_rate(), K_OWN_RATE);
    EXPECT_EQ(keeper.count, 3u);
}

/** @brief Tests that a null keeper stops the process. */
TEST_F(Medium_LRFinderFatal, ANullKeeperIsFatal)
{
    SA_ASSERT_OK_AND_ASSIGN(const LRFinder finder, LRFinder::make(plain_sweep()));
    ScriptedStep step({});
    keepers = {nullptr};

    SA_EXPECT_FATAL((void)run(finder, step), "null run state keeper");
}
