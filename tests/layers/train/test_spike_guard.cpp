/**************************************************************************/
/* test_spike_guard.cpp                                                   */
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
 * @file test_spike_guard.cpp
 * @brief Tests SpikeGuard: which losses it calls spikes and when it ends a run.
 * @author Mustafa Garip
 * @see tests/layers/train/test_spike_guard.md
 */

#include <cstdint>
#include <limits>

#include <gtest/gtest.h>

#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/train/spike_guard.hpp>

using namespace SushiAI;
using Train::LossVerdict;
using Train::SpikeGuard;
using Train::SpikeGuardOptions;

namespace
{
    /** @brief Holds a loss that is no number. */
    constexpr double K_NAN = std::numeric_limits<double>::quiet_NaN();

    /**
     * @brief Returns options whose moments the cases work by hand: a decay of one half and
     *        a limit two deviations above the mean, judged from the third loss on.
     */
    SpikeGuardOptions hand_options()
    {
        SpikeGuardOptions options;
        options.sigma_threshold = 2.0;
        options.decay = 0.5;
        options.warmup_steps = 2;
        options.max_consecutive = 2;
        return options;
    }

    /** @brief Returns a guard that has taken the losses 1 and 3: a mean of 2, a deviation of 1. */
    SpikeGuard warmed_guard()
    {
        SpikeGuard guard = Test::require_value(SpikeGuard::make(hand_options()));
        (void)guard.observe(1.0);
        (void)guard.observe(3.0);
        return guard;
    }
} // namespace

/** @brief Tests that the moments follow the healthy losses as the header's update states. */
TEST(Small_SpikeGuard, TheMomentsFollowTheHealthyLosses)
{
    const SpikeGuard guard = warmed_guard();

    EXPECT_DOUBLE_EQ(guard.mean(), 2.0);
    EXPECT_DOUBLE_EQ(guard.deviation(), 1.0);
}

/** @brief Tests that a loss above the mean plus the threshold of deviations is a spike. */
TEST(Small_SpikeGuard, ALossAboveTheLimitIsASpike)
{
    SpikeGuard guard = warmed_guard();

    const LossVerdict verdict = guard.observe(4.5);

    EXPECT_EQ(verdict, LossVerdict::Spike);
    EXPECT_EQ(guard.consecutive(), 1);
}

/** @brief Tests that a loss at the limit is healthy. */
TEST(Small_SpikeGuard, ALossAtTheLimitIsHealthy)
{
    SpikeGuard guard = warmed_guard();

    const LossVerdict verdict = guard.observe(4.0);

    EXPECT_EQ(verdict, LossVerdict::Healthy);
}

/** @brief Tests that a loss far below the mean is healthy. */
TEST(Small_SpikeGuard, ALossBelowTheMeanIsHealthy)
{
    SpikeGuard guard = warmed_guard();

    const LossVerdict verdict = guard.observe(-100.0);

    EXPECT_EQ(verdict, LossVerdict::Healthy);
}

/** @brief Tests that a spike leaves the mean and the deviation as they were. */
TEST(Small_SpikeGuard, ASpikeDoesNotEnterTheMoments)
{
    SpikeGuard guard = warmed_guard();

    (void)guard.observe(1000.0);

    EXPECT_DOUBLE_EQ(guard.mean(), 2.0);
    EXPECT_DOUBLE_EQ(guard.deviation(), 1.0);
}

/** @brief Tests that a loss during the warm-up is healthy however large it is. */
TEST(Small_SpikeGuard, ALargeLossInTheWarmupIsHealthy)
{
    SA_ASSERT_OK_AND_ASSIGN(SpikeGuard guard, SpikeGuard::make(hand_options()));
    (void)guard.observe(1.0);

    const LossVerdict verdict = guard.observe(1000.0);

    EXPECT_EQ(verdict, LossVerdict::Healthy);
}

/** @brief Tests that the first loss is healthy when the options ask for no warm-up. */
TEST(Small_SpikeGuard, TheFirstLossIsHealthyWithNoWarmup)
{
    SpikeGuardOptions options = hand_options();
    options.warmup_steps = 0;
    SA_ASSERT_OK_AND_ASSIGN(SpikeGuard guard, SpikeGuard::make(options));

    const LossVerdict verdict = guard.observe(1000.0);

    EXPECT_EQ(verdict, LossVerdict::Healthy);
    EXPECT_DOUBLE_EQ(guard.mean(), 1000.0);
}

/** @brief Tests that a loss that is no number is a spike even during the warm-up. */
TEST(Small_SpikeGuard, ALossThatIsNotFiniteIsASpikeInTheWarmup)
{
    SA_ASSERT_OK_AND_ASSIGN(SpikeGuard guard, SpikeGuard::make(hand_options()));

    const LossVerdict verdict = guard.observe(K_NAN);

    EXPECT_EQ(verdict, LossVerdict::Spike);
    EXPECT_EQ(guard.consecutive(), 1);
}

/** @brief Tests that a healthy loss clears the count of spikes in a row. */
TEST(Small_SpikeGuard, AHealthyLossClearsTheCountOfSpikes)
{
    SpikeGuard guard = warmed_guard();
    (void)guard.observe(K_NAN);

    (void)guard.observe(2.0);

    EXPECT_EQ(guard.consecutive(), 0);
    EXPECT_FALSE(guard.should_stop());
}

/** @brief Tests that the run stops once the limit of spikes in a row is reached. */
TEST(Small_SpikeGuard, TheRunStopsAtTheLimitOfSpikesInARow)
{
    SpikeGuard guard = warmed_guard();

    (void)guard.observe(K_NAN);
    const bool stops_after_one = guard.should_stop();
    (void)guard.observe(K_NAN);

    EXPECT_FALSE(stops_after_one);
    EXPECT_TRUE(guard.should_stop());
}

/** @brief Tests that a threshold of zero deviations is refused. */
TEST(Small_SpikeGuard, AThresholdOfZeroIsRefused)
{
    SpikeGuardOptions options = hand_options();
    options.sigma_threshold = 0.0;

    SA_EXPECT_FAILURE(SpikeGuard::make(options), StatusCode::InvalidDescription,
                      "'sigma_threshold'");
}

/** @brief Tests that a decay of one, which would freeze the moments, is refused. */
TEST(Small_SpikeGuard, ADecayOfOneIsRefused)
{
    SpikeGuardOptions options = hand_options();
    options.decay = 1.0;

    SA_EXPECT_FAILURE(SpikeGuard::make(options), StatusCode::InvalidDescription, "'decay'",
                      "(0, 1)");
}

/** @brief Tests that a negative warm-up is refused. */
TEST(Small_SpikeGuard, ANegativeWarmupIsRefused)
{
    SpikeGuardOptions options = hand_options();
    options.warmup_steps = -1;

    SA_EXPECT_FAILURE(SpikeGuard::make(options), StatusCode::InvalidDescription,
                      "'warmup_steps'", "-1");
}

/** @brief Tests that a limit of no spike in a row is refused. */
TEST(Small_SpikeGuard, ALimitOfNoSpikeIsRefused)
{
    SpikeGuardOptions options = hand_options();
    options.max_consecutive = 0;

    SA_EXPECT_FAILURE(SpikeGuard::make(options), StatusCode::InvalidDescription,
                      "'max_consecutive'", "0");
}
