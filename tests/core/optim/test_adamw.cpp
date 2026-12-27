/**************************************************************************/
/* test_adamw.cpp                                                         */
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
 * @file test_adamw.cpp
 * @brief Tests what the AdamW options refuse, the state AdamW starts from and its first update.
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
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/optim/adamw.hpp>
#include <SushiAI/optim/optimizer.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>
#include <tolerance.hpp>

using namespace SushiAI;
using Optim::AdamW;
using Optim::AdamWOptions;
using Optim::check_adamw_options;
using Optim::check_moment_index;

namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief Holds the value every parameter element starts at. */
    constexpr double K_START = 1.0;

    /** @brief Holds the step size of the update case. */
    constexpr double K_RATE = 0.1;

    /**
     * @brief Bounds the absolute error of a float32 value of order one after one update; 32 unit
     * roundoffs of float, the smallest power of two that covers 1e-6.
     */
    constexpr double K_UPDATE_TOLERANCE = 32.0 * TestSupport::unit_roundoff<float>();

    /** @brief Bounds a float32 value of order one after five updates, each within one bound. */
    constexpr double K_RUN_TOLERANCE = 5.0 * K_UPDATE_TOLERANCE;

    /** @brief Bounds the same error of a float64 value, whose scalars are doubles too. */
    constexpr double K_DOUBLE_RUN_TOLERANCE = 5.0 * 32.0 * TestSupport::unit_roundoff<double>();

    /** @brief Holds the gradient of the one parameter; signs and sizes differ per element. */
    const std::vector<double> K_GRADIENT{2.0, -3.0, 0.5};

    /** @brief Provides the host backend and one parameter slot of K_GRADIENT. */
    class Small_AdamW : public ::testing::Test
    {
        protected:
            /** @brief Returns one slot "weight" of K_START with the gradient K_GRADIENT. */
            std::vector<Optim::ParameterSlot> make_slots()
            {
                const int64_t elements = static_cast<int64_t>(K_GRADIENT.size());
                Result<SushiBLAS::Tensor> parameter =
                    allocate_tensor(backend.engine(), Shape{elements}, DType::Float32);
                Result<SushiBLAS::Tensor> gradient =
                    allocate_tensor(backend.engine(), Shape{elements}, DType::Float32);
                EXPECT_TRUE(parameter.status().is_ok());
                EXPECT_TRUE(gradient.status().is_ok());

                SaTest::write_tensor(parameter.value(),
                                     std::vector<double>(K_GRADIENT.size(), K_START));
                SaTest::write_tensor(gradient.value(), K_GRADIENT);

                std::vector<Optim::ParameterSlot> slots;
                slots.push_back(Optim::ParameterSlot{"weight", std::move(parameter).value(),
                                                     std::move(gradient).value()});
                return slots;
            }

            /** @brief Returns one slot "weight" that holds @p start, with a gradient of zeros. */
            std::vector<Optim::ParameterSlot> make_slots_of(const std::vector<double>& start,
                                                            DType dtype = DType::Float32)
            {
                const int64_t elements = static_cast<int64_t>(start.size());
                Result<SushiBLAS::Tensor> parameter =
                    allocate_tensor(backend.engine(), Shape{elements}, dtype);
                Result<SushiBLAS::Tensor> gradient =
                    allocate_tensor(backend.engine(), Shape{elements}, dtype);
                EXPECT_TRUE(parameter.status().is_ok());
                EXPECT_TRUE(gradient.status().is_ok());

                SaTest::write_tensor(parameter.value(), start);
                SaTest::write_tensor(gradient.value(), std::vector<double>(start.size(), 0.0));

                std::vector<Optim::ParameterSlot> slots;
                slots.push_back(Optim::ParameterSlot{"weight", std::move(parameter).value(),
                                                     std::move(gradient).value()});
                return slots;
            }

            /** @brief Steps @p optimizer once per row of @p gradients; returns the parameter. */
            std::vector<double> run(AdamW& optimizer,
                                    const std::vector<std::vector<double>>& gradients)
            {
                for (const std::vector<double>& gradient : gradients)
                {
                    SaTest::write_tensor(optimizer.parameters()[0].gradient, gradient);
                    SA_EXPECT_OK(optimizer.step());
                }
                return SaTest::read_tensor(optimizer.parameters()[0].parameter);
            }

            /** @brief Holds the host adapter the optimizer allocates from and runs on. */
            HostExecutionBackend backend;
    };

    /** @brief Returns options with the rate K_RATE and the weight decay @p weight_decay. */
    AdamWOptions stepping(double weight_decay)
    {
        AdamWOptions options;
        options.learning_rate = K_RATE;
        options.weight_decay = weight_decay;
        return options;
    }

    /** @brief Holds the parameters the five-step cases start from; the signs differ. */
    const std::vector<double> K_RUN_START{1.0, -1.0, 0.5, -2.0};

    /** @brief Holds the gradients of the five-step cases; each element changes sign. */
    const std::vector<std::vector<double>> K_RUN_GRADIENTS{
        {2.0, -3.0, 0.5, 1.0},  {-0.5, -3.0, 0.5, -2.0}, {1.5, 2.0, -4.0, 0.25},
        {-1.0, -0.5, 1.0, 3.0}, {0.75, 4.0, -0.25, -1.5}};

    /** @brief Holds one run of AdamW in double precision, in the spelling of its papers. */
    struct ReferenceRun
    {
        AdamWOptions options;      /**< @brief Holds the options of the run. */
        std::vector<double> theta; /**< @brief Holds the parameters. */
        std::vector<double> m;     /**< @brief Holds the first moments. */
        std::vector<double> v;     /**< @brief Holds the second moments. */
    };

    /** @brief Applies update number @p t, counted from 1, of @p gradient to @p run. */
    void reference_update(ReferenceRun& run, const std::vector<double>& gradient, int t)
    {
        const AdamWOptions& o = run.options;
        const std::size_t count = run.theta.size();
        double agreeing = 0.0;
        for (std::size_t i = 0; i < count; ++i)
        {
            run.m[i] = o.beta1 * run.m[i] + (1.0 - o.beta1) * gradient[i];
            run.v[i] = o.beta2 * run.v[i] + (1.0 - o.beta2) * gradient[i] * gradient[i];
            agreeing += run.m[i] * gradient[i] > 0.0 ? 1.0 : 0.0;
        }

        const double share = std::max(agreeing / static_cast<double>(count), 1e-3);
        for (std::size_t i = 0; i < count; ++i)
        {
            const double kept = !o.cautious ? 1.0
                              : run.m[i] * gradient[i] > 0.0 ? 1.0 / share : 0.0;
            const double direction = run.m[i] / (1.0 - std::pow(o.beta1, t)) * kept
                                   / (std::sqrt(run.v[i] / (1.0 - std::pow(o.beta2, t))) + o.eps);
            const bool decays = !o.cautious_weight_decay || direction * run.theta[i] >= 0.0;
            const double decay = decays ? o.weight_decay * run.theta[i] : 0.0;
            run.theta[i] -= o.learning_rate * (direction + decay);
        }
    }

    /** @brief Returns where the reference leaves K_RUN_START behind K_RUN_GRADIENTS. */
    std::vector<double> reference_run(const AdamWOptions& options)
    {
        ReferenceRun run{options, K_RUN_START, std::vector<double>(K_RUN_START.size(), 0.0),
                         std::vector<double>(K_RUN_START.size(), 0.0)};
        for (std::size_t step = 0; step < K_RUN_GRADIENTS.size(); ++step)
            reference_update(run, K_RUN_GRADIENTS[step], static_cast<int>(step) + 1);
        return run.theta;
    }

    /** @brief Names one choice of the two cautious options. */
    struct CautionRow
    {
        const char* name;           /**< @brief Names the row in the test name. */
        bool cautious;              /**< @brief Holds AdamWOptions::cautious. */
        bool cautious_weight_decay; /**< @brief Holds AdamWOptions::cautious_weight_decay. */
    };

    /** @brief Runs once per choice of the two cautious options. */
    class Small_AdamWCaution : public Small_AdamW,
                               public ::testing::WithParamInterface<CautionRow>
    {
        protected:
            /** @brief Returns options of the rate 0.1 and a decay of 0.5 with the row's choice. */
            static AdamWOptions row_options()
            {
                AdamWOptions options = stepping(0.5);
                options.cautious = GetParam().cautious;
                options.cautious_weight_decay = GetParam().cautious_weight_decay;
                return options;
            }
    };

    /** @brief Names one kernel and whether its update replays. */
    struct KernelRow
    {
        Optim::UpdateKernel kernel; /**< The kernel the options ask for. */
        bool replays;               /**< Whether the update is replay invariant. */
    };

    /** @brief Provides the host backend to each kernel row. */
    class Small_AdamWKernel : public Small_AdamW,
                              public ::testing::WithParamInterface<KernelRow>
    {
    };

    /** @brief Names one option set and what its refusal must say. */
    struct OptionRow
    {
        AdamWOptions options;      /**< The options the check is handed. */
        std::string first_phrase;  /**< The key the refusal names. */
        std::string second_phrase; /**< The rest of the refusal. */
    };

    /** @brief Returns the default options with beta1 set to @p value. */
    AdamWOptions with_beta1(double value)
    {
        AdamWOptions options;
        options.beta1 = value;
        return options;
    }

    /** @brief Returns the default options with beta2 set to @p value. */
    AdamWOptions with_beta2(double value)
    {
        AdamWOptions options;
        options.beta2 = value;
        return options;
    }

    /** @brief Returns the options of the separate kernel with one cautious option set. */
    AdamWOptions separate_with(bool cautious, bool cautious_weight_decay)
    {
        AdamWOptions options;
        options.kernel = Optim::UpdateKernel::Separate;
        options.cautious = cautious;
        options.cautious_weight_decay = cautious_weight_decay;
        return options;
    }

    /** @brief Returns the default options with eps set to @p value. */
    AdamWOptions with_eps(double value)
    {
        AdamWOptions options;
        options.eps = value;
        return options;
    }

    /** @brief Provides one row of options the check refuses. */
    class Small_AdamWOptions : public ::testing::TestWithParam<OptionRow>
    {
    };
} // namespace

/** @brief Tests that the update replays only with the fused kernel. */
TEST_P(Small_AdamWKernel, TheReplayFollowsTheKernel)
{
    AdamWOptions options;
    options.kernel = GetParam().kernel;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<AdamW> optimizer,
                            AdamW::make(backend, make_slots(), options));

    EXPECT_EQ(optimizer->is_replay_invariant(), GetParam().replays);
}

INSTANTIATE_TEST_SUITE_P(Rows, Small_AdamWKernel,
                         ::testing::Values(KernelRow{Optim::UpdateKernel::Fused, true},
                                           KernelRow{Optim::UpdateKernel::Separate, false}));

/** @brief Tests that a decay outside [0, 1) and a floor that is not positive are refused. */
TEST_P(Small_AdamWOptions, TheCheckRefusesOptionsOutsideTheirRange)
{
    SA_EXPECT_FAILURE(check_adamw_options(GetParam().options), StatusCode::InvalidDescription,
                      GetParam().first_phrase, GetParam().second_phrase);
}

INSTANTIATE_TEST_SUITE_P(Rows, Small_AdamWOptions,
                         ::testing::Values(OptionRow{with_beta1(1.0), "beta1", "[0, 1)"},
                                           OptionRow{with_beta2(-0.1), "beta2", "[0, 1)"},
                                           OptionRow{with_eps(0.0), "eps", "must be positive"},
                                           OptionRow{separate_with(true, false), "'cautious'",
                                                     "fused kernel"},
                                           OptionRow{separate_with(false, true),
                                                     "'cautious_weight_decay'",
                                                     "fused kernel"}));

/** @brief Tests that make() refuses the options the check refuses, before it allocates. */
TEST_F(Small_AdamW, MakeRunsTheOptionsCheck)
{
    SA_EXPECT_FAILURE(AdamW::make(backend, make_slots(), with_beta1(1.0)),
                      StatusCode::InvalidDescription, "beta1", "[0, 1)");
}

/** @brief Tests that both moments of a new optimizer hold zeros. */
TEST_F(Small_AdamW, TheMomentsStartAtZero)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<AdamW> optimizer,
                            AdamW::make(backend, make_slots()));
    const std::vector<double> zeros(K_GRADIENT.size(), 0.0);

    EXPECT_EQ(SaTest::read_tensor(optimizer->first_moment(0)), zeros);
    EXPECT_EQ(SaTest::read_tensor(optimizer->second_moment(0)), zeros);
}

/** @brief Tests that the bias-corrected first step moves each element by the rate. */
TEST_F(Small_AdamW, TheFirstStepMovesEachElementByTheRate)
{
    AdamWOptions options;
    options.learning_rate = K_RATE;
    options.weight_decay = 0.0;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<AdamW> optimizer,
                            AdamW::make(backend, make_slots(), options));
    const SushiBLAS::Tensor parameter = optimizer->parameters()[0].parameter;

    SA_EXPECT_OK(optimizer->step());

    EXPECT_THAT(SaTest::read_tensor(parameter),
                ::testing::Pointwise(::testing::DoubleNear(K_UPDATE_TOLERANCE),
                                     std::vector<double>{K_START - K_RATE, K_START + K_RATE,
                                                         K_START - K_RATE}));
}

/** @brief Tests that the first step leaves the first moment at (1 - beta1) times the gradient. */
TEST_F(Small_AdamW, TheFirstStepFillsTheFirstMoment)
{
    AdamWOptions options;
    options.weight_decay = 0.0;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<AdamW> optimizer,
                            AdamW::make(backend, make_slots(), options));

    SA_EXPECT_OK(optimizer->step());

    EXPECT_THAT(SaTest::read_tensor(optimizer->first_moment(0)),
                ::testing::Pointwise(::testing::DoubleNear(K_UPDATE_TOLERANCE),
                                     std::vector<double>{0.2, -0.3, 0.05}));
}

/** @brief Tests that a moment index past the last parameter is refused with both counts. */
TEST(Small_AdamWMomentIndex, AnIndexPastTheLastParameterIsRefusedWithBothCounts)
{
    SA_EXPECT_FAILURE(check_moment_index(1, 1), StatusCode::InvalidDescription,
                      "updates 1 parameters", "no moment 1");
}

/** @brief Tests that the index of the last parameter is accepted. */
TEST(Small_AdamWMomentIndex, TheIndexOfTheLastParameterIsAccepted)
{
    SA_EXPECT_OK(check_moment_index(0, 1));
}

/** @brief Tests that a cautious decay spares an element its step moves away from zero. */
TEST_F(Small_AdamW, ACautiousDecaySparesAnElementTheStepMovesAwayFromZero)
{
    AdamWOptions options = stepping(0.5);
    options.cautious_weight_decay = true;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<AdamW> optimizer,
                            AdamW::make(backend, make_slots(), options));

    const std::vector<double> stepped = run(*optimizer, {K_GRADIENT});

    // The first direction is the sign of the gradient; 1 * 0.95 - 0.1, 1 + 0.1, 1 * 0.95 - 0.1.
    EXPECT_THAT(stepped, ::testing::Pointwise(::testing::DoubleNear(K_UPDATE_TOLERANCE),
                                              std::vector<double>{0.85, 1.1, 0.85}));
}

/** @brief Tests that a cautious step skips an element whose moment opposes its gradient. */
TEST_F(Small_AdamW, ACautiousStepSkipsAnElementWhoseMomentOpposesItsGradient)
{
    AdamWOptions options = stepping(0.0);
    options.cautious = true;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<AdamW> optimizer,
                            AdamW::make(backend, make_slots(), options));

    const std::vector<double> stepped = run(*optimizer, {K_GRADIENT, {-0.5, -3.0, 0.5}});

    // Step 2: m is 0.13, -0.57, 0.095, so element 0 opposes; the two others step by 1.5 * 0.1.
    EXPECT_THAT(stepped, ::testing::Pointwise(::testing::DoubleNear(2.0 * K_UPDATE_TOLERANCE),
                                              std::vector<double>{0.9, 1.25, 0.75}));
}

/** @brief Tests that a cautious update is replay invariant. */
TEST_F(Small_AdamW, ACautiousUpdateReplays)
{
    AdamWOptions options;
    options.cautious = true;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<AdamW> optimizer,
                            AdamW::make(backend, make_slots(), options));

    EXPECT_TRUE(optimizer->is_replay_invariant());
}

/** @brief Tests that five steps of the row end where the reference in double precision ends. */
TEST_P(Small_AdamWCaution, FiveStepsEqualTheReferenceSpelling)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<AdamW> optimizer,
                            AdamW::make(backend, make_slots_of(K_RUN_START), row_options()));

    const std::vector<double> stepped = run(*optimizer, K_RUN_GRADIENTS);

    EXPECT_THAT(stepped, ::testing::Pointwise(::testing::DoubleNear(K_RUN_TOLERANCE),
                                              reference_run(row_options())));
}

/** @brief Tests that five steps of a float64 slot end within roundoffs of double of the reference. */
TEST_P(Small_AdamWCaution, AFloat64SlotStepsWithinRoundoffsOfDouble)
{
    SA_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<AdamW> optimizer,
        AdamW::make(backend, make_slots_of(K_RUN_START, DType::Float64), row_options()));

    const std::vector<double> stepped = run(*optimizer, K_RUN_GRADIENTS);

    EXPECT_THAT(stepped, ::testing::Pointwise(::testing::DoubleNear(K_DOUBLE_RUN_TOLERANCE),
                                              reference_run(row_options())));
}

/** @brief Tests that each kernel steps a float64 slot to where the reference ends. */
TEST_P(Small_AdamWKernel, AFloat64SlotStepsWithinRoundoffsOfDouble)
{
    AdamWOptions options = stepping(0.5);
    options.kernel = GetParam().kernel;
    SA_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<AdamW> optimizer,
        AdamW::make(backend, make_slots_of(K_RUN_START, DType::Float64), options));

    const std::vector<double> stepped = run(*optimizer, K_RUN_GRADIENTS);

    EXPECT_THAT(stepped, ::testing::Pointwise(::testing::DoubleNear(K_DOUBLE_RUN_TOLERANCE),
                                              reference_run(options)));
}

/** @brief Tests that the row's five steps end elsewhere than those of the plain update. */
TEST_P(Small_AdamWCaution, FiveStepsDifferFromThePlainUpdate)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<AdamW> cautious,
                            AdamW::make(backend, make_slots_of(K_RUN_START), row_options()));
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<AdamW> plain,
                            AdamW::make(backend, make_slots_of(K_RUN_START), stepping(0.5)));

    EXPECT_NE(run(*cautious, K_RUN_GRADIENTS), run(*plain, K_RUN_GRADIENTS));
}

INSTANTIATE_TEST_SUITE_P(Rows, Small_AdamWCaution,
                         ::testing::Values(CautionRow{"CautiousStep", true, false},
                                           CautionRow{"CautiousDecay", false, true},
                                           CautionRow{"Both", true, true}),
                         [](const ::testing::TestParamInfo<CautionRow>& info)
                         { return std::string(info.param.name); });
