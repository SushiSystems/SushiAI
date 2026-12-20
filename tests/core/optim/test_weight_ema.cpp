/**************************************************************************/
/* test_weight_ema.cpp                                                    */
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
 * @file test_weight_ema.cpp
 * @brief Tests WeightEMA: its share, its updates, its run state and its evaluation.
 * @author Mustafa Garip
 * @see tests/core/optim/test_weight_ema.md
 */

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

#include <tolerance.hpp>

#include <SushiBLAS/tensor/tensor.hpp>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/allocation/allocation.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/execution/execution_backend.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/compiled_step.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/graph/step_recorder.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/optim/loss_scaler.hpp>
#include <SushiAI/optim/optimizer.hpp>
#include <SushiAI/optim/run_state.hpp>
#include <SushiAI/optim/sgd.hpp>
#include <SushiAI/optim/weight_ema.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>

using namespace SushiAI;

// SaTest stays reachable inside a TEST_F body; see tests/core/optim/README.md.
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief Bounds the rounding of one float32 update of values below 16. */
    constexpr double K_UPDATE_TOLERANCE = 64.0 * TestSupport::unit_roundoff<float>();

    /** @brief Returns options of a constant @p decay that average every update. */
    Optim::EMAOptions constant_decay(double decay)
    {
        Optim::EMAOptions options;
        options.decay = decay;
        options.warmup_tau = 0.0;
        return options;
    }

    /** @brief Returns options of a uniform mean that starts after @p start updates. */
    Optim::EMAOptions uniform_mean(std::uint64_t start)
    {
        Optim::EMAOptions options;
        options.swa_mode = true;
        options.swa_start_step = start;
        return options;
    }

    /** @brief Returns a float32 tensor that holds @p values. */
    SushiBLAS::Tensor make_tensor(ExecutionBackend& backend, const std::vector<double>& values)
    {
        const Shape shape{static_cast<std::int64_t>(values.size())};
        SushiBLAS::Tensor tensor =
            SaTest::require_value(allocate_tensor(backend.engine(), shape, DType::Float32));
        SaTest::write_tensor(tensor, values);
        return tensor;
    }

    /** @brief Holds a weight average over one tensor and the step that records it. */
    struct AveragedStep
    {
        SushiBLAS::Tensor live;                    /**< The tensor the average follows. */
        std::unique_ptr<Optim::WeightEMA> average; /**< Follows @c live. */
        Graph::Graph empty;                        /**< Holds no node. */
        std::unique_ptr<Graph::TensorPool> pool;   /**< Holds no tensor. */
        std::unique_ptr<Graph::CompiledStep> step; /**< Replays the average. */
    };

    /** @brief Holds an SGD step under a loss scaler with a weight average behind it. */
    struct ScaledStep
    {
        SushiBLAS::Tensor parameter;                /**< The parameter SGD updates. */
        SushiBLAS::Tensor gradient;                 /**< The gradient SGD reads. */
        SushiBLAS::Tensor loss_scale;               /**< The factor the scaler writes. */
        std::unique_ptr<Optim::SGD> optimizer;      /**< Updates @c parameter. */
        std::unique_ptr<Optim::LossScaler> scaler;  /**< Screens @c gradient. */
        std::unique_ptr<Optim::WeightEMA> average;  /**< Follows @c parameter. */
        Graph::StepRecorderList work;               /**< The optimizer, then the average. */
        Graph::Graph empty;                         /**< Holds no node. */
        std::unique_ptr<Graph::TensorPool> pool;    /**< Holds no tensor. */
        std::unique_ptr<Graph::CompiledStep> step;  /**< Replays @c work. */
    };

    /** @brief Provides the engine and backend of the program to the cases that run a kernel. */
    class Medium_WeightEMA : public SaTest::EngineTest
    {
        protected:
            /** @brief Returns an average over one tensor of @p values, made with @p options. */
            std::unique_ptr<Optim::WeightEMA> make_average(const std::vector<double>& values,
                                                           const Optim::EMAOptions& options)
            {
                std::vector<Optim::EMASlot> slots;
                slots.push_back(Optim::EMASlot{"weight", make_tensor(backend(), values)});
                return SaTest::require_value(
                    Optim::WeightEMA::make(backend(), std::move(slots), options));
            }

            /** @brief Returns a step that replays an average over one tensor of @p values. */
            std::unique_ptr<AveragedStep> compile(const std::vector<double>& values,
                                                  const Optim::EMAOptions& options)
            {
                auto made = std::make_unique<AveragedStep>();
                made->live = make_tensor(backend(), values);
                std::vector<Optim::EMASlot> slots;
                slots.push_back(Optim::EMASlot{"weight", made->live});
                made->average = SaTest::require_value(
                    Optim::WeightEMA::make(backend(), std::move(slots), options));
                made->pool = std::make_unique<Graph::TensorPool>(*engine);
                made->step = SaTest::require_value(Graph::CompiledStep::compile(
                    backend(), made->empty, *made->pool, made->average.get()));
                return made;
            }

            /** @brief Returns an SGD step over @p gradient whose average has a share of 0.25. */
            std::unique_ptr<ScaledStep> compile_scaled(const std::vector<double>& gradient)
            {
                auto made = std::make_unique<ScaledStep>();
                made->parameter = make_tensor(backend(), {1.0, 2.0});
                made->gradient = make_tensor(backend(), gradient);
                made->loss_scale = make_tensor(backend(), {1.0});

                std::vector<Optim::ParameterSlot> slots;
                slots.push_back(Optim::ParameterSlot{"weight", made->parameter, made->gradient});
                made->optimizer = SaTest::require_value(Optim::SGD::make(backend(), slots));
                made->scaler = SaTest::require_value(Optim::LossScaler::make(
                    backend().engine(), made->loss_scale, slots.size(), Optim::LossScaleOptions()));
                SA_EXPECT_OK(made->optimizer->set_loss_scaler(made->scaler.get()));

                std::vector<Optim::EMASlot> followed;
                followed.push_back(Optim::EMASlot{"weight", made->parameter});
                made->average = SaTest::require_value(Optim::WeightEMA::make(
                    backend(), std::move(followed), constant_decay(0.75), made->scaler.get()));

                SA_EXPECT_OK(made->work.add(*made->optimizer));
                SA_EXPECT_OK(made->work.add(*made->average));
                made->pool = std::make_unique<Graph::TensorPool>(*engine);
                made->step = SaTest::require_value(Graph::CompiledStep::compile(
                    backend(), made->empty, *made->pool, &made->work));
                return made;
            }
    };

    /** @brief Names the fixture of the cases that stop the process. */
    class Medium_WeightEMAFatal : public Medium_WeightEMA
    {
    };

    /** @brief Names options that are refused and a word of the refusal. */
    struct RefusedOptions
    {
        std::string label;         /**< Names the case. */
        Optim::EMAOptions options; /**< The options that are refused. */
        std::string needle;        /**< A word the refusal carries. */
    };

    /** @brief Returns default options with one field changed by @p change. */
    template<typename Change>
    Optim::EMAOptions changed(Change change)
    {
        Optim::EMAOptions options;
        change(options);
        return options;
    }

    /** @brief Runs once per row of refused options. */
    class Small_WeightEMAOptions : public ::testing::TestWithParam<RefusedOptions>
    {
    };
} // namespace

/** @brief Tests that a constant decay gives the live value one minus the decay. */
TEST(Small_WeightEMA, AConstantDecayGivesTheLiveValueOneMinusTheDecay)
{
    EXPECT_DOUBLE_EQ(Optim::ema_weight_at(constant_decay(0.75), 0), 0.25);
    EXPECT_DOUBLE_EQ(Optim::ema_weight_at(constant_decay(0.75), 41), 0.25);
}

/** @brief Tests that the warm-up scales the decay by one minus exp(-n / tau). */
TEST(Small_WeightEMA, TheWarmUpScalesTheDecayByItsExponential)
{
    Optim::EMAOptions options = constant_decay(0.9);
    options.warmup_tau = 2.0;

    EXPECT_DOUBLE_EQ(Optim::ema_weight_at(options, 0), 1.0 - 0.9 * (1.0 - std::exp(-0.5)));
    EXPECT_DOUBLE_EQ(Optim::ema_weight_at(options, 3), 1.0 - 0.9 * (1.0 - std::exp(-2.0)));
}

/** @brief Tests that the updates between two averaged ones have no share. */
TEST(Small_WeightEMA, AnUpdateBetweenTwoAveragedOnesHasNoShare)
{
    Optim::EMAOptions options = constant_decay(0.75);
    options.update_every = 3;

    EXPECT_EQ(Optim::ema_weight_at(options, 0), 0.0);
    EXPECT_EQ(Optim::ema_weight_at(options, 1), 0.0);
    EXPECT_DOUBLE_EQ(Optim::ema_weight_at(options, 2), 0.25);
    EXPECT_EQ(Optim::ema_weight_at(options, 3), 0.0);
}

/** @brief Tests that the warm-up counts averaged updates and not followed ones. */
TEST(Small_WeightEMA, TheWarmUpCountsAveragedUpdates)
{
    Optim::EMAOptions options = constant_decay(0.9);
    options.warmup_tau = 2.0;
    options.update_every = 3;

    EXPECT_DOUBLE_EQ(Optim::ema_weight_at(options, 5), 1.0 - 0.9 * (1.0 - std::exp(-1.0)));
}

/** @brief Tests that a uniform mean leaves out its start and then shares one over its count. */
TEST(Small_WeightEMA, AUniformMeanSharesOneOverItsCountAfterItsStart)
{
    const Optim::EMAOptions options = uniform_mean(2);

    EXPECT_EQ(Optim::ema_weight_at(options, 0), 0.0);
    EXPECT_EQ(Optim::ema_weight_at(options, 1), 0.0);
    EXPECT_EQ(Optim::ema_weight_at(options, 2), 1.0);
    EXPECT_EQ(Optim::ema_weight_at(options, 3), 0.5);
    EXPECT_EQ(Optim::ema_weight_at(options, 5), 0.25);
}

/** @brief Tests that the default options pass the check. */
TEST(Small_WeightEMA, TheDefaultOptionsAreAccepted)
{
    SA_EXPECT_OK(Optim::check_ema_options(Optim::EMAOptions()));
}

/** @brief Tests that each row of options is refused with the field it breaks. */
TEST_P(Small_WeightEMAOptions, AreRefusedNamingTheField)
{
    SA_EXPECT_FAILURE(Optim::check_ema_options(GetParam().options),
                      StatusCode::InvalidDescription, GetParam().needle);
}

INSTANTIATE_TEST_SUITE_P(
    Fields, Small_WeightEMAOptions,
    ::testing::Values(
        RefusedOptions{"DecayOfZero", changed([](Optim::EMAOptions& o) { o.decay = 0.0; }),
                       "'decay'"},
        RefusedOptions{"DecayOfOne", changed([](Optim::EMAOptions& o) { o.decay = 1.0; }),
                       "'decay'"},
        RefusedOptions{"DecayThatIsNoNumber",
                       changed([](Optim::EMAOptions& o)
                               { o.decay = std::numeric_limits<double>::quiet_NaN(); }),
                       "'decay'"},
        RefusedOptions{"NegativeWarmUp",
                       changed([](Optim::EMAOptions& o) { o.warmup_tau = -1.0; }),
                       "'warmup_tau'"},
        RefusedOptions{"InfiniteWarmUp",
                       changed([](Optim::EMAOptions& o)
                               { o.warmup_tau = std::numeric_limits<double>::infinity(); }),
                       "'warmup_tau'"},
        RefusedOptions{"NoUpdate", changed([](Optim::EMAOptions& o) { o.update_every = 0; }),
                       "'update_every'"}),
    [](const ::testing::TestParamInfo<RefusedOptions>& info) { return info.param.label; });

/** @brief Tests that a shadow holds the values of its tensor when the average is made. */
TEST_F(Medium_WeightEMA, AShadowStartsAsItsTensor)
{
    const std::unique_ptr<Optim::WeightEMA> average =
        make_average({1.5, -2.0, 4.0}, constant_decay(0.75));

    ASSERT_EQ(average->averages().size(), 1u);
    EXPECT_EQ(average->averages()[0].name, "weight");
    EXPECT_THAT(SaTest::read_tensor(average->averages()[0].tensor),
                ::testing::ElementsAre(1.5, -2.0, 4.0));
}

/** @brief Tests that an update moves the shadow towards the tensor by its share. */
TEST_F(Medium_WeightEMA, AnUpdateMovesTheShadowByItsShare)
{
    const std::unique_ptr<AveragedStep> made = compile({1.0, 2.0}, constant_decay(0.75));
    SaTest::write_tensor(made->live, std::vector<double>{5.0, -2.0});

    SA_EXPECT_OK(made->step->run());

    EXPECT_THAT(SaTest::read_tensor(made->average->averages()[0].tensor),
                ::testing::ElementsAre(2.0, 1.0));
    EXPECT_EQ(made->average->followed(), 1u);
}

/** @brief Tests that an update that is not averaged leaves the shadow and is counted. */
TEST_F(Medium_WeightEMA, AnUpdateThatIsNotAveragedLeavesTheShadow)
{
    Optim::EMAOptions options = constant_decay(0.75);
    options.update_every = 2;
    const std::unique_ptr<AveragedStep> made = compile({1.0, 2.0}, options);
    SaTest::write_tensor(made->live, std::vector<double>{5.0, -2.0});

    SA_EXPECT_OK(made->step->run());

    EXPECT_THAT(SaTest::read_tensor(made->average->averages()[0].tensor),
                ::testing::ElementsAre(1.0, 2.0));
    EXPECT_EQ(made->average->followed(), 1u);
}

/** @brief Tests that a uniform mean of three updates is the mean of their values. */
TEST_F(Medium_WeightEMA, AUniformMeanIsTheMeanOfTheUpdatesItAverages)
{
    const std::unique_ptr<AveragedStep> made = compile({100.0}, uniform_mean(0));

    SaTest::write_tensor(made->live, std::vector<double>{3.0});
    SA_EXPECT_OK(made->step->run());
    SaTest::write_tensor(made->live, std::vector<double>{6.0});
    SA_EXPECT_OK(made->step->run());
    SaTest::write_tensor(made->live, std::vector<double>{12.0});
    SA_EXPECT_OK(made->step->run());

    EXPECT_THAT(SaTest::read_tensor(made->average->averages()[0].tensor),
                ::testing::ElementsAre(::testing::DoubleNear(7.0, 16.0 * K_UPDATE_TOLERANCE)));
}

/** @brief Tests that the first value of a uniform mean replaces the shadow exactly. */
TEST_F(Medium_WeightEMA, TheFirstValueOfAUniformMeanReplacesTheShadow)
{
    const std::unique_ptr<AveragedStep> made = compile({1.0e10}, uniform_mean(0));
    SaTest::write_tensor(made->live, std::vector<double>{1.0});

    SA_EXPECT_OK(made->step->run());

    EXPECT_THAT(SaTest::read_tensor(made->average->averages()[0].tensor),
                ::testing::ElementsAre(1.0));
}

/** @brief Tests that a clean step under a loss scaler moves the shadow. */
TEST_F(Medium_WeightEMA, ACleanStepUnderAScalerMovesTheShadow)
{
    const std::unique_ptr<ScaledStep> made = compile_scaled({0.0, 0.0});
    SaTest::write_tensor(made->parameter, std::vector<double>{5.0, -2.0});

    SA_EXPECT_OK(made->step->run());

    EXPECT_THAT(SaTest::read_tensor(made->average->averages()[0].tensor),
                ::testing::ElementsAre(2.0, 1.0));
    EXPECT_EQ(made->average->followed(), 1u);
}

/** @brief Tests that a step the scaler skips leaves the shadow and is not counted. */
TEST_F(Medium_WeightEMA, AStepTheScalerSkipsLeavesTheShadowAndTheCount)
{
    const std::unique_ptr<ScaledStep> made =
        compile_scaled({std::numeric_limits<double>::quiet_NaN(), 0.0});
    SaTest::write_tensor(made->parameter, std::vector<double>{5.0, -2.0});

    SA_EXPECT_OK(made->step->run());

    EXPECT_TRUE(made->scaler->last_step_skipped());
    EXPECT_THAT(SaTest::read_tensor(made->average->averages()[0].tensor),
                ::testing::ElementsAre(1.0, 2.0));
    EXPECT_EQ(made->average->followed(), 0u);
}

/** @brief Tests that the run state lists each shadow under "ema." and the count. */
TEST_F(Medium_WeightEMA, TheRunStateListsEveryShadowAndTheCount)
{
    const std::unique_ptr<AveragedStep> made = compile({1.0, 2.0}, constant_decay(0.75));
    SA_EXPECT_OK(made->step->run());
    Optim::RunState state;

    SA_EXPECT_OK(made->average->append_run_state(state));

    ASSERT_EQ(state.tensors.size(), 1u);
    EXPECT_EQ(state.tensors[0].name, "ema.weight");
    ASSERT_EQ(state.scalars.size(), 1u);
    EXPECT_EQ(state.scalars[0].name, "ema.updates");
    EXPECT_EQ(std::get<std::uint64_t>(state.scalars[0].value), 1u);
}

/** @brief Tests that a write through a listed tensor is a write of the shadow. */
TEST_F(Medium_WeightEMA, AListedTensorSharesTheStorageOfItsShadow)
{
    const std::unique_ptr<Optim::WeightEMA> average =
        make_average({1.0, 2.0}, constant_decay(0.75));
    Optim::RunState state;
    SA_EXPECT_OK(average->append_run_state(state));

    SaTest::write_tensor(state.tensors[0].tensor, std::vector<double>{8.0, 9.0});

    EXPECT_THAT(SaTest::read_tensor(average->averages()[0].tensor),
                ::testing::ElementsAre(8.0, 9.0));
}

/** @brief Tests that a restore takes the count among the scalars of other keepers. */
TEST_F(Medium_WeightEMA, ARestoreTakesTheCountFromTheRunState)
{
    const std::unique_ptr<Optim::WeightEMA> average =
        make_average({1.0}, constant_decay(0.75));
    const std::vector<Optim::StateScalar> scalars = {
        Optim::StateScalar{"step_count", std::uint64_t{3}},
        Optim::StateScalar{"ema.updates", std::uint64_t{7}},
    };

    SA_EXPECT_OK(average->restore_run_scalars(
        SushiRuntime::span<const Optim::StateScalar>(scalars.data(), scalars.size())));

    EXPECT_EQ(average->followed(), 7u);
}

/** @brief Tests that a restore without the count is refused. */
TEST_F(Medium_WeightEMA, ARestoreWithoutTheCountIsRefused)
{
    const std::unique_ptr<Optim::WeightEMA> average =
        make_average({1.0}, constant_decay(0.75));
    const std::vector<Optim::StateScalar> scalars = {
        Optim::StateScalar{"step_count", std::uint64_t{3}},
    };

    SA_EXPECT_FAILURE(average->restore_run_scalars(SushiRuntime::span<const Optim::StateScalar>(
                          scalars.data(), scalars.size())),
                      StatusCode::Incompatible, "'ema.updates'");
}

/** @brief Tests that a restore of a count saved as a real number is refused. */
TEST_F(Medium_WeightEMA, ARestoreOfARealCountIsRefused)
{
    const std::unique_ptr<Optim::WeightEMA> average =
        make_average({1.0}, constant_decay(0.75));
    const std::vector<Optim::StateScalar> scalars = {
        Optim::StateScalar{"ema.updates", 7.0},
    };

    SA_EXPECT_FAILURE(average->restore_run_scalars(SushiRuntime::span<const Optim::StateScalar>(
                          scalars.data(), scalars.size())),
                      StatusCode::Incompatible, "'ema.updates'", "real number");
}

/** @brief Tests that an evaluation puts the average into the tensor and the tensor into it. */
TEST_F(Medium_WeightEMA, EnteringAnEvaluationSwapsTheTensorAndItsShadow)
{
    const std::unique_ptr<AveragedStep> made = compile({1.0, 2.0}, constant_decay(0.75));
    SaTest::write_tensor(made->live, std::vector<double>{5.0, -2.0});

    SA_EXPECT_OK(made->average->enter_evaluation(backend()));

    EXPECT_TRUE(made->average->is_exchanged());
    EXPECT_THAT(SaTest::read_tensor(made->live), ::testing::ElementsAre(1.0, 2.0));
    EXPECT_THAT(SaTest::read_tensor(made->average->averages()[0].tensor),
                ::testing::ElementsAre(5.0, -2.0));
}

/** @brief Tests that leaving the evaluation puts both back. */
TEST_F(Medium_WeightEMA, LeavingTheEvaluationPutsBothBack)
{
    const std::unique_ptr<AveragedStep> made = compile({1.0, 2.0}, constant_decay(0.75));
    SaTest::write_tensor(made->live, std::vector<double>{5.0, -2.0});
    SA_EXPECT_OK(made->average->enter_evaluation(backend()));

    SA_EXPECT_OK(made->average->leave_evaluation(backend()));

    EXPECT_FALSE(made->average->is_exchanged());
    EXPECT_THAT(SaTest::read_tensor(made->live), ::testing::ElementsAre(5.0, -2.0));
    EXPECT_THAT(SaTest::read_tensor(made->average->averages()[0].tensor),
                ::testing::ElementsAre(1.0, 2.0));
}

/** @brief Tests that an evaluation entered twice is refused. */
TEST_F(Medium_WeightEMA, AnEvaluationEnteredTwiceIsRefused)
{
    const std::unique_ptr<Optim::WeightEMA> average =
        make_average({1.0}, constant_decay(0.75));
    SA_EXPECT_OK(average->enter_evaluation(backend()));

    SA_EXPECT_FAILURE(average->enter_evaluation(backend()), StatusCode::InvalidDescription,
                      "already exchanged");
}

/** @brief Tests that an evaluation that was not entered cannot be left. */
TEST_F(Medium_WeightEMA, AnEvaluationThatWasNotEnteredCannotBeLeft)
{
    const std::unique_ptr<Optim::WeightEMA> average =
        make_average({1.0}, constant_decay(0.75));

    SA_EXPECT_FAILURE(average->leave_evaluation(backend()), StatusCode::InvalidDescription,
                      "no evaluation was entered");
}

/** @brief Tests that the run state is refused while the tensors are exchanged. */
TEST_F(Medium_WeightEMA, TheRunStateIsRefusedWhileExchanged)
{
    const std::unique_ptr<Optim::WeightEMA> average =
        make_average({1.0}, constant_decay(0.75));
    SA_EXPECT_OK(average->enter_evaluation(backend()));
    Optim::RunState state;

    SA_EXPECT_FAILURE(average->append_run_state(state), StatusCode::InvalidDescription,
                      "exchanged");
}

/** @brief Tests that a restart copies the tensor again and sets the count to zero. */
TEST_F(Medium_WeightEMA, ARestartCopiesTheTensorAndZeroesTheCount)
{
    const std::unique_ptr<AveragedStep> made = compile({1.0, 2.0}, constant_decay(0.75));
    SaTest::write_tensor(made->live, std::vector<double>{5.0, -2.0});
    SA_EXPECT_OK(made->step->run());

    SA_EXPECT_OK(made->average->restart(backend()));

    EXPECT_THAT(SaTest::read_tensor(made->average->averages()[0].tensor),
                ::testing::ElementsAre(5.0, -2.0));
    EXPECT_EQ(made->average->followed(), 0u);
}

/** @brief Tests that a restart is refused while the tensors are exchanged. */
TEST_F(Medium_WeightEMA, ARestartIsRefusedWhileExchanged)
{
    const std::unique_ptr<Optim::WeightEMA> average =
        make_average({1.0}, constant_decay(0.75));
    SA_EXPECT_OK(average->enter_evaluation(backend()));

    SA_EXPECT_FAILURE(average->restart(backend()), StatusCode::InvalidDescription, "exchanged");
}

/** @brief Tests that an average of no tensor is refused. */
TEST_F(Medium_WeightEMA, NoSlotIsRefused)
{
    SA_EXPECT_FAILURE(Optim::WeightEMA::make(backend(), {}, Optim::EMAOptions()),
                      StatusCode::InvalidDescription, "at least one tensor");
}

/** @brief Tests that two slots of one name are refused. */
TEST_F(Medium_WeightEMA, ANameHeldTwiceIsRefused)
{
    std::vector<Optim::EMASlot> slots;
    slots.push_back(Optim::EMASlot{"weight", make_tensor(backend(), {1.0})});
    slots.push_back(Optim::EMASlot{"weight", make_tensor(backend(), {2.0})});

    SA_EXPECT_FAILURE(Optim::WeightEMA::make(backend(), std::move(slots), Optim::EMAOptions()),
                      StatusCode::InvalidDescription, "'weight'", "twice");
}

/** @brief Tests that a slot whose record would take the name of the count is refused. */
TEST_F(Medium_WeightEMA, ANameThatCollidesWithTheCountIsRefused)
{
    std::vector<Optim::EMASlot> slots;
    slots.push_back(Optim::EMASlot{"updates", make_tensor(backend(), {1.0})});

    SA_EXPECT_FAILURE(Optim::WeightEMA::make(backend(), std::move(slots), Optim::EMAOptions()),
                      StatusCode::InvalidDescription, "'updates'", "'ema.updates'");
}

/** @brief Tests that a tensor of whole numbers is refused. */
TEST_F(Medium_WeightEMA, ATensorOfWholeNumbersIsRefused)
{
    std::vector<Optim::EMASlot> slots;
    slots.push_back(Optim::EMASlot{
        "count",
        SaTest::require_value(allocate_tensor(backend().engine(), Shape{2}, DType::Int64))});

    SA_EXPECT_FAILURE(Optim::WeightEMA::make(backend(), std::move(slots), Optim::EMAOptions()),
                      StatusCode::InvalidDescription, "'count'", "float32 and float64");
}

/** @brief Tests that options the check refuses are refused by make. */
TEST_F(Medium_WeightEMA, OptionsTheCheckRefusesAreRefused)
{
    std::vector<Optim::EMASlot> slots;
    slots.push_back(Optim::EMASlot{"weight", make_tensor(backend(), {1.0})});

    SA_EXPECT_FAILURE(Optim::WeightEMA::make(backend(), std::move(slots), constant_decay(1.5)),
                      StatusCode::InvalidDescription, "'decay'");
}

/** @brief Tests that a replay while the tensors are exchanged stops the process. */
TEST_F(Medium_WeightEMAFatal, AReplayWhileExchangedIsFatal)
{
    const std::unique_ptr<Optim::WeightEMA> average =
        make_average({1.0}, constant_decay(0.75));
    SA_EXPECT_OK(average->enter_evaluation(backend()));

    SA_EXPECT_FATAL(average->before_replay(), "exchanged with their average");
}

/** @brief Tests that an exponential average is described by its decay and its cadence. */
TEST(Small_WeightEMADescription, AnExponentialAverageIsDescribedByItsDecayAndCadence)
{
    Optim::EMAOptions options;
    options.decay = 0.5;
    options.update_every = 4;

    EXPECT_EQ(Optim::describe_ema(options), "exponential, decay 0.5, every 4");
}

/** @brief Tests that a uniform mean is described by its first update and its cadence. */
TEST(Small_WeightEMADescription, AUniformMeanIsDescribedByItsStartAndCadence)
{
    Optim::EMAOptions options;
    options.swa_mode = true;
    options.swa_start_step = 12;
    options.update_every = 2;

    EXPECT_EQ(Optim::describe_ema(options), "uniform, after update 12, every 2");
}
