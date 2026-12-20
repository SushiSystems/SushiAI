/**************************************************************************/
/* test_muon.cpp                                                          */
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
 * @file test_muon.cpp
 * @brief Tests Muon against the published rule with Polar Express, computed in double.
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

#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/execution/host_execution_backend.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/optim/muon.hpp>
#include <SushiAI/optim/muon_direction.hpp>
#include <SushiAI/optim/optimizer.hpp>
#include <SushiAI/optim/orthogonalizer.hpp>
#include <SushiAI/optim/parameter_group.hpp>
#include <SushiAI/optim/run_state.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>
#include <tolerance.hpp>

#include "muon_reference.hpp"
#include "named_slots.hpp"

using namespace SushiAI;
using Optim::Muon;
using Optim::MuonOptions;
using Optim::MuonScale;
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief Holds the step size of every case; exact in float32. */
    constexpr double K_RATE = 0.125;

    /** @brief Holds the momentum coefficient of every case; exact in float32. */
    constexpr double K_BETA = 0.875;

    /**
     * @brief Bounds the error of a float64 parameter after two steps of at most eight rounds.
     * A round sums terms below 48 over at most eight products, so it rounds within 512 unit
     * roundoffs, which the rounds after it multiply by less than 1100 in all; a start within
     * 4 is multiplied by less than 6400. A direction is then within 600000, and two steps of
     * at most 0.25 of it within 300000, below 1048576.
     */
    constexpr double K_STEP_TOLERANCE = 1048576.0 * TestSupport::unit_roundoff<double>();

    /**
     * @brief Bounds the error of a float32 parameter after two steps of five rounds, by the
     * count of K_STEP_TOLERANCE: the rounds after a round multiply by less than 160 in all and
     * the five by less than 1000, so a direction is within 86000 unit roundoffs and two steps
     * of 0.125 of it within 21500, below 32768.
     */
    constexpr double K_FLOAT_TOLERANCE = 32768.0 * TestSupport::unit_roundoff<float>();

    /**
     * @brief Bounds the error of one float64 step whose rate times scale is rounded to
     * float32: a relative error below one unit roundoff of float on a step below 0.05.
     */
    constexpr double K_ROUNDED_RATE_TOLERANCE = TestSupport::unit_roundoff<float>();

    /** @brief Returns the options every case starts from: the exact rate and momentum. */
    MuonOptions exact_options()
    {
        MuonOptions options;
        options.learning_rate = K_RATE;
        options.momentum = K_BETA;

        return options;
    }

    /** @brief Returns the Polar Express rule of the reference for @p options and @p scale. */
    MuonTest::MuonRule rule_of(const MuonOptions& options, double scale)
    {
        MuonTest::MuonRule rule;
        rule.rate = options.learning_rate;
        rule.momentum = options.momentum;
        rule.nesterov = options.nesterov;
        rule.decay = options.weight_decay;
        rule.scale = scale;
        // The kernels read the float32 nearest the epsilon, whatever the element type.
        rule.epsilon = static_cast<double>(static_cast<float>(Optim::K_MUON_EPSILON));
        rule.safety = MuonTest::K_POLAR_SAFETY;
        rule.schedule = MuonTest::polar_express(options.rounds);

        return rule;
    }

    /** @brief Provides the host backend and the steps of a Muon over the slot "weight". */
    class MuonRun
    {
        protected:
            /** @brief Returns the one slot "weight" of @p rows by @p columns. */
            std::vector<Optim::ParameterSlot> weight(int64_t rows, int64_t columns,
                                                     DType dtype = DType::Float64)
            {
                return {OptimTest::make_named_slot(backend, "weight", {rows, columns}, dtype)};
            }

            /** @brief Writes the gradient of step @p index to slot 0 and steps @p optimizer. */
            void step(Muon& optimizer, std::size_t index)
            {
                const Optim::ParameterSlot& slot = optimizer.parameters()[0];
                SushiBLAS::Tensor gradient = slot.gradient;
                SaTest::write_tensor(
                    gradient,
                    OptimTest::gradient_of(static_cast<std::size_t>(gradient.num_elements),
                                           index, 0));
                SA_EXPECT_OK(optimizer.step());
            }

            /** @brief Returns the gradient step @p index writes to a slot of @p elements. */
            static std::vector<double> gradient(std::size_t elements, std::size_t index)
            {
                return OptimTest::gradient_of(elements, index, 0);
            }

            /** @brief Returns the values of the parameter of slot 0 of @p optimizer. */
            static std::vector<double> parameter_of(const Muon& optimizer)
            {
                return SaTest::read_tensor(optimizer.parameters()[0].parameter);
            }

            /** @brief Holds the host adapter the optimizer allocates from and runs on. */
            HostExecutionBackend backend;
    };

    /** @brief Provides the run to the cases that take no row. */
    class Small_Muon : public MuonRun, public ::testing::Test
    {

    };

    /** @brief Names a matrix and the options two steps run with. */
    struct StepRow
    {
        const char* name;    /**< What the row is called in a test's name. */
        int64_t rows;        /**< The rows of the slot. */
        int64_t columns;     /**< The columns of the slot. */
        bool nesterov;       /**< Whether the look-ahead is orthogonalised. */
        double weight_decay; /**< The decoupled weight decay. */
        std::size_t rounds;  /**< How many rounds of Polar Express run. */
    };

    /** @brief Provides the run to each step row. */
    class Small_MuonStep : public MuonRun, public ::testing::TestWithParam<StepRow>
    {

    };

    /** @brief Names a row's test by the row's own name. */
    std::string step_row_name(const ::testing::TestParamInfo<StepRow>& info)
    {
        return info.param.name;
    }

    /** @brief Names a scale rule, the extents of a matrix and the factor they give. */
    struct ScaleRow
    {
        const char* name; /**< What the row is called in a test's name. */
        MuonScale rule;   /**< The rule. */
        int64_t rows;     /**< The rows of the matrix. */
        int64_t columns;  /**< The columns of the matrix. */
        double scale;     /**< The factor expected. */
    };

    /** @brief Checks each scale row without a backend. */
    class Small_MuonScale : public ::testing::TestWithParam<ScaleRow>
    {

    };

    /** @brief Names a row's test by the row's own name. */
    std::string scale_row_name(const ::testing::TestParamInfo<ScaleRow>& info)
    {
        return info.param.name;
    }

    /** @brief Names one change to the default options and the refusal it earns. */
    struct OptionRow
    {
        const char* name;             /**< What the row is called in a test's name. */
        void (*change)(MuonOptions&); /**< Changes one option of the defaults. */
        const char* needle;           /**< What the refusal says. */
    };

    /** @brief Checks each refused option without a backend. */
    class Small_MuonOptions : public ::testing::TestWithParam<OptionRow>
    {

    };

    /** @brief Names a row's test by the row's own name. */
    std::string option_row_name(const ::testing::TestParamInfo<OptionRow>& info)
    {
        return info.param.name;
    }
} // namespace

/** @brief Tests that two steps of a matrix follow the published rule with Polar Express. */
TEST_P(Small_MuonStep, AMatrixStepsAlongItsOrthogonalisedMomentum)
{
    const StepRow& row = GetParam();
    MuonOptions options = exact_options();
    options.nesterov = row.nesterov;
    options.weight_decay = row.weight_decay;
    options.rounds = row.rounds;
    const std::size_t rows = static_cast<std::size_t>(row.rows);
    const std::size_t columns = static_cast<std::size_t>(row.columns);
    const double scale =
        std::sqrt(std::max(1.0, static_cast<double>(row.rows) / static_cast<double>(row.columns)));
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Muon> optimizer,
                            Muon::make(backend, weight(row.rows, row.columns), options));
    MuonTest::MuonSlot expected = MuonTest::muon_slot(rows, columns);

    step(*optimizer, 0);
    step(*optimizer, 1);
    expected.step(gradient(rows * columns, 0), rule_of(options, scale));
    expected.step(gradient(rows * columns, 1), rule_of(options, scale));

    EXPECT_THAT(parameter_of(*optimizer),
                ::testing::Pointwise(::testing::DoubleNear(K_STEP_TOLERANCE), expected.theta));
    EXPECT_EQ(optimizer->step_count(), 2u);
}

INSTANTIATE_TEST_SUITE_P(Rows, Small_MuonStep,
                         ::testing::Values(StepRow{"WideWithNesterov", 2, 3, true, 0.0, 5},
                                           StepRow{"TallWithoutNesterov", 8, 2, false, 0.0, 5},
                                           StepRow{"WithDecay", 2, 3, true, 0.25, 5},
                                           StepRow{"OneRound", 2, 3, true, 0.0, 1},
                                           StepRow{"EightRounds", 3, 3, true, 0.0, 8}),
                         step_row_name);

/** @brief Tests that a float32 matrix follows the same rule within a float's tolerance. */
TEST_F(Small_Muon, AFloat32MatrixFollowsTheSameRule)
{
    const MuonOptions options = exact_options();
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Muon> optimizer,
                            Muon::make(backend, weight(2, 3, DType::Float32), options));
    MuonTest::MuonSlot expected = MuonTest::muon_slot(2, 3);

    step(*optimizer, 0);
    step(*optimizer, 1);
    expected.step(gradient(6, 0), rule_of(options, 1.0));
    expected.step(gradient(6, 1), rule_of(options, 1.0));

    EXPECT_THAT(parameter_of(*optimizer),
                ::testing::Pointwise(::testing::DoubleNear(K_FLOAT_TOLERANCE), expected.theta));
}

/** @brief Tests that the rms scale steps by a fifth of the root of the longer side. */
TEST_F(Small_Muon, TheRmsScaleStepsByAFifthOfTheRootOfTheLongerSide)
{
    MuonOptions options = exact_options();
    options.scale = MuonScale::Rms;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Muon> optimizer,
                            Muon::make(backend, weight(2, 3), options));
    MuonTest::MuonSlot expected = MuonTest::muon_slot(2, 3);

    step(*optimizer, 0);
    expected.step(gradient(6, 0), rule_of(options, 0.2 * std::sqrt(3.0)));

    EXPECT_THAT(parameter_of(*optimizer),
                ::testing::Pointwise(::testing::DoubleNear(K_ROUNDED_RATE_TOLERANCE),
                                     expected.theta));
}

/** @brief Tests that the static row runs five rounds of the static coefficients. */
TEST_F(Small_Muon, TheNewtonSchulzRowRunsTheStaticRounds)
{
    MuonOptions options = exact_options();
    options.orthogonalizer = Optim::K_NEWTON_SCHULZ_TYPE;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Muon> optimizer,
                            Muon::make(backend, weight(2, 3), options));
    MuonTest::MuonSlot expected = MuonTest::muon_slot(2, 3);
    MuonTest::MuonRule rule = rule_of(options, 1.0);
    rule.safety = 1.0;
    rule.schedule = MuonTest::newton_schulz(5);

    step(*optimizer, 0);
    step(*optimizer, 1);
    expected.step(gradient(6, 0), rule);
    expected.step(gradient(6, 1), rule);

    EXPECT_THAT(parameter_of(*optimizer),
                ::testing::Pointwise(::testing::DoubleNear(K_STEP_TOLERANCE), expected.theta));
}

/** @brief Tests that the rate scale of a group reaches the step of its slot. */
TEST_F(Small_Muon, AGroupScalesTheRateOfItsSlot)
{
    const MuonOptions options = exact_options();
    Optim::ParameterGroup halved;
    halved.lr_scale = 0.5;
    std::vector<Optim::ParameterSlot> slots = weight(2, 3);
    slots[0].group_id = 1;
    SA_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<Muon> optimizer,
        Muon::make(backend, std::move(slots), options, {Optim::ParameterGroup{}, halved}));
    MuonTest::MuonSlot expected = MuonTest::muon_slot(2, 3);
    MuonTest::MuonRule rule = rule_of(options, 1.0);
    rule.rate = 0.5 * K_RATE;

    step(*optimizer, 0);
    expected.step(gradient(6, 0), rule);

    EXPECT_THAT(parameter_of(*optimizer),
                ::testing::Pointwise(::testing::DoubleNear(K_STEP_TOLERANCE), expected.theta));
}

/** @brief Tests that a slot that does not decay keeps its size under a weight decay. */
TEST_F(Small_Muon, ASlotThatDoesNotDecayIsNotShrunk)
{
    MuonOptions options = exact_options();
    options.weight_decay = 0.25;
    std::vector<Optim::ParameterSlot> slots = weight(2, 3);
    slots[0].decays = false;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Muon> optimizer,
                            Muon::make(backend, std::move(slots), options));
    MuonTest::MuonSlot expected = MuonTest::muon_slot(2, 3);
    MuonTest::MuonRule rule = rule_of(options, 1.0);
    rule.decay = 0.0;

    step(*optimizer, 0);
    expected.step(gradient(6, 0), rule);

    EXPECT_THAT(parameter_of(*optimizer),
                ::testing::Pointwise(::testing::DoubleNear(K_STEP_TOLERANCE), expected.theta));
}

/** @brief Tests that decay_all shrinks a slot that does not decay on its own. */
TEST_F(Small_Muon, DecayAllShrinksEverySlot)
{
    MuonOptions options = exact_options();
    options.weight_decay = 0.25;
    options.decay_all = true;
    std::vector<Optim::ParameterSlot> slots = weight(2, 3);
    slots[0].decays = false;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Muon> optimizer,
                            Muon::make(backend, std::move(slots), options));
    MuonTest::MuonSlot expected = MuonTest::muon_slot(2, 3);

    step(*optimizer, 0);
    expected.step(gradient(6, 0), rule_of(options, 1.0));

    EXPECT_THAT(parameter_of(*optimizer),
                ::testing::Pointwise(::testing::DoubleNear(K_STEP_TOLERANCE), expected.theta));
}

/** @brief Tests that a scale rule gives the factor of its formula. */
TEST_P(Small_MuonScale, ARuleGivesTheFactorOfItsFormula)
{
    const ScaleRow& row = GetParam();

    EXPECT_DOUBLE_EQ(
        Optim::muon_update_scale(row.rule, Optim::MatrixExtents{row.rows, row.columns, 1.0}),
        row.scale);
}

INSTANTIATE_TEST_SUITE_P(
    Rows, Small_MuonScale,
    ::testing::Values(ScaleRow{"AspectOfAWideMatrixIsOne", MuonScale::Aspect, 2, 8, 1.0},
                      ScaleRow{"AspectOfATallMatrixIsTheRootOfItsRatio", MuonScale::Aspect, 8, 2,
                               2.0},
                      ScaleRow{"RmsOfAWideMatrixReadsItsColumns", MuonScale::Rms, 2, 8,
                               0.2 * std::sqrt(8.0)},
                      ScaleRow{"RmsOfATallMatrixReadsItsRows", MuonScale::Rms, 8, 2,
                               0.2 * std::sqrt(8.0)}),
    scale_row_name);

/** @brief Tests that an option outside its range is refused by name. */
TEST_P(Small_MuonOptions, AnOptionOutsideItsRangeIsRefused)
{
    MuonOptions options;
    GetParam().change(options);

    SA_EXPECT_FAILURE(Optim::check_muon_options(options), StatusCode::InvalidDescription,
                      GetParam().needle);
}

INSTANTIATE_TEST_SUITE_P(
    Rows, Small_MuonOptions,
    ::testing::Values(
        OptionRow{"AMomentumOfOne", [](MuonOptions& o) { o.momentum = 1.0; }, "[0, 1)"},
        OptionRow{"NesterovWithoutMomentum", [](MuonOptions& o) { o.momentum = 0.0; },
                  "positive momentum"},
        OptionRow{"ANegativeWeightDecay", [](MuonOptions& o) { o.weight_decay = -0.1; },
                  "at least 0"},
        OptionRow{"NoRound", [](MuonOptions& o) { o.rounds = 0; }, "at least one round"}),
    option_row_name);

/** @brief Tests that the default options are accepted. */
TEST_F(Small_Muon, TheDefaultOptionsAreAccepted)
{
    SA_EXPECT_OK(Optim::check_muon_options(MuonOptions{}));
}

/** @brief Tests that an orthogonalizer no row names is refused. */
TEST_F(Small_Muon, AnUnknownOrthogonalizerIsRefused)
{
    MuonOptions options;
    options.orthogonalizer = "cubic";

    SA_EXPECT_FAILURE(Muon::make(backend, weight(2, 3), options),
                      StatusCode::InvalidDescription, "unknown orthogonalizer 'cubic'");
}

/** @brief Tests that a slot that is no matrix is refused with the way out. */
TEST_F(Small_Muon, ASlotThatIsNoMatrixIsRefused)
{
    std::vector<Optim::ParameterSlot> slots = weight(2, 3);
    slots.push_back(OptimTest::make_named_slot(backend, "bias", {3}, DType::Float64));

    SA_EXPECT_FAILURE(Muon::make(backend, std::move(slots)), StatusCode::InvalidDescription,
                      "'bias' is none", "'composite' optimizer");
}

/** @brief Tests that the run state names one momentum a slot, and the type its name. */
TEST_F(Small_Muon, TheRunStateNamesOneMomentumASlot)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Muon> optimizer,
                            Muon::make(backend, weight(2, 3)));

    SA_ASSERT_OK_AND_ASSIGN(const Optim::RunState state, optimizer->run_state());

    ASSERT_EQ(state.tensors.size(), 1u);
    EXPECT_EQ(state.tensors[0].name, "weight.momentum");
    EXPECT_EQ(optimizer->type_name(), "muon");
    EXPECT_TRUE(optimizer->is_replay_invariant());
}
