/**************************************************************************/
/* test_musgd.cpp                                                         */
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
 * @file test_musgd.cpp
 * @brief Tests the options MuSGD refuses and the update it applies to a vector and to a matrix.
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
#include <SushiRuntime/core/span.hpp>

#include <SushiAI/allocation/allocation.hpp>
#include <SushiAI/execution/host_execution_backend.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/optim/muon_direction.hpp>
#include <SushiAI/optim/musgd.hpp>
#include <SushiAI/optim/optimizer.hpp>
#include <SushiAI/optim/run_state.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>
#include <tolerance.hpp>

#include "muon_reference.hpp"

using namespace SushiAI;
using Optim::MuSGD;
using Optim::MuSGDOptions;
namespace SaTest = SushiAI::Test;

namespace
{
    /**
     * @brief Bounds the error of a float32 parameter after two steps: the 8192 unit roundoffs
     * a direction allows cover the momentum and the SGD half, which add a few each.
     */
    constexpr double K_UPDATE_TOLERANCE = 8192.0 * TestSupport::unit_roundoff<float>();

    /** @brief Holds the gradients of the two steps of the 2 by 3 slot "weight". */
    const std::vector<std::vector<double>> K_WEIGHT_GRADIENTS{
        {0.5, -1.0, 0.25, 2.0, 0.75, -0.5}, {-1.5, 0.5, 1.0, 0.25, -2.0, 0.75}};

    /** @brief Holds the gradients of the two steps of the three-element slot "bias". */
    const std::vector<std::vector<double>> K_BIAS_GRADIENTS{{0.5, -1.0, 0.25}, {2.0, 0.75, -0.5}};

    /**
     * @struct ReferenceSlot
     * @brief One parameter under the published MuSGD rule, in double.
     */
    struct ReferenceSlot
    {
        std::size_t rows = 0;          /**< Rows of a matrix slot; 0 for any other slot. */
        std::size_t columns = 0;       /**< Columns of a matrix slot. */
        std::vector<double> theta;     /**< The parameter. */
        std::vector<double> momentum;  /**< The momentum of the orthogonalised half. */
        std::vector<double> buffer;    /**< The momentum buffer of the SGD half. */

        /** @brief Applies one step of @p options at @p rate to the slot from @p gradient. */
        void step(const std::vector<double>& gradient, const MuSGDOptions& options, double rate)
        {
            const double mu = options.momentum;
            double sgd_rate = rate;
            if (rows != 0)
            {
                momentum = MuonTest::blended(momentum, mu, gradient, 1.0 - mu);
                const std::vector<double> staged =
                    options.nesterov ? MuonTest::blended(momentum, mu, gradient, 1.0 - mu)
                                     : momentum;
                const MuonTest::Matrix direction = MuonTest::orthogonalised(MuonTest::Matrix{
                    rows, columns, MuonTest::normalised(staged, Optim::K_MUON_EPSILON)});
                theta = MuonTest::blended(theta, 1.0, direction.values,
                                          -rate * options.muon_weight);
                sgd_rate = rate * options.sgd_weight;
            }
            const std::vector<double> decayed =
                MuonTest::blended(gradient, 1.0, theta, options.weight_decay);
            buffer = MuonTest::blended(buffer, mu, decayed, 1.0);
            const std::vector<double> update =
                options.nesterov ? MuonTest::blended(decayed, 1.0, buffer, mu) : buffer;
            theta = MuonTest::blended(theta, 1.0, update, -sgd_rate);
        }
    };

    /** @brief Returns a reference slot of @p elements ones, a matrix when @p rows is not 0. */
    ReferenceSlot reference_slot(std::size_t elements, std::size_t rows, std::size_t columns)
    {
        ReferenceSlot slot;
        slot.rows = rows;
        slot.columns = columns;
        slot.theta.assign(elements, 1.0);
        slot.momentum.assign(elements, 0.0);
        slot.buffer.assign(elements, 0.0);
        return slot;
    }

    /** @brief Provides the host backend and the slots "weight", a matrix, and "bias". */
    class Small_MuSGD : public ::testing::Test
    {
        protected:
            /** @brief Returns a slot @p name of @p extents whose parameter holds ones. */
            Optim::ParameterSlot make_slot(const std::string& name,
                                           const std::vector<int64_t>& extents,
                                           std::uint32_t group = 0)
            {
                const SushiRuntime::span<const int64_t> dims(extents.data(), extents.size());
                Result<SushiBLAS::Tensor> parameter =
                    allocate_tensor(backend.engine(), dims, DType::Float32);
                Result<SushiBLAS::Tensor> gradient =
                    allocate_tensor(backend.engine(), dims, DType::Float32);
                EXPECT_TRUE(parameter.status().is_ok());
                EXPECT_TRUE(gradient.status().is_ok());
                const std::size_t elements =
                    static_cast<std::size_t>(parameter.value().num_elements);
                SaTest::write_tensor(parameter.value(), std::vector<double>(elements, 1.0));
                SaTest::write_tensor(gradient.value(), std::vector<double>(elements, 0.0));
                Optim::ParameterSlot slot;
                slot.name = name;
                slot.parameter = std::move(parameter).value();
                slot.gradient = std::move(gradient).value();
                slot.group_id = group;
                return slot;
            }

            /** @brief Returns the slots "weight" of 2 by 3 and "bias" of 3, in that order. */
            std::vector<Optim::ParameterSlot> make_slots(std::uint32_t weight_group = 0)
            {
                std::vector<Optim::ParameterSlot> slots;
                slots.push_back(make_slot("weight", {2, 3}, weight_group));
                slots.push_back(make_slot("bias", {3}));
                return slots;
            }

            /** @brief Writes the gradients of step @p index and steps @p optimizer once. */
            void step(MuSGD& optimizer, std::size_t index)
            {
                SaTest::write_tensor(optimizer.parameters()[0].gradient,
                                     K_WEIGHT_GRADIENTS[index]);
                SaTest::write_tensor(optimizer.parameters()[1].gradient,
                                     K_BIAS_GRADIENTS[index]);
                SA_EXPECT_OK(optimizer.step());
            }

            /** @brief Holds the host adapter the optimizer allocates from and runs on. */
            HostExecutionBackend backend;
    };

    /** @brief Names one change to the default options and the refusal it earns. */
    struct OptionRow
    {
        const char* name;                 /**< What the row is called in a test's name. */
        void (*change)(MuSGDOptions&);    /**< Changes one option of the defaults. */
        const char* needle;               /**< What the refusal says. */
    };

    /** @brief Checks each refused option without a backend. */
    class Small_MuSGDOptions : public ::testing::TestWithParam<OptionRow>
    {
    };

    /** @brief Names a row's test by the row's own name. */
    std::string option_row_name(const ::testing::TestParamInfo<OptionRow>& info)
    {
        return info.param.name;
    }
} // namespace

/** @brief Tests that an option outside its range is refused by name. */
TEST_P(Small_MuSGDOptions, AnOptionOutsideItsRangeIsRefused)
{
    MuSGDOptions options;
    GetParam().change(options);

    SA_EXPECT_FAILURE(Optim::check_musgd_options(options), StatusCode::InvalidDescription,
                      GetParam().needle);
}

INSTANTIATE_TEST_SUITE_P(
    Rows, Small_MuSGDOptions,
    ::testing::Values(
        OptionRow{"AMomentumOfOne", [](MuSGDOptions& o) { o.momentum = 1.0; }, "[0, 1)"},
        OptionRow{"NesterovWithoutMomentum", [](MuSGDOptions& o) { o.momentum = 0.0; },
                  "positive momentum"},
        OptionRow{"AMuonWeightOfZero", [](MuSGDOptions& o) { o.muon_weight = 0.0; },
                  "positive finite factor"},
        OptionRow{"ANegativeSGDWeight", [](MuSGDOptions& o) { o.sgd_weight = -1.0; },
                  "at least 0"}),
    option_row_name);

/** @brief Tests that the default options are accepted. */
TEST_F(Small_MuSGD, TheDefaultOptionsAreAccepted)
{
    SA_EXPECT_OK(Optim::check_musgd_options(MuSGDOptions{}));
}

/** @brief Tests that only the slot of rank two counts as a matrix. */
TEST_F(Small_MuSGD, OnlyAMatrixSlotCountsAsAMatrix)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<MuSGD> optimizer,
                            MuSGD::make(backend, make_slots()));

    EXPECT_EQ(optimizer->matrix_count(), 1u);
}

/** @brief Tests that the update is replay invariant. */
TEST_F(Small_MuSGD, TheUpdateReplays)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<MuSGD> optimizer,
                            MuSGD::make(backend, make_slots()));

    EXPECT_TRUE(optimizer->is_replay_invariant());
}

/** @brief Tests that the run state names a Muon momentum for the matrix slot alone. */
TEST_F(Small_MuSGD, TheRunStateNamesAMuonMomentumOnlyForAMatrix)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<MuSGD> optimizer,
                            MuSGD::make(backend, make_slots()));

    SA_ASSERT_OK_AND_ASSIGN(const Optim::RunState state, optimizer->run_state());

    ASSERT_EQ(state.tensors.size(), 3u);
    EXPECT_EQ(state.tensors[0].name, "weight.momentum");
    EXPECT_EQ(state.tensors[1].name, "weight.muon_momentum");
    EXPECT_EQ(state.tensors[2].name, "bias.momentum");
}

/** @brief Tests that a vector slot takes SGD with Nesterov momentum at the whole rate. */
TEST_F(Small_MuSGD, AVectorSlotTakesSGDWithNesterovMomentum)
{
    MuSGDOptions options;
    options.learning_rate = 0.1;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<MuSGD> optimizer,
                            MuSGD::make(backend, make_slots(), options));
    ReferenceSlot expected = reference_slot(3, 0, 0);

    step(*optimizer, 0);
    step(*optimizer, 1);
    expected.step(K_BIAS_GRADIENTS[0], options, options.learning_rate);
    expected.step(K_BIAS_GRADIENTS[1], options, options.learning_rate);

    EXPECT_THAT(SaTest::read_tensor(optimizer->parameters()[1].parameter),
                ::testing::Pointwise(::testing::DoubleNear(K_UPDATE_TOLERANCE),
                                     expected.theta));
}

/** @brief Tests that a matrix slot adds the orthogonalised direction to a weighted SGD. */
TEST_F(Small_MuSGD, AMatrixSlotAddsTheOrthogonalisedDirectionToSGD)
{
    MuSGDOptions options;
    options.learning_rate = 0.1;
    options.weight_decay = 0.01;
    options.muon_weight = 0.25;
    options.sgd_weight = 0.75;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<MuSGD> optimizer,
                            MuSGD::make(backend, make_slots(), options));
    ReferenceSlot expected = reference_slot(6, 2, 3);

    step(*optimizer, 0);
    step(*optimizer, 1);
    expected.step(K_WEIGHT_GRADIENTS[0], options, options.learning_rate);
    expected.step(K_WEIGHT_GRADIENTS[1], options, options.learning_rate);

    EXPECT_THAT(SaTest::read_tensor(optimizer->parameters()[0].parameter),
                ::testing::Pointwise(::testing::DoubleNear(K_UPDATE_TOLERANCE),
                                     expected.theta));
}

/** @brief Tests that the momentum of both halves follows the rule without Nesterov. */
TEST_F(Small_MuSGD, WithoutNesterovBothHalvesStepByTheirMomentum)
{
    MuSGDOptions options;
    options.learning_rate = 0.1;
    options.nesterov = false;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<MuSGD> optimizer,
                            MuSGD::make(backend, make_slots(), options));
    ReferenceSlot expected = reference_slot(6, 2, 3);

    step(*optimizer, 0);
    step(*optimizer, 1);
    expected.step(K_WEIGHT_GRADIENTS[0], options, options.learning_rate);
    expected.step(K_WEIGHT_GRADIENTS[1], options, options.learning_rate);

    EXPECT_THAT(SaTest::read_tensor(optimizer->parameters()[0].parameter),
                ::testing::Pointwise(::testing::DoubleNear(K_UPDATE_TOLERANCE),
                                     expected.theta));
}

/** @brief Tests that the rate scale of a group reaches both halves of its matrix slot. */
TEST_F(Small_MuSGD, AGroupScalesBothHalvesOfItsSlot)
{
    MuSGDOptions options;
    options.learning_rate = 0.1;
    Optim::ParameterGroup halved;
    halved.lr_scale = 0.5;
    SA_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<MuSGD> optimizer,
        MuSGD::make(backend, make_slots(1), options, {Optim::ParameterGroup{}, halved}));
    ReferenceSlot expected = reference_slot(6, 2, 3);

    step(*optimizer, 0);
    expected.step(K_WEIGHT_GRADIENTS[0], options, 0.5 * options.learning_rate);

    EXPECT_THAT(SaTest::read_tensor(optimizer->parameters()[0].parameter),
                ::testing::Pointwise(::testing::DoubleNear(K_UPDATE_TOLERANCE),
                                     expected.theta));
}
