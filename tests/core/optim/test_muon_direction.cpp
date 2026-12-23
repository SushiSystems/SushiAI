/**************************************************************************/
/* test_muon_direction.cpp                                                */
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
 * @file test_muon_direction.cpp
 * @brief Tests which slots are matrices to Muon and the momentum and direction one step leaves.
 * @author Mustafa Garip
 */

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <SushiRuntime/core/span.hpp>

#include <SushiAI/allocation/allocation.hpp>
#include <SushiAI/execution/execution.hpp>
#include <SushiAI/execution/host_execution_backend.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/optim/muon_direction.hpp>
#include <SushiAI/optim/optimizer.hpp>
#include <SushiAI/optim/step_scalars.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>
#include <tolerance.hpp>

#include "muon_reference.hpp"

using namespace SushiAI;
using Optim::MuonDirection;
using Optim::MuonStep;
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief Holds the momentum coefficient every case steps with. */
    constexpr double K_BETA = 0.9;

    /** @brief Holds the step size every case applies a direction with. */
    constexpr double K_RATE = 0.1;

    /** @brief Bounds the error of a float32 momentum of order one after two steps. */
    constexpr double K_MOMENTUM_TOLERANCE = 8.0 * TestSupport::unit_roundoff<float>();

    /**
     * @brief Bounds the error of a float32 direction: the 4096 unit roundoffs five steps of the
     * iteration allow, doubled for the error its normalised input already carries.
     */
    constexpr double K_DIRECTION_TOLERANCE = 8192.0 * TestSupport::unit_roundoff<float>();

    /**
     * @brief Bounds the error of a float64 parameter moved by a direction of two rounds: the
     * rate reaches the kernel as a float32, so a step of at most 0.3 carries less than one
     * unit roundoff of float, and the rounds add roundoffs of double only.
     */
    constexpr double K_STATED_TOLERANCE = 4.0 * TestSupport::unit_roundoff<float>();

    /** @brief Holds the gradient of the first step of a 2 by 3 slot. */
    const std::vector<double> K_FIRST_GRADIENT{0.5, -1.0, 0.25, 2.0, 0.75, -0.5};

    /** @brief Holds the gradient of the second step of a 2 by 3 slot. */
    const std::vector<double> K_SECOND_GRADIENT{-1.5, 0.5, 1.0, 0.25, -2.0, 0.75};

    /** @brief Provides the host backend, slots and the run of one step of a direction. */
    class MuonDirectionTest
    {
        protected:
            /** @brief Returns a tensor of @p extents and @p dtype. */
            SushiBLAS::Tensor make_tensor(const std::vector<int64_t>& extents, DType dtype)
            {
                Result<SushiBLAS::Tensor> tensor = allocate_tensor(
                    backend.engine(),
                    SushiRuntime::span<const int64_t>(extents.data(), extents.size()), dtype);
                EXPECT_TRUE(tensor.status().is_ok());
                return std::move(tensor).value();
            }

            /** @brief Returns a slot "weight" of @p extents whose parameter holds ones. */
            Optim::ParameterSlot make_slot(const std::vector<int64_t>& extents,
                                           DType dtype = DType::Float32)
            {
                Optim::ParameterSlot slot;
                slot.name = "weight";
                slot.parameter = make_tensor(extents, dtype);
                slot.gradient = make_tensor(extents, dtype);
                const std::size_t elements = static_cast<std::size_t>(slot.parameter.num_elements);
                SaTest::write_tensor(slot.parameter, std::vector<double>(elements, 1.0));
                SaTest::write_tensor(slot.gradient, std::vector<double>(elements, 0.0));
                return slot;
            }

            /** @brief Returns the direction of @p slot with its momentum at zero. */
            MuonDirection make_direction(const Optim::ParameterSlot& slot)
            {
                Result<MuonDirection> made = MuonDirection::make(backend.engine(), slot);
                EXPECT_TRUE(made.status().is_ok());
                SA_EXPECT_OK(SushiAI::Detail::record_and_run(
                    backend, [&](SushiBLAS::TaskRecorder& recorder) -> Status
                {
                    made.value().record_reset(recorder, backend.engine());
                    return Status();
                }));
                return std::move(made).value();
            }

            /**
             * @brief Returns the direction of @p slot made with @p options, its momentum at zero.
             */
            MuonDirection make_direction(const Optim::ParameterSlot& slot,
                                         Optim::MuonDirectionOptions options)
            {
                Result<MuonDirection> made =
                    MuonDirection::make(backend.engine(), slot, std::move(options));
                EXPECT_TRUE(made.status().is_ok());

                SA_EXPECT_OK(SushiAI::Detail::record_and_run(
                    backend, [&](SushiBLAS::TaskRecorder& recorder) -> Status
                {
                    made.value().record_reset(recorder, backend.engine());
                    return Status();
                }));

                return std::move(made).value();
            }

            /**
             * @brief Returns the scalars of one direction, written for @p nesterov.
             * @param decay_factor What the applying task multiplies the parameter by.
             */
            Optim::StepScalars make_scalars(const MuonDirection& direction, bool nesterov,
                                            double decay_factor = 1.0)
            {
                Result<Optim::StepScalars> scalars =
                    Optim::StepScalars::make(backend.engine(), Optim::K_MUON_SCALAR_COUNT);
                EXPECT_TRUE(scalars.status().is_ok());
                MuonStep step;
                step.momentum = K_BETA;
                step.nesterov = nesterov;
                step.rate = K_RATE;
                step.decay_factor = decay_factor;
                direction.write_scalars(scalars.value(), 0, step);
                return std::move(scalars).value();
            }

            /**
             * @brief Writes @p gradient to @p slot, runs one step and returns its task count.
             * @param apply Whether the step also applies the direction to the parameter.
             */
            std::size_t step(MuonDirection& direction, Optim::ParameterSlot& slot,
                             const Optim::StepScalars& scalars,
                             const std::vector<double>& gradient, bool apply = false,
                             const SushiBLAS::Tensor* overflow = nullptr,
                             const SushiBLAS::Tensor* clip = nullptr)
            {
                SaTest::write_tensor(slot.gradient, gradient);
                std::size_t recorded = 0;
                SA_EXPECT_OK(SushiAI::Detail::record_and_run(
                    backend, [&](SushiBLAS::TaskRecorder& recorder) -> Status
                {
                    const float* const tuple = scalars.device_pointer();
                    recorded = direction.record(recorder, slot.gradient, tuple, overflow, clip);
                    if (apply)
                        recorded += direction.record_apply(recorder, slot.parameter, tuple,
                                                           overflow);
                    return Status();
                }));
                return recorded;
            }

            /** @brief Returns a one-element tensor of @p dtype that holds @p value. */
            SushiBLAS::Tensor make_scalar(DType dtype, double value)
            {
                SushiBLAS::Tensor tensor = make_tensor({1}, dtype);
                SaTest::write_tensor(tensor, std::vector<double>{value});
                return tensor;
            }

            /** @brief Holds the host adapter the direction allocates from and runs on. */
            HostExecutionBackend backend;
    };

    /** @brief Provides the host backend to the cases that take no row. */
    class Small_MuonDirection : public MuonDirectionTest, public ::testing::Test
    {
    };

    /** @brief Names one slot and the matrix Muon reads it as. */
    struct ExtentsRow
    {
        const char* name;            /**< What the row is called in a test's name. */
        std::vector<int64_t> tensor; /**< The extents of the parameter's tensor. */
        std::vector<int64_t> stated; /**< The layer shape the binder states; empty for none. */
        bool is_matrix;              /**< Whether the slot is a matrix to Muon. */
        int64_t rows;                /**< The rows expected of a matrix. */
        int64_t columns;             /**< The columns expected of a matrix. */
        double scale;                /**< The scale expected of a matrix. */
    };

    /** @brief Provides the host backend to each extents row. */
    class Small_MuonMatrixExtents : public MuonDirectionTest,
                                    public ::testing::TestWithParam<ExtentsRow>
    {
    };

    /** @brief Names a row's test by the row's own name. */
    std::string extents_row_name(const ::testing::TestParamInfo<ExtentsRow>& info)
    {
        return info.param.name;
    }

    /** @brief Returns the momentum two steps of K_BETA leave of the two gradients. */
    std::vector<double> momentum_after_two_steps()
    {
        const std::vector<double> first =
            MuonTest::blended(K_FIRST_GRADIENT, 1.0 - K_BETA, K_FIRST_GRADIENT, 0.0);
        return MuonTest::blended(first, K_BETA, K_SECOND_GRADIENT, 1.0 - K_BETA);
    }

    /** @brief Returns the orthogonalised, normalised @p staged as a 2 by 3 matrix. */
    std::vector<double> direction_of(const std::vector<double>& staged)
    {
        return MuonTest::orthogonalised(
                   MuonTest::Matrix{2, 3, MuonTest::normalised(staged, Optim::K_MUON_EPSILON)})
            .values;
    }
} // namespace

/** @brief Tests that the extents and the scale of a slot follow its layer shape. */
TEST_P(Small_MuonMatrixExtents, TheExtentsFollowTheLayerShape)
{
    const ExtentsRow& row = GetParam();
    Optim::ParameterSlot slot = make_slot(row.tensor);
    if (!row.stated.empty())
        slot.original_shape = SaTest::require_value(Shape::make(
            SushiRuntime::span<const int64_t>(row.stated.data(), row.stated.size())));

    const std::optional<Optim::MatrixExtents> extents = Optim::muon_matrix_extents(slot);

    ASSERT_EQ(extents.has_value(), row.is_matrix);
    if (row.is_matrix)
    {
        EXPECT_EQ(extents->rows, row.rows);
        EXPECT_EQ(extents->columns, row.columns);
        EXPECT_DOUBLE_EQ(extents->scale, row.scale);
    }
}

INSTANTIATE_TEST_SUITE_P(
    Rows, Small_MuonMatrixExtents,
    ::testing::Values(
        ExtentsRow{"AVectorIsNone", {6}, {}, false, 0, 0, 0.0},
        ExtentsRow{"OneRowIsNone", {1, 6}, {}, false, 0, 0, 0.0},
        ExtentsRow{"OneColumnIsNone", {6, 1}, {}, false, 0, 0, 0.0},
        ExtentsRow{"AWideMatrixTakesNoScale", {2, 8}, {}, true, 2, 8, 1.0},
        ExtentsRow{"ATallMatrixScalesByRowsOverColumns", {8, 2}, {}, true, 8, 2, 2.0},
        ExtentsRow{"AKernelScalesByHeightOverWidth", {2, 3, 1, 2}, {}, true, 2, 6,
                   std::sqrt(3.0)},
        ExtentsRow{"AWideKernelTakesNoScale", {2, 1, 3, 2}, {}, true, 2, 6, 1.0},
        ExtentsRow{"ARankThreeSlotScalesByLastOverMiddle", {2, 2, 6}, {}, true, 2, 12,
                   std::sqrt(3.0)},
        ExtentsRow{"TheStatedShapeDecides", {12}, {3, 4}, true, 3, 4, 1.0}),
    extents_row_name);

/** @brief Tests that a slot that is no matrix is refused. */
TEST_F(Small_MuonDirection, ASlotThatIsNoMatrixIsRefused)
{
    const Optim::ParameterSlot slot = make_slot({6});

    SA_EXPECT_FAILURE(MuonDirection::make(backend.engine(), slot),
                      StatusCode::InvalidDescription, "'weight'", "is none");
}

/** @brief Tests that a stated shape of another element count than the tensor is refused. */
TEST_F(Small_MuonDirection, AStatedShapeOfAnotherSizeIsRefused)
{
    Optim::ParameterSlot slot = make_slot({6});
    slot.original_shape = Shape{2, 4};

    SA_EXPECT_FAILURE(MuonDirection::make(backend.engine(), slot),
                      StatusCode::InvalidDescription, "8 elements", "holds 6");
}

/** @brief Tests that a matrix of an integer element type is refused. */
TEST_F(Small_MuonDirection, AnIntegerParameterIsRefused)
{
    const Optim::ParameterSlot slot = make_slot({2, 3}, DType::Int32);

    SA_EXPECT_FAILURE(MuonDirection::make(backend.engine(), slot),
                      StatusCode::InvalidDescription, "float32 or float64 parameter");
}

/** @brief Tests that the first step leaves one minus beta of the gradient in the momentum. */
TEST_F(Small_MuonDirection, TheMomentumKeepsOneMinusBetaOfTheFirstGradient)
{
    Optim::ParameterSlot slot = make_slot({2, 3});
    MuonDirection direction = make_direction(slot);
    const Optim::StepScalars scalars = make_scalars(direction, true);

    step(direction, slot, scalars, K_FIRST_GRADIENT);

    const std::vector<double> expected =
        MuonTest::blended(K_FIRST_GRADIENT, 1.0 - K_BETA, K_FIRST_GRADIENT, 0.0);
    EXPECT_THAT(SaTest::read_tensor(direction.momentum()),
                ::testing::Pointwise(::testing::DoubleNear(K_MOMENTUM_TOLERANCE), expected));
}

/** @brief Tests that Nesterov's direction orthogonalises the look-ahead of the momentum. */
TEST_F(Small_MuonDirection, TheDirectionOrthogonalisesTheLookAhead)
{
    Optim::ParameterSlot slot = make_slot({2, 3});
    MuonDirection direction = make_direction(slot);
    const Optim::StepScalars scalars = make_scalars(direction, true);

    step(direction, slot, scalars, K_FIRST_GRADIENT);
    step(direction, slot, scalars, K_SECOND_GRADIENT);

    const std::vector<double> ahead = MuonTest::blended(momentum_after_two_steps(), K_BETA,
                                                        K_SECOND_GRADIENT, 1.0 - K_BETA);
    EXPECT_THAT(SaTest::read_tensor(direction.direction()),
                ::testing::Pointwise(::testing::DoubleNear(K_DIRECTION_TOLERANCE),
                                     direction_of(ahead)));
}

/** @brief Tests that the direction orthogonalises the momentum itself without Nesterov. */
TEST_F(Small_MuonDirection, WithoutNesterovTheDirectionOrthogonalisesTheMomentum)
{
    Optim::ParameterSlot slot = make_slot({2, 3});
    MuonDirection direction = make_direction(slot);
    const Optim::StepScalars scalars = make_scalars(direction, false);

    step(direction, slot, scalars, K_FIRST_GRADIENT);
    step(direction, slot, scalars, K_SECOND_GRADIENT);

    EXPECT_THAT(SaTest::read_tensor(direction.direction()),
                ::testing::Pointwise(::testing::DoubleNear(K_DIRECTION_TOLERANCE),
                                     direction_of(momentum_after_two_steps())));
}

/** @brief Tests that a clip factor scales the gradient the momentum takes. */
TEST_F(Small_MuonDirection, AClipFactorScalesTheGradientTheMomentumTakes)
{
    Optim::ParameterSlot slot = make_slot({2, 3});
    MuonDirection direction = make_direction(slot);
    const Optim::StepScalars scalars = make_scalars(direction, true);
    const SushiBLAS::Tensor clip = make_scalar(DType::Float32, 0.5);

    step(direction, slot, scalars, K_FIRST_GRADIENT, false, nullptr, &clip);

    const std::vector<double> expected =
        MuonTest::blended(K_FIRST_GRADIENT, 0.5 * (1.0 - K_BETA), K_FIRST_GRADIENT, 0.0);
    EXPECT_THAT(SaTest::read_tensor(direction.momentum()),
                ::testing::Pointwise(::testing::DoubleNear(K_MOMENTUM_TOLERANCE), expected));
}

/** @brief Tests that a step that counted an overflow leaves the momentum at zero. */
TEST_F(Small_MuonDirection, AnOverflowedStepLeavesTheMomentum)
{
    Optim::ParameterSlot slot = make_slot({2, 3});
    MuonDirection direction = make_direction(slot);
    const Optim::StepScalars scalars = make_scalars(direction, true);
    const SushiBLAS::Tensor overflow = make_scalar(DType::Int64, 1.0);

    step(direction, slot, scalars, K_FIRST_GRADIENT, false, &overflow);

    EXPECT_THAT(SaTest::read_tensor(direction.momentum()),
                ::testing::Each(::testing::Eq(0.0)));
}

/** @brief Tests that a step that counted an overflow leaves the parameter as it is. */
TEST_F(Small_MuonDirection, AnOverflowedStepLeavesTheParameter)
{
    Optim::ParameterSlot slot = make_slot({2, 3});
    MuonDirection direction = make_direction(slot);
    const Optim::StepScalars scalars = make_scalars(direction, true);
    const SushiBLAS::Tensor overflow = make_scalar(DType::Int64, 1.0);

    step(direction, slot, scalars, K_FIRST_GRADIENT, true, &overflow);

    EXPECT_THAT(SaTest::read_tensor(slot.parameter), ::testing::Each(::testing::Eq(1.0)));
}

/** @brief Tests that the applying task subtracts rate times scale times the direction. */
TEST_F(Small_MuonDirection, TheApplyingTaskSubtractsTheScaledDirection)
{
    const std::vector<double> gradient{0.5, -1.0, 0.25, 2.0, 0.75, -0.5, 1.5, 0.125};
    Optim::ParameterSlot slot = make_slot({4, 2});
    MuonDirection direction = make_direction(slot);
    const Optim::StepScalars scalars = make_scalars(direction, true);

    step(direction, slot, scalars, gradient, true);

    // One step orthogonalises the gradient: the momentum and its look-ahead are multiples.
    const std::vector<double> orthogonal =
        MuonTest::orthogonalised(
            MuonTest::Matrix{4, 2, MuonTest::normalised(gradient, Optim::K_MUON_EPSILON)})
            .values;
    const std::vector<double> expected = MuonTest::blended(
        std::vector<double>(gradient.size(), 1.0), 1.0, orthogonal, -K_RATE * std::sqrt(2.0));
    EXPECT_THAT(SaTest::read_tensor(slot.parameter),
                ::testing::Pointwise(::testing::DoubleNear(K_DIRECTION_TOLERANCE), expected));
}

/** @brief Tests that a direction reports three tasks before the 25 of its iteration. */
TEST_F(Small_MuonDirection, TheDirectionReportsThreeTasksBeforeItsIteration)
{
    Optim::ParameterSlot slot = make_slot({2, 3});
    MuonDirection direction = make_direction(slot);
    const Optim::StepScalars scalars = make_scalars(direction, true);

    EXPECT_EQ(step(direction, slot, scalars, K_FIRST_GRADIENT), 28u);
}

/** @brief Tests that the applying task multiplies the parameter by the decay factor first. */
TEST_F(Small_MuonDirection, TheApplyingTaskDecaysTheParameterFirst)
{
    const std::vector<double> gradient{0.5, -1.0, 0.25, 2.0, 0.75, -0.5, 1.5, 0.125};
    Optim::ParameterSlot slot = make_slot({4, 2});
    MuonDirection direction = make_direction(slot);
    const Optim::StepScalars scalars = make_scalars(direction, true, 0.75);

    step(direction, slot, scalars, gradient, true);

    const std::vector<double> orthogonal =
        MuonTest::orthogonalised(
            MuonTest::Matrix{4, 2, MuonTest::normalised(gradient, Optim::K_MUON_EPSILON)})
            .values;
    const std::vector<double> expected = MuonTest::blended(
        std::vector<double>(gradient.size(), 1.0), 0.75, orthogonal, -K_RATE * std::sqrt(2.0));

    EXPECT_THAT(SaTest::read_tensor(slot.parameter),
                ::testing::Pointwise(::testing::DoubleNear(K_DIRECTION_TOLERANCE), expected));
}

/** @brief Tests that a stated schedule and a stated scale replace the five rounds and the ratio. */
TEST_F(Small_MuonDirection, AStatedScheduleAndScaleReplaceTheDefaults)
{
    const std::vector<MuonTest::Triple> triples = MuonTest::polar_express(2);
    Optim::MuonDirectionOptions options;
    options.schedule = {Optim::IterationCoefficients{triples[0].a, triples[0].b, triples[0].c},
                        Optim::IterationCoefficients{triples[1].a, triples[1].b, triples[1].c}};
    options.scale = 3.0;
    Optim::ParameterSlot slot = make_slot({2, 3}, DType::Float64);
    MuonDirection direction = make_direction(slot, std::move(options));
    const Optim::StepScalars scalars = make_scalars(direction, false);

    const std::size_t recorded = step(direction, slot, scalars, K_FIRST_GRADIENT, true);

    // The first momentum is one minus beta of the gradient, and epsilon does not scale with it.
    const std::vector<double> momentum =
        MuonTest::blended(K_FIRST_GRADIENT, 1.0 - K_BETA, K_FIRST_GRADIENT, 0.0);
    const std::vector<double> orthogonal =
        MuonTest::iterated(
            MuonTest::Matrix{2, 3, MuonTest::normalised(momentum, Optim::K_MUON_EPSILON)},
            triples)
            .values;
    const std::vector<double> expected = MuonTest::blended(
        std::vector<double>(orthogonal.size(), 1.0), 1.0, orthogonal, -K_RATE * 3.0);

    EXPECT_THAT(SaTest::read_tensor(slot.parameter),
                ::testing::Pointwise(::testing::DoubleNear(K_STATED_TOLERANCE), expected));
    EXPECT_EQ(direction.scale(), 3.0);
    EXPECT_EQ(direction.task_count(), 14u);
    EXPECT_EQ(recorded, 15u);
}

/** @brief Tests that a scale that is not positive is refused. */
TEST_F(Small_MuonDirection, AScaleThatIsNotPositiveIsRefused)
{
    const Optim::ParameterSlot slot = make_slot({2, 3});
    Optim::MuonDirectionOptions options;
    options.scale = 0.0;

    SA_EXPECT_FAILURE(MuonDirection::make(backend.engine(), slot, std::move(options)),
                      StatusCode::InvalidDescription, "'weight'", "positive finite factor");
}
