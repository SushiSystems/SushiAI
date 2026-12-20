/**************************************************************************/
/* test_agreement_mask.cpp                                                */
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
 * @file test_agreement_mask.cpp
 * @brief Tests AgreementMask: the elements it marks and the mean it divides them by.
 * @author Mustafa Garip
 * @see tests/core/optim/test_agreement_mask.md
 */

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiRuntime/core/span.hpp>

#include <SushiAI/allocation/allocation.hpp>
#include <SushiAI/execution/execution.hpp>
#include <SushiAI/execution/host_execution_backend.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/optim/agreement_mask.hpp>
#include <SushiAI/optim/optimizer.hpp>
#include <SushiAI/optim/step_scalars.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>

#include <tolerance.hpp>

using namespace SushiAI;
using Optim::AgreementMask;
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief Bounds the error of one float32 division of a value of order one. */
    constexpr double K_TOLERANCE = 2.0 * TestSupport::unit_roundoff<float>();

    /** @brief Names what one mask is taken over, in the units a case states. */
    struct MaskCase
    {
        std::vector<double> momentum; /**< @brief Holds the momentum before the step. */
        std::vector<double> gradient; /**< @brief Holds the gradient as the step wrote it. */
        float beta = 0.5f;            /**< @brief Holds the weight of the momentum. */
        float inverse_scale = 1.0f;   /**< @brief Holds 1 / the gradient loss scale. */
        double clip = 0.0;            /**< @brief Holds the clip factor, or 0 for no clip. */
    };

    /** @brief Provides the host backend and the mask of one slot. */
    class Small_AgreementMask : public ::testing::Test
    {
        protected:
            /** @brief Returns a float32 tensor that holds @p values. */
            SushiBLAS::Tensor tensor_of(const std::vector<double>& values)
            {
                const int64_t elements = static_cast<int64_t>(values.size());
                SushiBLAS::Tensor made = SaTest::require_value(
                    allocate_tensor(backend.engine(), Shape{elements}, DType::Float32));
                SaTest::write_tensor(made, values);
                return made;
            }

            /** @brief Records and runs the mask of @p stated; returns what the mask holds. */
            std::vector<double> mask_of(const MaskCase& stated)
            {
                SushiBLAS::Tensor gradient = tensor_of(stated.gradient);
                SushiBLAS::Tensor momentum = tensor_of(stated.momentum);
                SushiBLAS::Tensor clip = tensor_of({stated.clip});

                std::vector<Optim::ParameterSlot> slots;
                slots.push_back(Optim::ParameterSlot{"weight", tensor_of(stated.gradient),
                                                     gradient});
                const std::unique_ptr<AgreementMask> mask = SaTest::require_value(
                    AgreementMask::make(backend.engine(), slots));

                Optim::StepScalars scalars =
                    SaTest::require_value(Optim::StepScalars::make(backend.engine(), 3));
                const std::array<float, 3> values{stated.beta, 1.0f - stated.beta,
                                                  stated.inverse_scale};
                scalars.write(SushiRuntime::span<const float>(values.data(), values.size()));

                Optim::AgreementOperands operands;
                operands.gradient = &gradient;
                operands.momentum = &momentum;
                operands.beta = scalars.device_pointer();
                operands.inverse_loss_scale = scalars.device_pointer() + 2;
                operands.clip = stated.clip == 0.0 ? nullptr : &clip;

                SA_EXPECT_OK(SushiAI::Detail::record_and_run(
                    backend, [&](SushiBLAS::TaskRecorder& recorder) -> Status
                {
                    recorded_mask = mask->record(recorder, 0, operands);
                    return Status();
                }));
                return SaTest::read_tensor(recorded_mask);
            }

            /** @brief Holds the host adapter the mask allocates from and runs on. */
            HostExecutionBackend backend;

            /** @brief Holds the tensor the last record() returned. */
            SushiBLAS::Tensor recorded_mask;
    };
} // namespace

/** @brief Tests that a mask is kept for every slot it was made over. */
TEST_F(Small_AgreementMask, AMaskIsKeptForEverySlot)
{
    std::vector<Optim::ParameterSlot> slots;
    slots.push_back(Optim::ParameterSlot{"a", tensor_of({1.0}), tensor_of({1.0})});
    slots.push_back(Optim::ParameterSlot{"b", tensor_of({1.0, 2.0}), tensor_of({1.0, 2.0})});

    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<AgreementMask> mask,
                            AgreementMask::make(backend.engine(), slots));

    EXPECT_EQ(mask->slot_count(), 2u);
}

/** @brief Tests that the one element whose blend agrees with its gradient holds 1 / mean. */
TEST_F(Small_AgreementMask, AnElementWhoseBlendAgreesWithItsGradientIsMarked)
{
    MaskCase stated;
    stated.momentum = {1.0, -1.0, 1.0, -4.0};
    stated.gradient = {1.0, 1.0, -1.0, 1.0};

    // The blends are 1, 0, 0 and -1.5: one element of four agrees.
    EXPECT_THAT(mask_of(stated), ::testing::Pointwise(::testing::DoubleNear(K_TOLERANCE),
                                                      std::vector<double>{4.0, 0.0, 0.0, 0.0}));
}

/** @brief Tests that a mask every element agrees in holds ones. */
TEST_F(Small_AgreementMask, AMaskEveryElementAgreesInHoldsOnes)
{
    MaskCase stated;
    stated.momentum = {1.0, -1.0, 0.0, 2.0};
    stated.gradient = {2.0, -0.5, 3.0, 0.25};

    EXPECT_THAT(mask_of(stated), ::testing::Pointwise(::testing::DoubleNear(K_TOLERANCE),
                                                      std::vector<double>{1.0, 1.0, 1.0, 1.0}));
}

/** @brief Tests that a mask no element agrees in holds zeros and no value that is not finite. */
TEST_F(Small_AgreementMask, AMaskNoElementAgreesInHoldsZeros)
{
    MaskCase stated;
    stated.momentum = {-4.0, 4.0};
    stated.gradient = {1.0, -1.0};

    EXPECT_EQ(mask_of(stated), (std::vector<double>{0.0, 0.0}));
}

/** @brief Tests that an element with a gradient of zero agrees with nothing. */
TEST_F(Small_AgreementMask, AGradientOfZeroAgreesWithNothing)
{
    MaskCase stated;
    stated.momentum = {1.0, 1.0};
    stated.gradient = {0.0, 1.0};

    EXPECT_THAT(mask_of(stated), ::testing::Pointwise(::testing::DoubleNear(K_TOLERANCE),
                                                      std::vector<double>{0.0, 2.0}));
}

/** @brief Tests that a mean under the floor divides by the floor. */
TEST_F(Small_AgreementMask, AMeanUnderTheFloorDividesByTheFloor)
{
    MaskCase stated;
    stated.momentum = std::vector<double>(2000, -4.0);
    stated.gradient = std::vector<double>(2000, 1.0);
    stated.momentum[0] = 1.0;

    const std::vector<double> held = mask_of(stated);

    // One element of 2000 agrees: the mean 0.0005 is under the floor 0.001, itself rounded.
    EXPECT_NEAR(held[0], 1000.0, 1000.0 * 2.0 * K_TOLERANCE);
}

/** @brief Tests that the loss scale is taken out of the gradient before the blend. */
TEST_F(Small_AgreementMask, TheLossScaleIsTakenOutBeforeTheBlend)
{
    MaskCase stated;
    stated.momentum = {-1.0, 1.0};
    stated.gradient = {4.0, 4.0};
    stated.inverse_scale = 0.25f;

    // The gradients are 1: the blends are 0 and 1. Left scaled, the first would be 1.5.
    EXPECT_THAT(mask_of(stated), ::testing::Pointwise(::testing::DoubleNear(K_TOLERANCE),
                                                      std::vector<double>{0.0, 2.0}));
}

/** @brief Tests that the clip factor is applied to the gradient before the blend. */
TEST_F(Small_AgreementMask, TheClipFactorIsAppliedBeforeTheBlend)
{
    MaskCase stated;
    stated.momentum = {-1.0, 1.0};
    stated.gradient = {4.0, 4.0};
    stated.clip = 0.25;

    EXPECT_THAT(mask_of(stated), ::testing::Pointwise(::testing::DoubleNear(K_TOLERANCE),
                                                      std::vector<double>{0.0, 2.0}));
}
