/**************************************************************************/
/* test_optimizer.cpp                                                     */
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
 * @file test_optimizer.cpp
 * @brief Tests that weight decay reaches the slots that take it and no other.
 * @author Mustafa Garip
 */

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/config/value.hpp>
#include <SushiAI/allocation/allocation.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/execution/execution.hpp>
#include <SushiAI/execution/host_execution_backend.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/step_recording.hpp>
#include <SushiAI/optim/adamw.hpp>
#include <SushiAI/optim/clip_by_global_norm.hpp>
#include <SushiAI/optim/clip_by_value.hpp>
#include <SushiAI/optim/gradient_transform_chain.hpp>
#include <SushiAI/optim/optimizer.hpp>
#include <SushiAI/optim/optimizer_registry.hpp>
#include <SushiAI/optim/sgd.hpp>
#include <SushiAI/optim/zero_non_finite.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>

using namespace SushiAI;
// SaTest stays reachable inside a TEST_F body; see tests/core/optim/README.md.
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief Holds the elements of each parameter. */
    constexpr std::int64_t K_ELEMENTS = 3;

    /** @brief Holds the value every parameter starts at. */
    constexpr double K_START = 2.0;

    /** @brief Holds the rate of both optimizers. */
    constexpr double K_RATE = 0.5;

    /** @brief Holds the decay of both optimizers. */
    constexpr double K_DECAY = 0.5;

    /**
     * @brief Holds a parameter after one decayed update of a zero gradient, for both rules.
     *
     * Every factor is a power of two, so the product is exact in float32: 2 * (1 - 0.5 * 0.5).
     */
    constexpr double K_DECAYED = K_START * (1.0 - K_RATE * K_DECAY);

    /** @brief Holds what one update applies. */
    struct UpdateRow
    {
        double rate;     /**< The step size. */
        double momentum; /**< The momentum. */
    };

    /**
     * @brief The rate and momentum of six updates warming over four: the rate from 0.25 to
     *        K_RATE, the momentum from 0 to 0.5.
     */
    constexpr std::array<UpdateRow, 6> K_UPDATE_TABLE = {{
        {0.3125, 0.125},
        {0.375, 0.25},
        {0.4375, 0.375},
        {K_RATE, 0.5},
        {K_RATE, 0.5},
        {K_RATE, 0.5},
    }};

    /** @brief Returns K_START after SGD took @p rows over a gradient of one and @p decay. */
    double weight_behind(const std::array<UpdateRow, 6>& rows, double decay) noexcept
    {
        double weight = K_START;
        double buffer = 0.0;
        for (const UpdateRow& row : rows)
        {
            buffer = row.momentum * buffer + 1.0 + decay * weight;
            weight -= row.rate * buffer;
        }

        return weight;
    }

    /** @brief Holds the values of the two parameters after one update. */
    struct Updated
    {
        std::vector<double> weight; /**< The slot that decays unless the optimizer says all. */
        std::vector<double> bias;   /**< The slot that never takes the grouped decay. */
    };

    /** @brief Returns @p value once per element of a parameter. */
    std::vector<double> each(double value)
    {
        return std::vector<double>(static_cast<std::size_t>(K_ELEMENTS), value);
    }

    /** @brief Provides a host backend and two slots of zero gradient, the second without decay. */
    class Small_ParameterDecay : public ::testing::Test
    {
        protected:
            /** @brief Returns "weight", which decays, then "bias", which does not. */
            std::vector<Optim::ParameterSlot> make_slots()
            {
                std::vector<Optim::ParameterSlot> slots;
                slots.push_back(make_slot("weight", true));
                slots.push_back(make_slot("bias", false));
                return slots;
            }

            /** @brief Steps @p optimizer once and returns the values of its two parameters. */
            Updated updated_by_one_step(Optim::Optimizer& optimizer)
            {
                const SushiBLAS::Tensor first = optimizer.parameters()[0].parameter;
                const SushiBLAS::Tensor second = optimizer.parameters()[1].parameter;

                SA_EXPECT_OK(optimizer.step());

                return Updated{SaTest::read_tensor(first), SaTest::read_tensor(second)};
            }

            /** @brief Returns SGD options of K_RATE and K_DECAY with the kernel @p kernel. */
            static Optim::SGDOptions sgd_options(Optim::UpdateKernel kernel)
            {
                Optim::SGDOptions options;
                options.learning_rate = K_RATE;
                options.weight_decay = K_DECAY;
                options.kernel = kernel;
                return options;
            }

            /** @brief Returns AdamW options of K_RATE and K_DECAY with the kernel @p kernel. */
            static Optim::AdamWOptions adamw_options(Optim::UpdateKernel kernel)
            {
                Optim::AdamWOptions options;
                options.learning_rate = K_RATE;
                options.weight_decay = K_DECAY;
                options.kernel = kernel;
                return options;
            }

            /** @brief Holds the host adapter the optimizers are built on. */
            HostExecutionBackend backend;

        private:
            /** @brief Returns one slot called @p name that starts at K_START with no gradient. */
            Optim::ParameterSlot make_slot(const char* name, bool decays)
            {
                Result<SushiBLAS::Tensor> parameter =
                    allocate_tensor(backend.engine(), Shape{K_ELEMENTS}, DType::Float32);
                Result<SushiBLAS::Tensor> gradient =
                    allocate_tensor(backend.engine(), Shape{K_ELEMENTS}, DType::Float32);
                EXPECT_TRUE(parameter.status().is_ok());
                EXPECT_TRUE(gradient.status().is_ok());

                SaTest::write_tensor(parameter.value(), each(K_START));
                SaTest::write_tensor(gradient.value(), each(0.0));

                Optim::ParameterSlot slot{name, std::move(parameter).value(),
                                          std::move(gradient).value()};
                slot.decays = decays;
                return slot;
            }
    };

    /** @brief Provides a host backend and one slot for the death case; it starts a child. */
    class Medium_SetLearningRate : public ::testing::Test
    {
        protected:
            /** @brief Returns one slot "weight" of K_START with a zero gradient. */
            std::vector<Optim::ParameterSlot> make_slots()
            {
                Result<SushiBLAS::Tensor> parameter =
                    allocate_tensor(backend.engine(), Shape{K_ELEMENTS}, DType::Float32);
                Result<SushiBLAS::Tensor> gradient =
                    allocate_tensor(backend.engine(), Shape{K_ELEMENTS}, DType::Float32);
                EXPECT_TRUE(parameter.status().is_ok());
                EXPECT_TRUE(gradient.status().is_ok());

                SaTest::write_tensor(parameter.value(), each(K_START));
                SaTest::write_tensor(gradient.value(), each(0.0));

                std::vector<Optim::ParameterSlot> slots;
                slots.push_back(Optim::ParameterSlot{"weight", std::move(parameter).value(),
                                                     std::move(gradient).value()});
                return slots;
            }

            /** @brief Holds the host adapter the optimizer is built on. */
            HostExecutionBackend backend;
    };

    /** @brief Runs a case once per update kernel. */
    class Small_ParameterDecayKernel : public Small_ParameterDecay,
                                       public ::testing::WithParamInterface<Optim::UpdateKernel>
    {

    };

    /** @brief Runs a case once per optimizer type of the registry. */
    class Small_ParameterDecayType : public Small_ParameterDecay,
                                     public ::testing::WithParamInterface<std::string_view>
    {
        protected:
            /** @brief Returns the optimizer of the row's type built on @p attributes. */
            std::unique_ptr<Optim::Optimizer> make_from(std::string_view attributes)
            {
                Result<std::unique_ptr<Optim::Optimizer>> made = Optim::make_optimizer(
                    backend, GetParam(), make_slots(),
                    SushiAI::Test::require_value(Config::parse_json(attributes, "<test>")),
                    "optimizer");
                EXPECT_TRUE(made.status().is_ok());
                return std::move(made).value();
            }
    };

    /** @brief Names an optimizer type and the kernel its update is spelled with. */
    struct GroupRow
    {
        std::string name;           /**< Names the row in the test's name. */
        bool adamw;                 /**< Whether the row builds an AdamW; SGD otherwise. */
        Optim::UpdateKernel kernel; /**< The kernel of the update. */
    };

    /** @brief Runs a case once per optimizer type and update kernel, over two groups. */
    class Small_OptimizerGroups : public Small_ParameterDecay,
                                  public ::testing::WithParamInterface<GroupRow>
    {
        protected:
            /** @brief Returns "weight" in group 0 and "bias" in group 1, both decaying. */
            std::vector<Optim::ParameterSlot> make_grouped_slots()
            {
                std::vector<Optim::ParameterSlot> slots = make_slots();
                slots[1].decays = true;
                slots[1].group_id = 1;
                return slots;
            }

            /**
             * @brief Builds the optimizer of the row over the two slots.
             * @param second The group of "bias"; "weight" is in a group that changes nothing.
             */
            Result<std::unique_ptr<Optim::Optimizer>> make_grouped(
                const Optim::ParameterGroup& second, bool decay_all = false)
            {
                std::vector<Optim::ParameterGroup> groups{Optim::ParameterGroup{}, second};
                std::unique_ptr<Optim::Optimizer> base;
                if (GetParam().adamw)
                {
                    Optim::AdamWOptions options = adamw_options(GetParam().kernel);
                    options.decay_all = decay_all;
                    SA_TRY_ASSIGN(base, Optim::AdamW::make(backend, make_grouped_slots(), options,
                                                           std::move(groups)));
                }
                else
                {
                    Optim::SGDOptions options = sgd_options(GetParam().kernel);
                    options.decay_all = decay_all;
                    SA_TRY_ASSIGN(base, Optim::SGD::make(backend, make_grouped_slots(), options,
                                                         std::move(groups)));
                }
                return Result<std::unique_ptr<Optim::Optimizer>>(std::move(base));
            }
    };

    /** @brief Provides an SGD of K_RATE with no decay, whose weight gradient a case writes. */
    class Small_OptimizerTransforms : public Small_ParameterDecay
    {
        protected:
            /** @brief Returns an SGD of K_RATE and no decay over the two slots. */
            std::unique_ptr<Optim::SGD> plain_sgd(
                Optim::UpdateKernel kernel = Optim::UpdateKernel::Fused)
            {
                Optim::SGDOptions options;
                options.learning_rate = K_RATE;
                options.kernel = kernel;
                return SaTest::require_value(Optim::SGD::make(backend, make_slots(), options));
            }

            /** @brief Returns the slots of @p optimizer as the span a transform is made over. */
            static SushiRuntime::span<const Optim::ParameterSlot> slots_of(
                const Optim::Optimizer& optimizer)
            {
                return SushiRuntime::span<const Optim::ParameterSlot>(
                    optimizer.parameters().data(), optimizer.parameters().size());
            }

            /** @brief Returns a ZeroNonFinite over the slots of @p optimizer. */
            static std::unique_ptr<Optim::ZeroNonFinite> zero_over(
                const Optim::Optimizer& optimizer)
            {
                return SaTest::require_value(Optim::ZeroNonFinite::make(slots_of(optimizer)));
            }

            /** @brief Writes @p gradient over the gradient of "weight". */
            static void write_weight_gradient(const Optim::Optimizer& optimizer,
                                              const std::vector<double>& gradient)
            {
                SaTest::write_tensor(optimizer.parameters()[0].gradient, gradient);
            }

            /** @brief Records the update of @p optimizer as a compiled step does. */
            void record_into_a_step(Optim::Optimizer& optimizer)
            {
                SA_EXPECT_OK(SushiAI::Detail::record_and_run(
                    backend, [&](SushiBLAS::TaskRecorder& recorder) -> Status
                {
                    return optimizer.record_into_step(Graph::StepRecording(recorder, nullptr))
                        .status();
                }));
            }
    };

    /** @brief Provides the same SGD to the cases that stop the process. */
    class Medium_OptimizerTransformsFatal : public Small_OptimizerTransforms
    {

    };

    /** @brief Holds a quiet NaN. */
    constexpr double K_NAN = std::numeric_limits<double>::quiet_NaN();

    /** @brief Holds the attributes that state a decay and no decay_all. */
    constexpr std::string_view K_GROUPED = R"({"learning_rate": 0.5, "weight_decay": 0.5})";

    /** @brief Holds the attributes that state a decay and decay_all. */
    constexpr std::string_view K_ALL =
        R"({"learning_rate": 0.5, "weight_decay": 0.5, "decay_all": true})";
} // namespace

/** @brief Tests that SGD decays the weight and leaves the bias, whichever kernel runs. */
TEST_P(Small_ParameterDecayKernel, SGDDecaysOnlyTheSlotsThatTakeIt)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Optim::SGD> optimizer,
                            Optim::SGD::make(backend, make_slots(), sgd_options(GetParam())));

    const Updated after = updated_by_one_step(*optimizer);

    EXPECT_EQ(after.weight, each(K_DECAYED));
    EXPECT_EQ(after.bias, each(K_START));
}

/** @brief Tests that AdamW decays the weight and leaves the bias, whichever kernel runs. */
TEST_P(Small_ParameterDecayKernel, AdamWDecaysOnlyTheSlotsThatTakeIt)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Optim::AdamW> optimizer,
                            Optim::AdamW::make(backend, make_slots(), adamw_options(GetParam())));

    const Updated after = updated_by_one_step(*optimizer);

    EXPECT_EQ(after.weight, each(K_DECAYED));
    EXPECT_EQ(after.bias, each(K_START));
}

INSTANTIATE_TEST_SUITE_P(Rows, Small_ParameterDecayKernel,
                         ::testing::Values(Optim::UpdateKernel::Fused,
                                           Optim::UpdateKernel::Separate));

/** @brief Tests that decay_all makes SGD decay the slot that would not take it. */
TEST_F(Small_ParameterDecay, SGDDecayAllDecaysEverySlot)
{
    Optim::SGDOptions options = sgd_options(Optim::UpdateKernel::Fused);
    options.decay_all = true;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Optim::SGD> optimizer,
                            Optim::SGD::make(backend, make_slots(), options));

    const Updated after = updated_by_one_step(*optimizer);

    EXPECT_EQ(after.weight, each(K_DECAYED));
    EXPECT_EQ(after.bias, each(K_DECAYED));
}

/** @brief Tests that decay_all makes AdamW decay the slot that would not take it. */
TEST_F(Small_ParameterDecay, AdamWDecayAllDecaysEverySlot)
{
    Optim::AdamWOptions options = adamw_options(Optim::UpdateKernel::Fused);
    options.decay_all = true;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Optim::AdamW> optimizer,
                            Optim::AdamW::make(backend, make_slots(), options));

    const Updated after = updated_by_one_step(*optimizer);

    EXPECT_EQ(after.weight, each(K_DECAYED));
    EXPECT_EQ(after.bias, each(K_DECAYED));
}

/** @brief Tests that an optimizer built without the key decay_all leaves the bias alone. */
TEST_P(Small_ParameterDecayType, WithoutTheKeyDecayAllTheBiasIsLeftAlone)
{
    const std::unique_ptr<Optim::Optimizer> optimizer = make_from(K_GROUPED);

    const Updated after = updated_by_one_step(*optimizer);

    EXPECT_EQ(after.weight, each(K_DECAYED));
    EXPECT_EQ(after.bias, each(K_START));
}

/** @brief Tests that the key decay_all reaches the optimizer the registry builds. */
TEST_P(Small_ParameterDecayType, TheKeyDecayAllReachesTheOptimizer)
{
    const std::unique_ptr<Optim::Optimizer> optimizer = make_from(K_ALL);

    const Updated after = updated_by_one_step(*optimizer);

    EXPECT_EQ(after.weight, each(K_DECAYED));
    EXPECT_EQ(after.bias, each(K_DECAYED));
}

INSTANTIATE_TEST_SUITE_P(Rows, Small_ParameterDecayType,
                         ::testing::Values(std::string_view("sgd"), std::string_view("adamw")));

/** @brief Tests that set_learning_rate stops the process on the refusal of check_learning_rate. */
TEST_F(Medium_SetLearningRate, ANegativeRateIsFatal)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Optim::SGD> optimizer,
                            Optim::SGD::make(backend, make_slots(), Optim::SGDOptions{}));

    EXPECT_DEATH(optimizer->set_learning_rate(-0.5),
                 SaTest::death_pattern({"-0.5", "negative or not finite"}));
}

/** @brief Tests that an optimizer built without groups holds one group that changes nothing. */
TEST_P(Small_ParameterDecayType, WithoutGroupsTheOptimizerHoldsOneThatChangesNothing)
{
    const std::unique_ptr<Optim::Optimizer> optimizer = make_from(K_GROUPED);

    ASSERT_EQ(optimizer->groups().size(), 1u);
    EXPECT_EQ(optimizer->groups()[0].lr_scale, 1.0);
    EXPECT_FALSE(optimizer->groups()[0].override_decay);
    EXPECT_TRUE(optimizer->groups()[0].decays);
}

/** @brief Tests that the lr_scale of a group scales the step of its slots and of no other. */
TEST_P(Small_OptimizerGroups, AGroupScalesTheRateOfItsSlots)
{
    Optim::ParameterGroup half;
    half.lr_scale = 0.5;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Optim::Optimizer> optimizer,
                            make_grouped(half));

    const Updated after = updated_by_one_step(*optimizer);

    EXPECT_EQ(after.weight, each(K_DECAYED));
    EXPECT_EQ(after.bias, each(K_START * (1.0 - (K_RATE * 0.5) * K_DECAY)));
}

/** @brief Tests that a group that overrides the decay applies its own to its slots. */
TEST_P(Small_OptimizerGroups, AGroupOverridesTheDecayOfItsSlots)
{
    Optim::ParameterGroup light;
    light.override_decay = true;
    light.weight_decay = 0.125;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Optim::Optimizer> optimizer,
                            make_grouped(light));

    const Updated after = updated_by_one_step(*optimizer);

    EXPECT_EQ(after.weight, each(K_DECAYED));
    EXPECT_EQ(after.bias, each(K_START * (1.0 - K_RATE * 0.125)));
}

/** @brief Tests that a weight_decay without override_decay leaves the optimizer's decay. */
TEST_P(Small_OptimizerGroups, ADecayThatDoesNotOverrideIsNotRead)
{
    Optim::ParameterGroup unread;
    unread.weight_decay = 0.125;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Optim::Optimizer> optimizer,
                            make_grouped(unread));

    const Updated after = updated_by_one_step(*optimizer);

    EXPECT_EQ(after.bias, each(K_DECAYED));
}

/** @brief Tests that a group that does not decay leaves a slot that would. */
TEST_P(Small_OptimizerGroups, AGroupThatDoesNotDecayLeavesItsSlots)
{
    Optim::ParameterGroup still;
    still.decays = false;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Optim::Optimizer> optimizer,
                            make_grouped(still));

    const Updated after = updated_by_one_step(*optimizer);

    EXPECT_EQ(after.weight, each(K_DECAYED));
    EXPECT_EQ(after.bias, each(K_START));
}

/** @brief Tests that decay_all decays a slot of a group that does not decay. */
TEST_P(Small_OptimizerGroups, DecayAllDecaysASlotOfAGroupThatDoesNot)
{
    Optim::ParameterGroup still;
    still.decays = false;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Optim::Optimizer> optimizer,
                            make_grouped(still, true));

    const Updated after = updated_by_one_step(*optimizer);

    EXPECT_EQ(after.bias, each(K_DECAYED));
}

/** @brief Tests that a rate set on the optimizer reaches a group through its lr_scale. */
TEST_P(Small_OptimizerGroups, ARateSetLaterIsScaledByTheGroup)
{
    Optim::ParameterGroup half;
    half.lr_scale = 0.5;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Optim::Optimizer> optimizer,
                            make_grouped(half));
    optimizer->set_learning_rate(0.25);

    const Updated after = updated_by_one_step(*optimizer);

    EXPECT_EQ(after.weight, each(K_START * (1.0 - 0.25 * K_DECAY)));
    EXPECT_EQ(after.bias, each(K_START * (1.0 - (0.25 * 0.5) * K_DECAY)));
}

/** @brief Tests that a warming group steps from its initial rate towards its own. */
TEST_P(Small_OptimizerGroups, AWarmupStartsItsSlotsAtTheirInitialRate)
{
    Optim::ParameterGroup warming;
    warming.warmup_steps = 4;
    warming.warmup_initial_lr = 0.25;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Optim::Optimizer> optimizer,
                            make_grouped(warming));

    const Updated after = updated_by_one_step(*optimizer);

    // The first of four updates has come a quarter of the way from 0.25 to K_RATE.
    EXPECT_EQ(after.weight, each(K_DECAYED));
    EXPECT_EQ(after.bias, each(K_START * (1.0 - 0.3125 * K_DECAY)));
}

/** @brief Tests that a group's decay scale multiplies the decay of its slots. */
TEST_P(Small_OptimizerGroups, ADecayScaleMultipliesTheDecayOfItsSlots)
{
    Optim::ParameterGroup doubled;
    doubled.decay_scale = 2.0;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Optim::Optimizer> optimizer,
                            make_grouped(doubled));

    const Updated after = updated_by_one_step(*optimizer);

    EXPECT_EQ(after.weight, each(K_DECAYED));
    EXPECT_EQ(after.bias, each(K_START * (1.0 - K_RATE * K_DECAY * 2.0)));
}

/** @brief Tests that a warming momentum starts at its own value and ramps to the optimizer's. */
TEST_F(Small_ParameterDecay, AMomentumWarmupRampsTheMomentumOfSgd)
{
    Optim::SGDOptions options = sgd_options(Optim::UpdateKernel::Fused);
    options.weight_decay = 0.0;
    options.momentum = 0.5;
    Optim::ParameterGroup warming;
    warming.warmup_steps = 4;
    warming.warmup_initial_lr = K_RATE;
    warming.warmup_momentum = 0.0;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Optim::SGD> optimizer,
                            Optim::SGD::make(backend, make_slots(), options, {warming}));
    SushiBLAS::Tensor gradient = optimizer->parameters()[0].gradient;
    SaTest::write_tensor(gradient, each(1.0));

    ASSERT_TRUE(optimizer->step().is_ok());
    ASSERT_TRUE(optimizer->step().is_ok());

    // The first step takes the gradient as it is; the second has momentum 0.25 of 0.5.
    const SushiBLAS::Tensor weight = optimizer->parameters()[0].parameter;
    EXPECT_EQ(SaTest::read_tensor(weight), each(K_START - K_RATE * (1.0 + 1.25)));
}

/**
 * @brief Tests that the rate, momentum and decay of every update, during a warmup of 4 updates
 *        and after it, move the weight as a host table of the three says.
 */
TEST_F(Small_ParameterDecay, TheRateMomentumAndDecayOfEveryUpdateFollowTheHostTable)
{
    Optim::SGDOptions options = sgd_options(Optim::UpdateKernel::Fused);
    options.momentum = 0.5;
    Optim::ParameterGroup warming;
    warming.warmup_steps = 4;
    warming.warmup_initial_lr = 0.25;
    warming.warmup_momentum = 0.0;
    warming.decay_scale = 0.5;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Optim::SGD> optimizer,
                            Optim::SGD::make(backend, make_slots(), options, {warming}));
    SushiBLAS::Tensor gradient = optimizer->parameters()[0].gradient;
    SaTest::write_tensor(gradient, each(1.0));

    for (std::size_t step = 0; step < K_UPDATE_TABLE.size(); ++step)
        ASSERT_TRUE(optimizer->step().is_ok()) << "step " << step;

    const double expected = weight_behind(K_UPDATE_TABLE, K_DECAY * 0.5);
    const std::vector<double> weight =
        SaTest::read_tensor(optimizer->parameters()[0].parameter);
    EXPECT_NEAR(weight[0], expected, 1e-5);
}

/** @brief Tests that an optimizer with no momentum refuses a warmup of it. */
TEST_F(Small_ParameterDecay, AMomentumWarmupOfSgdWithoutMomentumIsRefused)
{
    std::vector<Optim::ParameterGroup> groups(1);
    groups[0].warmup_momentum = 0.8;

    SA_EXPECT_FAILURE(
        Optim::make_optimizer(backend, Optim::K_SGD_TYPE, make_slots(),
                              SushiAI::Test::require_value(Config::parse_json("{}", "<test>")),
                              "optimizer", std::move(groups)),
        StatusCode::InvalidDescription, "'sgd'", "no momentum");
}

/** @brief Tests that a group the check refuses refuses the optimizer. */
TEST_P(Small_OptimizerGroups, ARefusedGroupRefusesTheOptimizer)
{
    Optim::ParameterGroup negative;
    negative.lr_scale = -1.0;

    SA_EXPECT_FAILURE(make_grouped(negative), StatusCode::InvalidDescription,
                      "Parameter group 1", "lr_scale");
}

INSTANTIATE_TEST_SUITE_P(
    Rows, Small_OptimizerGroups,
    ::testing::Values(GroupRow{"FusedSGD", false, Optim::UpdateKernel::Fused},
                      GroupRow{"SeparateSGD", false, Optim::UpdateKernel::Separate},
                      GroupRow{"FusedAdamW", true, Optim::UpdateKernel::Fused},
                      GroupRow{"SeparateAdamW", true, Optim::UpdateKernel::Separate}),
    [](const ::testing::TestParamInfo<GroupRow>& info) { return info.param.name; });

/** @brief Tests that a slot that names a group the optimizer does not have is refused. */
TEST_P(Small_ParameterDecayType, ASlotOfAGroupThatDoesNotExistIsRefused)
{
    std::vector<Optim::ParameterSlot> slots = make_slots();
    slots[1].group_id = 2;

    SA_EXPECT_FAILURE(
        Optim::make_optimizer(backend, GetParam(), std::move(slots),
                              SushiAI::Test::require_value(Config::parse_json("{}", "<test>")),
                              "optimizer", std::vector<Optim::ParameterGroup>(2)),
        StatusCode::InvalidDescription, "'bias'", "group 2", "2 group(s)");
}

/** @brief Tests that the groups given to the registry reach the optimizer it builds. */
TEST_P(Small_ParameterDecayType, TheGroupsGivenToTheRegistryReachTheOptimizer)
{
    std::vector<Optim::ParameterGroup> groups(2);
    groups[1].lr_scale = 0.25;

    SA_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<Optim::Optimizer> optimizer,
        Optim::make_optimizer(backend, GetParam(), make_slots(),
                              SushiAI::Test::require_value(Config::parse_json("{}", "<test>")),
                              "optimizer", std::move(groups)));

    ASSERT_EQ(optimizer->groups().size(), 2u);
    EXPECT_EQ(optimizer->groups()[1].lr_scale, 0.25);
}

/** @brief Tests that an optimizer starts with an empty chain. */
TEST_F(Small_OptimizerTransforms, AnOptimizerStartsWithAnEmptyChain)
{
    const std::unique_ptr<Optim::SGD> optimizer = plain_sgd();

    EXPECT_EQ(optimizer->gradient_transforms().size(), 0u);
}

/** @brief Tests that the transforms rewrite the gradient before the update reads it. */
TEST_F(Small_OptimizerTransforms, TheTransformsRewriteTheGradientBeforeTheUpdate)
{
    const std::unique_ptr<Optim::SGD> optimizer = plain_sgd();
    write_weight_gradient(*optimizer, {4.0, K_NAN, -4.0});
    SA_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<Optim::ClipByValue> clip,
        Optim::ClipByValue::make(backend.engine(), slots_of(*optimizer), 2.0));

    SA_EXPECT_OK(optimizer->add_gradient_transform(zero_over(*optimizer)));
    SA_EXPECT_OK(optimizer->add_gradient_transform(std::move(clip)));
    const Updated updated = updated_by_one_step(*optimizer);

    EXPECT_EQ(updated.weight, (std::vector<double>{1.0, 2.0, 3.0}));
    EXPECT_EQ(updated.bias, each(K_START));
    EXPECT_EQ(optimizer->gradient_transforms().size(), 2u);
}

/** @brief Tests that a separate kernel takes a transform that rewrites the gradient. */
TEST_F(Small_OptimizerTransforms, ASeparateKernelTakesATransformThatRewritesTheGradient)
{
    const std::unique_ptr<Optim::SGD> optimizer = plain_sgd(Optim::UpdateKernel::Separate);
    write_weight_gradient(*optimizer, {4.0, K_NAN, -4.0});

    SA_EXPECT_OK(optimizer->add_gradient_transform(zero_over(*optimizer)));

    EXPECT_EQ(updated_by_one_step(*optimizer).weight, (std::vector<double>{0.0, 2.0, 4.0}));
}

/** @brief Tests that a global-norm clip added as a transform scales the update. */
TEST_F(Small_OptimizerTransforms, AGlobalNormClipAddedAsATransformScalesTheUpdate)
{
    const std::unique_ptr<Optim::SGD> optimizer = plain_sgd();
    write_weight_gradient(*optimizer, {3.0, 4.0, 0.0});
    SA_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<Optim::ClipByGlobalNorm> clip,
        Optim::ClipByGlobalNorm::make(backend.engine(), slots_of(*optimizer), 2.5));

    SA_EXPECT_OK(optimizer->add_gradient_transform(std::move(clip)));

    EXPECT_EQ(updated_by_one_step(*optimizer).weight, (std::vector<double>{1.25, 1.0, 2.0}));
    EXPECT_EQ(optimizer->gradient_clip(), nullptr);
}

/** @brief Tests that a separate kernel refuses a transform that scales the update. */
TEST_F(Small_OptimizerTransforms, ASeparateKernelRefusesATransformThatScalesTheUpdate)
{
    const std::unique_ptr<Optim::SGD> optimizer = plain_sgd(Optim::UpdateKernel::Separate);
    SA_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<Optim::ClipByGlobalNorm> clip,
        Optim::ClipByGlobalNorm::make(backend.engine(), slots_of(*optimizer), 2.5));

    SA_EXPECT_FAILURE(optimizer->add_gradient_transform(std::move(clip)),
                      StatusCode::InvalidDescription, "UpdateKernel::Fused");

    EXPECT_EQ(optimizer->gradient_transforms().size(), 0u);
}

/** @brief Tests that a transform behind one that scales the update is refused. */
TEST_F(Small_OptimizerTransforms, ATransformBehindOneThatScalesTheUpdateIsRefused)
{
    const std::unique_ptr<Optim::SGD> optimizer = plain_sgd();
    SA_EXPECT_OK(optimizer->enable_gradient_clip(1.0));

    SA_EXPECT_FAILURE(optimizer->add_gradient_transform(zero_over(*optimizer)),
                      StatusCode::InvalidDescription,
                      "'clip_by_global_norm' scales the update", "'zero_nans' cannot follow it");

    EXPECT_EQ(optimizer->gradient_transforms().size(), 1u);
}

/** @brief Tests that a null transform is refused. */
TEST_F(Small_OptimizerTransforms, ANullTransformIsRefused)
{
    const std::unique_ptr<Optim::SGD> optimizer = plain_sgd();

    SA_EXPECT_FAILURE(optimizer->add_gradient_transform(nullptr),
                      StatusCode::InvalidDescription, "no null gradient transform");
}

/** @brief Tests that a transform added to an update a compiled step recorded stops the process. */
TEST_F(Medium_OptimizerTransformsFatal, ATransformAddedToACompiledStepIsFatal)
{
    const std::unique_ptr<Optim::SGD> optimizer = plain_sgd();
    record_into_a_step(*optimizer);

    SA_EXPECT_FATAL(
        static_cast<void>(optimizer->add_gradient_transform(zero_over(*optimizer))),
        "compiled step", "it is added first");
}

/** @brief Tests that a clip enabled on an update a compiled step recorded stops the process. */
TEST_F(Medium_OptimizerTransformsFatal, AClipEnabledOnACompiledStepIsFatal)
{
    const std::unique_ptr<Optim::SGD> optimizer = plain_sgd();
    record_into_a_step(*optimizer);

    SA_EXPECT_FATAL(static_cast<void>(optimizer->enable_gradient_clip(1.0)), "compiled step",
                    "it is enabled first");
}
