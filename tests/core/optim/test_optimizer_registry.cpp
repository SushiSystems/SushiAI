/**************************************************************************/
/* test_optimizer_registry.cpp                                            */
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
 * @file test_optimizer_registry.cpp
 * @brief Tests the rows of the optimizer registry and the optimizer each row builds.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/config/value.hpp>
#include <SushiAI/allocation/allocation.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/execution/host_execution_backend.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/optim/adamw.hpp>
#include <SushiAI/optim/adopt.hpp>
#include <SushiAI/optim/gradient_transform.hpp>
#include <SushiAI/optim/gradient_transform_chain.hpp>
#include <SushiAI/optim/lamb.hpp>
#include <SushiAI/optim/lion.hpp>
#include <SushiAI/optim/muon.hpp>
#include <SushiAI/optim/musgd.hpp>
#include <SushiAI/optim/optimizer.hpp>
#include <SushiAI/optim/optimizer_registry.hpp>
#include <SushiAI/optim/schedule_free_adamw.hpp>
#include <SushiAI/optim/schedule_free_sgd.hpp>
#include <SushiAI/optim/sgd.hpp>

using namespace SushiAI;
using Optim::K_OPTIMIZER_REGISTRY;

namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief Provides the host backend and one slot to the cases of the registry. */
    class OptimizerRegistryTest
    {
        protected:
            /** @brief Returns one slot "weight" of two rows and three columns. */
            std::vector<Optim::ParameterSlot> make_slots()
            {
                Result<SushiBLAS::Tensor> parameter =
                    allocate_tensor(backend.engine(), Shape{2, 3}, DType::Float32);
                Result<SushiBLAS::Tensor> gradient =
                    allocate_tensor(backend.engine(), Shape{2, 3}, DType::Float32);
                EXPECT_TRUE(parameter.status().is_ok());
                EXPECT_TRUE(gradient.status().is_ok());

                std::vector<Optim::ParameterSlot> slots;
                slots.push_back(Optim::ParameterSlot{"weight", std::move(parameter).value(),
                                                     std::move(gradient).value()});
                return slots;
            }

            /** @brief Holds the host adapter every optimizer is built on. */
            HostExecutionBackend backend;
    };

    /** @brief Builds every optimizer of the registry on the host backend, one row per type. */
    class Small_OptimizerRegistry : public OptimizerRegistryTest,
                                    public ::testing::TestWithParam<Optim::OptimizerEntry>
    {
    };

    /** @brief Provides the host backend to the cases that read the keys of one type. */
    class Small_OptimizerRegistryKeys : public OptimizerRegistryTest, public ::testing::Test
    {
    };

    /** @brief Parses @p text as the attributes of an optimizer. */
    Config::Value attributes_from(std::string_view text)
    {
        return SaTest::require_value(Config::parse_json(text, "<test>"));
    }

    /**
     * @brief Returns the attributes of a row of type @p type that state @p members.
     * @param members The members of a JSON object without its braces, or nothing.
     * @return The members, and for "composite" also the one part it cannot be built without.
     */
    Config::Value row_attributes(std::string_view type, std::string_view members)
    {
        std::string text(members);

        if (type == Optim::K_COMPOSITE_TYPE)
        {
            text += text.empty() ? "" : ", ";
            text += R"("parts": [{"optimizer": {"type": "sgd"}}])";
        }

        return attributes_from("{" + text + "}");
    }
} // namespace

/** @brief Tests that a row builds an optimizer whose name opens with the row's type. */
TEST_P(Small_OptimizerRegistry, ARowBuildsAnOptimizerOfItsType)
{
    const std::string_view type = GetParam().type;
    SA_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<Optim::Optimizer> optimizer,
        Optim::make_optimizer(backend, type, make_slots(), row_attributes(type, ""),
                              "optimizer"));

    EXPECT_EQ(optimizer->type_name().substr(0, type.size()), type);
    EXPECT_EQ(optimizer->parameter_count(), 1u);
}

/** @brief Tests that the learning rate the attributes state reaches the optimizer built. */
TEST_P(Small_OptimizerRegistry, TheStatedRateReachesTheOptimizer)
{
    SA_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<Optim::Optimizer> optimizer,
        GetParam().make(backend, make_slots(),
                        row_attributes(GetParam().type, R"("learning_rate": 0.25)"),
                        "optimizer", {}));

    EXPECT_EQ(optimizer->learning_rate(), 0.25);
}

/** @brief Tests that the gradient_transforms key of a row adds its transforms to the optimizer. */
TEST_P(Small_OptimizerRegistry, TheGradientTransformsKeyReachesTheOptimizer)
{
    SA_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<Optim::Optimizer> optimizer,
        GetParam().make(backend, make_slots(),
                        row_attributes(GetParam().type,
                                       R"("gradient_transforms": [{"type": "zero_nans"}])"),
                        "optimizer", {}));

    ASSERT_EQ(optimizer->gradient_transforms().size(), 1u);
    EXPECT_EQ(optimizer->gradient_transforms().at(0).type_name(), "zero_nans");
}

INSTANTIATE_TEST_SUITE_P(Rows, Small_OptimizerRegistry, ::testing::ValuesIn(K_OPTIMIZER_REGISTRY));

/** @brief Tests that the two cautious keys of an "adamw" optimizer reach its options. */
TEST_F(Small_OptimizerRegistryKeys, TheCautiousKeysOfAnAdamWReachItsOptions)
{
    SA_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<Optim::Optimizer> optimizer,
        Optim::make_adamw(backend, make_slots(),
                          attributes_from(R"({"cautious": true,
                                              "cautious_weight_decay": true})"),
                          "optimizer"));

    const Optim::AdamW* const adamw = dynamic_cast<const Optim::AdamW*>(optimizer.get());
    ASSERT_NE(adamw, nullptr);
    EXPECT_TRUE(adamw->options().cautious);
    EXPECT_TRUE(adamw->options().cautious_weight_decay);
}

/** @brief Tests that an "adamw" optimizer without the cautious keys has neither option. */
TEST_F(Small_OptimizerRegistryKeys, AnAdamWWithoutTheCautiousKeysIsPlain)
{
    SA_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<Optim::Optimizer> optimizer,
        Optim::make_adamw(backend, make_slots(), attributes_from("{}"), "optimizer"));

    const Optim::AdamW* const adamw = dynamic_cast<const Optim::AdamW*>(optimizer.get());
    ASSERT_NE(adamw, nullptr);
    EXPECT_FALSE(adamw->options().cautious);
    EXPECT_FALSE(adamw->options().cautious_weight_decay);
}

/** @brief Tests that the keys of an "adopt" optimizer reach its options. */
TEST_F(Small_OptimizerRegistryKeys, TheKeysOfAnAdoptReachItsOptions)
{
    SA_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<Optim::Optimizer> optimizer,
        Optim::make_adopt(backend, make_slots(),
                          attributes_from(R"({"beta1": 0.5, "beta2": 0.25, "eps": 0.0625,
                                              "weight_decay": 0.125, "decay_all": true})"),
                          "optimizer"));

    const Optim::Adopt* const adopt = dynamic_cast<const Optim::Adopt*>(optimizer.get());
    ASSERT_NE(adopt, nullptr);
    EXPECT_EQ(adopt->options().beta1, 0.5);
    EXPECT_EQ(adopt->options().beta2, 0.25);
    EXPECT_EQ(adopt->options().eps, 0.0625);
    EXPECT_EQ(adopt->options().weight_decay, 0.125);
    EXPECT_TRUE(adopt->options().decay_all);
}

/** @brief Tests that an "adopt" optimizer refuses a key it does not know. */
TEST_F(Small_OptimizerRegistryKeys, AnAdoptRefusesAnUnknownKey)
{
    SA_EXPECT_FAILURE(Optim::make_adopt(backend, make_slots(),
                                        attributes_from(R"({"momentum": 0.9})"), "optimizer"),
                      StatusCode::InvalidDescription, "momentum");
}

/** @brief Tests that the keys of a "lamb" optimizer reach its options. */
TEST_F(Small_OptimizerRegistryKeys, TheKeysOfALambReachItsOptions)
{
    SA_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<Optim::Optimizer> optimizer,
        Optim::make_lamb(backend, make_slots(),
                         attributes_from(R"({"beta1": 0.5, "beta2": 0.25, "eps": 0.0625,
                                             "weight_decay": 0.125, "weight_norm_floor": 0.5,
                                             "weight_norm_ceiling": 8.0, "decay_all": true})"),
                         "optimizer"));

    const Optim::Lamb* const lamb = dynamic_cast<const Optim::Lamb*>(optimizer.get());
    ASSERT_NE(lamb, nullptr);
    EXPECT_EQ(lamb->options().beta1, 0.5);
    EXPECT_EQ(lamb->options().beta2, 0.25);
    EXPECT_EQ(lamb->options().eps, 0.0625);
    EXPECT_EQ(lamb->options().weight_decay, 0.125);
    EXPECT_EQ(lamb->options().weight_norm_floor, 0.5);
    EXPECT_EQ(lamb->options().weight_norm_ceiling, 8.0);
    EXPECT_TRUE(lamb->options().decay_all);
}

/** @brief Tests that a "lamb" optimizer refuses a key it does not know. */
TEST_F(Small_OptimizerRegistryKeys, ALambRefusesAnUnknownKey)
{
    SA_EXPECT_FAILURE(Optim::make_lamb(backend, make_slots(),
                                       attributes_from(R"({"momentum": 0.9})"), "optimizer"),
                      StatusCode::InvalidDescription, "momentum");
}

/** @brief Tests that the keys of the schedule-free optimizers reach their options. */
TEST_F(Small_OptimizerRegistryKeys, TheKeysOfTheScheduleFreeOptimizersReachTheirOptions)
{
    SA_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<Optim::Optimizer> adamw,
        Optim::make_schedule_free_adamw(
            backend, make_slots(),
            attributes_from(R"({"beta1": 0.5, "beta2": 0.25, "eps": 0.0625,
                                "weight_decay": 0.125, "decay_all": true})"),
            "optimizer"));
    SA_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<Optim::Optimizer> sgd,
        Optim::make_schedule_free_sgd(
            backend, make_slots(), attributes_from(R"({"momentum": 0.5})"), "optimizer"));

    const auto* const averaged = dynamic_cast<const Optim::ScheduleFreeAdamW*>(adamw.get());
    const auto* const plain = dynamic_cast<const Optim::ScheduleFreeSGD*>(sgd.get());
    ASSERT_NE(averaged, nullptr);
    ASSERT_NE(plain, nullptr);
    EXPECT_EQ(averaged->options().beta1, 0.5);
    EXPECT_EQ(averaged->options().beta2, 0.25);
    EXPECT_EQ(averaged->options().eps, 0.0625);
    EXPECT_EQ(averaged->options().weight_decay, 0.125);
    EXPECT_TRUE(averaged->options().decay_all);
    EXPECT_EQ(plain->options().momentum, 0.5);
}

/** @brief Tests that a "schedule_free_adamw" optimizer refuses a key it does not know. */
TEST_F(Small_OptimizerRegistryKeys, AScheduleFreeAdamWRefusesAnUnknownKey)
{
    SA_EXPECT_FAILURE(
        Optim::make_schedule_free_adamw(backend, make_slots(),
                                        attributes_from(R"({"momentum": 0.9})"), "optimizer"),
        StatusCode::InvalidDescription, "momentum");
}

/** @brief Tests that the keys of a "lion" optimizer reach its options. */
TEST_F(Small_OptimizerRegistryKeys, TheKeysOfALionReachItsOptions)
{
    SA_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<Optim::Optimizer> optimizer,
        Optim::make_lion(backend, make_slots(),
                         attributes_from(R"({"beta1": 0.5, "beta2": 0.25, "weight_decay": 0.125,
                                             "decay_all": true})"),
                         "optimizer"));

    const Optim::Lion* const lion = dynamic_cast<const Optim::Lion*>(optimizer.get());
    ASSERT_NE(lion, nullptr);
    EXPECT_EQ(lion->options().beta1, 0.5);
    EXPECT_EQ(lion->options().beta2, 0.25);
    EXPECT_EQ(lion->options().weight_decay, 0.125);
    EXPECT_TRUE(lion->options().decay_all);
}

/** @brief Tests that a "lion" optimizer refuses a key it does not know. */
TEST_F(Small_OptimizerRegistryKeys, ALionRefusesAnUnknownKey)
{
    SA_EXPECT_FAILURE(Optim::make_lion(backend, make_slots(),
                                       attributes_from(R"({"momentum": 0.9})"), "optimizer"),
                      StatusCode::InvalidDescription, "momentum");
}

/** @brief Tests that the keys of a "musgd" optimizer reach its options. */
TEST_F(Small_OptimizerRegistryKeys, TheKeysOfAMuSGDReachItsOptions)
{
    SA_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<Optim::Optimizer> optimizer,
        Optim::make_musgd(backend, make_slots(),
                          attributes_from(R"({"momentum": 0.5, "nesterov": false, "muon": 0.25,
                                              "sgd": 0.75, "weight_decay": 0.125})"),
                          "optimizer"));

    const Optim::MuSGD* const musgd = dynamic_cast<const Optim::MuSGD*>(optimizer.get());
    ASSERT_NE(musgd, nullptr);
    EXPECT_EQ(musgd->options().momentum, 0.5);
    EXPECT_FALSE(musgd->options().nesterov);
    EXPECT_EQ(musgd->options().muon_weight, 0.25);
    EXPECT_EQ(musgd->options().sgd_weight, 0.75);
    EXPECT_EQ(musgd->options().weight_decay, 0.125);
}

/** @brief Tests that a "musgd" optimizer refuses a key it does not know. */
TEST_F(Small_OptimizerRegistryKeys, AMuSGDRefusesAnUnknownKey)
{
    SA_EXPECT_FAILURE(Optim::make_musgd(backend, make_slots(),
                                        attributes_from(R"({"dampening": 0.1})"), "optimizer"),
                      StatusCode::InvalidDescription, "dampening");
}

/** @brief Tests that the keys of a "muon" optimizer reach its options. */
TEST_F(Small_OptimizerRegistryKeys, TheKeysOfAMuonReachItsOptions)
{
    SA_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<Optim::Optimizer> optimizer,
        Optim::make_muon(backend, make_slots(),
                         attributes_from(R"({"momentum": 0.5, "nesterov": false,
                                             "weight_decay": 0.125, "decay_all": true,
                                             "orthogonalizer": "newton_schulz", "ns_steps": 3,
                                             "scale": "rms"})"),
                         "optimizer"));

    const Optim::Muon* const muon = dynamic_cast<const Optim::Muon*>(optimizer.get());
    ASSERT_NE(muon, nullptr);
    EXPECT_EQ(muon->options().momentum, 0.5);
    EXPECT_FALSE(muon->options().nesterov);
    EXPECT_EQ(muon->options().weight_decay, 0.125);
    EXPECT_TRUE(muon->options().decay_all);
    EXPECT_EQ(muon->options().orthogonalizer, "newton_schulz");
    EXPECT_EQ(muon->options().rounds, 3u);
    EXPECT_EQ(muon->options().scale, Optim::MuonScale::Rms);
}

/** @brief Tests that a "muon" optimizer without keys runs five rounds of Polar Express. */
TEST_F(Small_OptimizerRegistryKeys, AMuonWithoutKeysRunsFiveRoundsOfPolarExpress)
{
    SA_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<Optim::Optimizer> optimizer,
        Optim::make_muon(backend, make_slots(), attributes_from("{}"), "optimizer"));

    const Optim::Muon* const muon = dynamic_cast<const Optim::Muon*>(optimizer.get());
    ASSERT_NE(muon, nullptr);
    EXPECT_EQ(muon->options().orthogonalizer, "polar_express");
    EXPECT_EQ(muon->options().rounds, 5u);
    EXPECT_EQ(muon->options().scale, Optim::MuonScale::Aspect);
    EXPECT_EQ(muon->options().learning_rate, 0.02);
}

/** @brief Tests that a "muon" optimizer refuses a key it does not know. */
TEST_F(Small_OptimizerRegistryKeys, AMuonRefusesAnUnknownKey)
{
    SA_EXPECT_FAILURE(Optim::make_muon(backend, make_slots(),
                                       attributes_from(R"({"dampening": 0.1})"), "optimizer"),
                      StatusCode::InvalidDescription, "dampening");
}

/** @brief Tests that a "muon" optimizer refuses an orthogonalizer no row names. */
TEST_F(Small_OptimizerRegistryKeys, AMuonRefusesAnUnknownOrthogonalizer)
{
    SA_EXPECT_FAILURE(Optim::make_muon(backend, make_slots(),
                                       attributes_from(R"({"orthogonalizer": "cubic"})"),
                                       "optimizer"),
                      StatusCode::InvalidDescription, "optimizer 'orthogonalizer'",
                      "unknown orthogonalizer 'cubic'", "'polar_express'");
}

/** @brief Tests that a "muon" optimizer refuses a scale no row names. */
TEST_F(Small_OptimizerRegistryKeys, AMuonRefusesAnUnknownScale)
{
    SA_EXPECT_FAILURE(Optim::make_muon(backend, make_slots(),
                                       attributes_from(R"({"scale": "unit"})"), "optimizer"),
                      StatusCode::InvalidDescription, "optimizer 'scale'",
                      "unknown Muon scale 'unit'", "'aspect'", "'rms'");
}

/** @brief Tests that a "muon" optimizer refuses a count of rounds that is no positive integer. */
TEST_F(Small_OptimizerRegistryKeys, AMuonRefusesNoRound)
{
    SA_EXPECT_FAILURE(Optim::make_muon(backend, make_slots(),
                                       attributes_from(R"({"ns_steps": 0})"), "optimizer"),
                      StatusCode::InvalidDescription, "optimizer 'ns_steps'", "must be positive");
}
