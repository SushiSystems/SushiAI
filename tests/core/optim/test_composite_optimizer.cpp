/**************************************************************************/
/* test_composite_optimizer.cpp                                           */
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
 * @file test_composite_optimizer.cpp
 * @brief Tests the optimizer made of parts against its parts run apart.
 * @author Mustafa Garip
 */

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <SushiAI/allocation/allocation.hpp>
#include <SushiAI/config/value.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/execution/host_execution_backend.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/optim/adamw.hpp>
#include <SushiAI/optim/composite_optimizer.hpp>
#include <SushiAI/optim/loss_scaler.hpp>
#include <SushiAI/optim/muon.hpp>
#include <SushiAI/optim/optimizer.hpp>
#include <SushiAI/optim/optimizer_registry.hpp>
#include <SushiAI/optim/run_state.hpp>
#include <SushiAI/optim/sgd.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>

#include "named_slots.hpp"

using namespace SushiAI;
using Optim::CompositeOptimizer;
using Optim::Optimizer;
using Optim::ParameterSlot;
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief Holds the indices of the matrices of the model, in model order. */
    const std::vector<std::size_t> K_MATRICES{0, 2};

    /** @brief Holds the indices of the vectors of the model, in model order. */
    const std::vector<std::size_t> K_VECTORS{1, 3};

    /** @brief Holds a composite of Muon on the matrices and AdamW on the rest, as a file. */
    constexpr std::string_view K_MUON_AND_ADAMW = R"({
        "parts": [
            {"min_rank": 2,
             "optimizer": {"type": "muon", "learning_rate": 0.125, "momentum": 0.875}},
            {"optimizer": {"type": "adamw", "learning_rate": 0.25}}
        ]
    })";

    /** @brief Provides the host backend, a model of four slots and the optimizers over it. */
    class CompositeRun
    {
        protected:
            /** @brief Returns the slots of a body and a head: a matrix and a vector each. */
            std::vector<ParameterSlot> model()
            {
                return {OptimTest::make_named_slot(backend, "body.weight", {2, 3}),
                        OptimTest::make_named_slot(backend, "body.bias", {3}),
                        OptimTest::make_named_slot(backend, "head.weight", {4, 2}),
                        OptimTest::make_named_slot(backend, "head.bias", {2})};
            }

            /** @brief Returns the slots of @p all at @p indices, in that order. */
            static std::vector<ParameterSlot> picked(const std::vector<ParameterSlot>& all,
                                                     const std::vector<std::size_t>& indices)
            {
                std::vector<ParameterSlot> slots;

                for (const std::size_t index : indices)
                    slots.push_back(all[index]);

                return slots;
            }

            /** @brief Writes the gradient of step @p step to every slot of @p all. */
            static void write_gradients(const std::vector<ParameterSlot>& all, std::size_t step)
            {
                for (std::size_t index = 0; index < all.size(); ++index)
                {
                    const std::size_t elements =
                        static_cast<std::size_t>(all[index].gradient.num_elements);
                    SaTest::write_tensor(all[index].gradient,
                                         OptimTest::gradient_of(elements, step, index));
                }
            }

            /** @brief Writes @p value to every element of every gradient of @p all. */
            static void fill_gradients(const std::vector<ParameterSlot>& all, double value)
            {
                for (const ParameterSlot& slot : all)
                {
                    const std::size_t elements =
                        static_cast<std::size_t>(slot.gradient.num_elements);
                    SaTest::write_tensor(slot.gradient, std::vector<double>(elements, value));
                }
            }

            /** @brief Returns the values of every parameter of @p all, slot after slot. */
            static std::vector<double> values_of(const std::vector<ParameterSlot>& all)
            {
                std::vector<double> values;

                for (const ParameterSlot& slot : all)
                {
                    const std::vector<double> held = SaTest::read_tensor(slot.parameter);
                    values.insert(values.end(), held.begin(), held.end());
                }

                return values;
            }

            /** @brief Returns a Muon over @p slots at the rate 0.125 and the momentum 0.875. */
            std::unique_ptr<Optimizer> muon_over(std::vector<ParameterSlot> slots)
            {
                Optim::MuonOptions options;
                options.learning_rate = 0.125;
                options.momentum = 0.875;

                return SaTest::require_value(Optim::Muon::make(backend, std::move(slots), options));
            }

            /** @brief Returns an AdamW over @p slots at the rate 0.25. */
            std::unique_ptr<Optimizer> adamw_over(std::vector<ParameterSlot> slots)
            {
                Optim::AdamWOptions options;
                options.learning_rate = 0.25;

                return SaTest::require_value(
                    Optim::AdamW::make(backend, std::move(slots), options));
            }

            /** @brief Returns an SGD without momentum over @p slots at @p rate. */
            std::unique_ptr<Optimizer> sgd_over(
                std::vector<ParameterSlot> slots, double rate,
                Optim::UpdateKernel kernel = Optim::UpdateKernel::Fused)
            {
                Optim::SGDOptions options;
                options.learning_rate = rate;
                options.kernel = kernel;

                return SaTest::require_value(Optim::SGD::make(backend, std::move(slots), options));
            }

            /** @brief Returns the composite of @p first and @p second over @p all. */
            Result<std::unique_ptr<CompositeOptimizer>> compose(
                const std::vector<ParameterSlot>& all, std::unique_ptr<Optimizer> first,
                std::unique_ptr<Optimizer> second)
            {
                std::vector<std::unique_ptr<Optimizer>> parts;
                parts.push_back(std::move(first));
                parts.push_back(std::move(second));

                return CompositeOptimizer::make(backend, all, std::move(parts));
            }

            /** @brief Returns @p count slots "p0", "p1" and so on, of one element each. */
            std::vector<ParameterSlot> single_slots(std::size_t count)
            {
                std::vector<ParameterSlot> slots;

                for (std::size_t index = 0; index < count; ++index)
                    slots.push_back(
                        OptimTest::make_named_slot(backend, "p" + std::to_string(index), {1}));

                return slots;
            }

            /** @brief Returns the composite that gives each slot of @p all an SGD of its own. */
            Result<std::unique_ptr<CompositeOptimizer>> one_part_each(
                const std::vector<ParameterSlot>& all)
            {
                std::vector<std::unique_ptr<Optimizer>> parts;

                for (std::size_t index = 0; index < all.size(); ++index)
                    parts.push_back(sgd_over(picked(all, {index}), 0.5));

                return CompositeOptimizer::make(backend, all, std::move(parts));
            }

            /** @brief Returns an SGD at 0.5 on the matrices and one at 0.25 on the vectors. */
            std::unique_ptr<CompositeOptimizer> two_rates(const std::vector<ParameterSlot>& all)
            {
                return SaTest::require_value(compose(all, sgd_over(picked(all, K_MATRICES), 0.5),
                                                     sgd_over(picked(all, K_VECTORS), 0.25)));
            }

            /** @brief Returns the composite the file @p text states over @p all. */
            Result<std::unique_ptr<Optimizer>> from_file(const std::vector<ParameterSlot>& all,
                                                         std::string_view text)
            {
                return Optim::make_optimizer(
                    backend, "composite", all,
                    SaTest::require_value(Config::parse_json(text, "<test>")), "optimizer");
            }

            /**
             * @brief Steps @p whole over @p all and the two optimizers of @p apart over their
             *        own model, three times with the same gradients.
             * @return Whether every parameter of the two models holds the same value.
             */
            bool steps_equal_apart(Optimizer& whole, const std::vector<ParameterSlot>& all,
                                   const std::vector<ParameterSlot>& apart, Optimizer& matrices,
                                   Optimizer& vectors)
            {
                for (std::size_t step = 0; step < 3; ++step)
                {
                    write_gradients(all, step);
                    write_gradients(apart, step);
                    SA_EXPECT_OK(whole.step());
                    SA_EXPECT_OK(matrices.step());
                    SA_EXPECT_OK(vectors.step());
                }

                return values_of(all) == values_of(apart);
            }

            /** @brief Holds the host adapter every optimizer allocates from and runs on. */
            HostExecutionBackend backend;
    };

    /** @brief Provides the run to the cases that take no row. */
    class Small_CompositeOptimizer : public CompositeRun, public ::testing::Test
    {

    };

    /** @brief Names the suite of the cases that expect the process to stop. */
    class Medium_CompositeOptimizerFatal : public CompositeRun, public ::testing::Test
    {

    };

    /** @brief Names a file that states no composite and what its refusal says. */
    struct FileRow
    {
        const char* name;   /**< What the row is called in a test's name. */
        const char* text;   /**< The attributes of the composite, as JSON. */
        const char* where;  /**< The place the refusal names. */
        const char* needle; /**< What the refusal says. */
    };

    /** @brief Provides the run to each file row. */
    class Small_CompositeFile : public CompositeRun, public ::testing::TestWithParam<FileRow>
    {

    };

    /** @brief Names a row's test by the row's own name. */
    std::string file_row_name(const ::testing::TestParamInfo<FileRow>& info)
    {
        return info.param.name;
    }
} // namespace

/** @brief Tests that Muon on the matrices with AdamW on the rest equals the two run apart. */
TEST_F(Small_CompositeOptimizer, MuonOnTheMatricesWithAdamWOnTheRestEqualsTheTwoRunApart)
{
    const std::vector<ParameterSlot> all = model();
    const std::vector<ParameterSlot> apart = model();
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<CompositeOptimizer> whole,
                            compose(all, muon_over(picked(all, K_MATRICES)),
                                    adamw_over(picked(all, K_VECTORS))));
    const std::unique_ptr<Optimizer> matrices = muon_over(picked(apart, K_MATRICES));
    const std::unique_ptr<Optimizer> vectors = adamw_over(picked(apart, K_VECTORS));

    EXPECT_TRUE(steps_equal_apart(*whole, all, apart, *matrices, *vectors));
    EXPECT_NE(values_of(all), std::vector<double>(19, 1.0));
}

/** @brief Tests that the composite a training file states equals the two run apart. */
TEST_F(Small_CompositeOptimizer, ACompositeFromAFileEqualsTheTwoRunApart)
{
    const std::vector<ParameterSlot> all = model();
    const std::vector<ParameterSlot> apart = model();
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Optimizer> whole,
                            from_file(all, K_MUON_AND_ADAMW));
    const std::unique_ptr<Optimizer> matrices = muon_over(picked(apart, K_MATRICES));
    const std::unique_ptr<Optimizer> vectors = adamw_over(picked(apart, K_VECTORS));

    EXPECT_TRUE(steps_equal_apart(*whole, all, apart, *matrices, *vectors));
    EXPECT_EQ(whole->parameter_count(), 4u);
}

/** @brief Tests that the name spells each part's type and slot count and ends in a digest. */
TEST_F(Small_CompositeOptimizer, TheTypeNameSpellsThePartsAndTheirSlots)
{
    const std::vector<ParameterSlot> all = model();
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<CompositeOptimizer> whole,
                            compose(all, muon_over(picked(all, K_MATRICES)),
                                    adamw_over(picked(all, K_VECTORS))));

    const std::string name(whole->type_name());
    const std::string spelled = "composite(muon:2,adamw:2)@";

    EXPECT_EQ(name.substr(0, spelled.size()), spelled);
    EXPECT_EQ(name.size(), spelled.size() + 16u);
    EXPECT_EQ(name.find_first_not_of("0123456789abcdef", spelled.size()), std::string::npos);
}

/** @brief Tests that the name counts the parts it has no room to spell. */
TEST_F(Small_CompositeOptimizer, TheTypeNameCountsThePartsItDoesNotSpell)
{
    const std::vector<ParameterSlot> all = single_slots(40);
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<CompositeOptimizer> whole, one_part_each(all));

    const std::string name(whole->type_name());
    const std::string opening = "composite(sgd:1,sgd:1,";
    const std::string counted = ",sgd:1,+24)@";

    // Sixteen parts of five characters and their commas are the 95 that fit in 96.
    EXPECT_EQ(name.substr(0, opening.size()), opening);
    EXPECT_EQ(name.substr(10 + 95 - 6, counted.size()), counted);
    EXPECT_EQ(name.size(), 10u + 95u + 6u + 16u);
    EXPECT_LE(name.size(), Optim::K_COMPOSITE_NAME_LIMIT);
}

/** @brief Tests that a composite is a part like any other optimizer. */
TEST_F(Small_CompositeOptimizer, ACompositeIsAPartLikeAnyOther)
{
    const std::vector<ParameterSlot> all = model();
    SA_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<CompositeOptimizer> matrices,
        compose(picked(all, K_MATRICES), sgd_over(picked(all, {0}), 0.5),
                sgd_over(picked(all, {2}), 0.25)));
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<CompositeOptimizer> whole,
                            compose(all, std::move(matrices),
                                    sgd_over(picked(all, K_VECTORS), 0.125)));

    fill_gradients(all, 1.0);
    SA_EXPECT_OK(whole->step());
    SA_EXPECT_OK(whole->step());

    const std::string name(whole->type_name());
    const std::string spelled = "composite(composite:2,sgd:2)@";
    EXPECT_EQ(name.substr(0, spelled.size()), spelled);
    EXPECT_THAT(SaTest::read_tensor(all[0].parameter), ::testing::Each(::testing::Eq(0.0)));
    EXPECT_THAT(SaTest::read_tensor(all[2].parameter), ::testing::Each(::testing::Eq(0.5)));
    EXPECT_THAT(SaTest::read_tensor(all[3].parameter), ::testing::Each(::testing::Eq(0.75)));
    EXPECT_EQ(whole->part(0).step_count(), 2u);
}

/** @brief Tests that run state of a composite that routes otherwise is refused. */
TEST_F(Small_CompositeOptimizer, AnotherRoutingOfTheSameCountsIsAnotherOwner)
{
    const std::vector<ParameterSlot> all = model();
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<CompositeOptimizer> body_first,
                            compose(all, sgd_over(picked(all, {0, 1}), 0.5),
                                    sgd_over(picked(all, {2, 3}), 0.25)));
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<CompositeOptimizer> matrices_first,
                            compose(all, sgd_over(picked(all, K_MATRICES), 0.5),
                                    sgd_over(picked(all, K_VECTORS), 0.25)));

    EXPECT_NE(body_first->type_name(), matrices_first->type_name());
    SA_EXPECT_OK(body_first->check_state_owner(body_first->type_name()));
    SA_EXPECT_FAILURE(matrices_first->check_state_owner(body_first->type_name()),
                      StatusCode::Incompatible, "composite(sgd:2,sgd:2)@");
}

/** @brief Tests that the run state lists the tensors of every part under their own names. */
TEST_F(Small_CompositeOptimizer, TheRunStateListsTheTensorsOfEveryPart)
{
    const std::vector<ParameterSlot> all = model();
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<CompositeOptimizer> whole,
                            compose(all, muon_over(picked(all, K_MATRICES)),
                                    adamw_over(picked(all, K_VECTORS))));

    SA_ASSERT_OK_AND_ASSIGN(const Optim::RunState state, whole->run_state());

    ASSERT_EQ(state.tensors.size(), 6u);
    EXPECT_EQ(state.tensors[0].name, "body.weight.momentum");
    EXPECT_EQ(state.tensors[1].name, "head.weight.momentum");
    EXPECT_EQ(state.tensors[2].name, "body.bias.first_moment");
    EXPECT_EQ(state.tensors[5].name, "head.bias.second_moment");
    ASSERT_EQ(state.scalars.size(), 1u);
    EXPECT_EQ(state.scalars[0].name, "step_count");
}

/** @brief Tests that every part reports the step count of the composite. */
TEST_F(Small_CompositeOptimizer, ThePartsCountTheStepsOfTheWhole)
{
    const std::vector<ParameterSlot> all = model();
    const std::unique_ptr<CompositeOptimizer> whole = two_rates(all);

    fill_gradients(all, 1.0);
    SA_EXPECT_OK(whole->step());
    SA_EXPECT_OK(whole->step());

    EXPECT_EQ(whole->step_count(), 2u);
    EXPECT_EQ(whole->part(0).step_count(), 2u);
    EXPECT_EQ(whole->part(1).step_count(), 2u);
}

/** @brief Tests that the rate of a composite multiplies the rate each part was made with. */
TEST_F(Small_CompositeOptimizer, TheRateIsAFactorOnTheRateOfEveryPart)
{
    const std::vector<ParameterSlot> all = model();
    const std::unique_ptr<CompositeOptimizer> whole = two_rates(all);

    EXPECT_EQ(whole->learning_rate(), 1.0);
    whole->set_learning_rate(0.5);
    whole->set_learning_rate(0.25);

    EXPECT_EQ(whole->learning_rate(), 0.25);
    EXPECT_EQ(whole->part(0).learning_rate(), 0.125);
    EXPECT_EQ(whole->part(1).learning_rate(), 0.0625);
}

/** @brief Tests that a step applies each part's rate to its own slots. */
TEST_F(Small_CompositeOptimizer, AStepAppliesTheRateOfEachPartToItsSlots)
{
    const std::vector<ParameterSlot> all = model();
    const std::unique_ptr<CompositeOptimizer> whole = two_rates(all);

    fill_gradients(all, 1.0);
    SA_EXPECT_OK(whole->step());

    EXPECT_THAT(SaTest::read_tensor(all[0].parameter), ::testing::Each(::testing::Eq(0.5)));
    EXPECT_THAT(SaTest::read_tensor(all[1].parameter), ::testing::Each(::testing::Eq(0.75)));
    EXPECT_THAT(SaTest::read_tensor(all[2].parameter), ::testing::Each(::testing::Eq(0.5)));
    EXPECT_THAT(SaTest::read_tensor(all[3].parameter), ::testing::Each(::testing::Eq(0.75)));
}

/** @brief Tests that the clip of the composite scales the update of every part by one factor. */
TEST_F(Small_CompositeOptimizer, TheClipOfTheWholeScalesTheUpdateOfEveryPart)
{
    const std::vector<ParameterSlot> all = model();
    const std::unique_ptr<CompositeOptimizer> whole = two_rates(all);
    SA_EXPECT_OK(whole->enable_gradient_clip(2.0));

    // Each slot has the norm 2 and the four together the norm 4, so the factor is exactly 0.5.
    SaTest::write_tensor(all[0].gradient, std::vector<double>{1.0, 1.0, 1.0, 1.0, 0.0, 0.0});
    SaTest::write_tensor(all[1].gradient, std::vector<double>{2.0, 0.0, 0.0});
    SaTest::write_tensor(all[2].gradient,
                         std::vector<double>{1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0});
    SaTest::write_tensor(all[3].gradient, std::vector<double>{2.0, 0.0});
    SA_EXPECT_OK(whole->step());

    EXPECT_THAT(SaTest::read_tensor(all[0].parameter),
                ::testing::ElementsAre(0.75, 0.75, 0.75, 0.75, 1.0, 1.0));
    EXPECT_THAT(SaTest::read_tensor(all[1].parameter), ::testing::ElementsAre(0.75, 1.0, 1.0));
    EXPECT_THAT(SaTest::read_tensor(all[2].parameter),
                ::testing::ElementsAre(0.75, 0.75, 0.75, 0.75, 1.0, 1.0, 1.0, 1.0));
    EXPECT_THAT(SaTest::read_tensor(all[3].parameter), ::testing::ElementsAre(0.75, 1.0));
}

/** @brief Tests that a transform a file lists rewrites the gradients ahead of every part. */
TEST_F(Small_CompositeOptimizer, AListedTransformRewritesTheGradientsOfEveryPart)
{
    const std::vector<ParameterSlot> all = model();
    SA_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<Optimizer> whole,
        from_file(all, R"({
            "parts": [
                {"min_rank": 2, "optimizer": {"type": "sgd", "learning_rate": 0.5}},
                {"optimizer": {"type": "sgd", "learning_rate": 0.25}}
            ],
            "gradient_transforms": [{"type": "clip_by_value", "limit": 0.5}]
        })"));

    fill_gradients(all, 1.0);
    SA_EXPECT_OK(whole->step());

    EXPECT_THAT(SaTest::read_tensor(all[0].parameter), ::testing::Each(::testing::Eq(0.75)));
    EXPECT_THAT(SaTest::read_tensor(all[1].parameter), ::testing::Each(::testing::Eq(0.875)));
}

/** @brief Tests that an overflow in the slot of one part skips the step of every part. */
TEST_F(Small_CompositeOptimizer, AnOverflowInOnePartSkipsTheStepOfEveryPart)
{
    const std::vector<ParameterSlot> all = model();
    const std::unique_ptr<CompositeOptimizer> whole = two_rates(all);
    SA_ASSERT_OK_AND_ASSIGN(SushiBLAS::Tensor factor,
                            allocate_tensor(backend.engine(), Shape{1}, DType::Float32));
    SaTest::write_tensor(factor, std::vector<double>{1.0});
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Optim::LossScaler> scaler,
                            Optim::LossScaler::make(backend.engine(), factor, all.size()));
    SA_EXPECT_OK(whole->set_loss_scaler(scaler.get()));

    fill_gradients(all, scaler->scale());
    SaTest::write_tensor(all[1].gradient, std::vector<double>{1.0, std::nan(""), 1.0});
    SA_EXPECT_OK(whole->step());

    EXPECT_EQ(values_of(all), std::vector<double>(19, 1.0));
    EXPECT_EQ(whole->step_count(), 0u);
    EXPECT_EQ(whole->part(0).step_count(), 0u);

    // The scale the next step unscales by; the skipped step has moved it.
    fill_gradients(all, scaler->scale());
    SA_EXPECT_OK(whole->step());

    EXPECT_THAT(SaTest::read_tensor(all[0].parameter), ::testing::Each(::testing::Eq(0.5)));
    EXPECT_THAT(SaTest::read_tensor(all[1].parameter), ::testing::Each(::testing::Eq(0.75)));
    EXPECT_EQ(whole->step_count(), 1u);
}

/** @brief Tests that a composite replays exactly when every part does. */
TEST_F(Small_CompositeOptimizer, ACompositeReplaysWhenEveryPartDoes)
{
    const std::vector<ParameterSlot> all = model();
    const std::unique_ptr<CompositeOptimizer> fused = two_rates(all);
    SA_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<CompositeOptimizer> mixed,
        compose(all, sgd_over(picked(all, K_MATRICES), 0.5),
                sgd_over(picked(all, K_VECTORS), 0.25, Optim::UpdateKernel::Separate)));

    EXPECT_TRUE(fused->is_replay_invariant());
    EXPECT_FALSE(mixed->is_replay_invariant());
    SA_EXPECT_FAILURE(mixed->enable_gradient_clip(2.0), StatusCode::InvalidDescription);
}

/** @brief Tests that a part with a clip of its own is refused. */
TEST_F(Small_CompositeOptimizer, APartWithAClipOfItsOwnIsRefused)
{
    const std::vector<ParameterSlot> all = model();
    std::unique_ptr<Optimizer> clipped = sgd_over(picked(all, K_MATRICES), 0.5);
    SA_EXPECT_OK(clipped->enable_gradient_clip(1.0));

    SA_EXPECT_FAILURE(compose(all, std::move(clipped), sgd_over(picked(all, K_VECTORS), 0.25)),
                      StatusCode::InvalidDescription, "'sgd' part", "clip of its own");
}

/** @brief Tests that a part that has stepped on its own is refused. */
TEST_F(Small_CompositeOptimizer, APartThatHasSteppedIsRefused)
{
    const std::vector<ParameterSlot> all = model();
    std::unique_ptr<Optimizer> stepped = sgd_over(picked(all, K_MATRICES), 0.5);
    SA_EXPECT_OK(stepped->step());

    SA_EXPECT_FAILURE(compose(all, std::move(stepped), sgd_over(picked(all, K_VECTORS), 0.25)),
                      StatusCode::InvalidDescription, "'sgd' part", "1 update(s) of its own");
}

/** @brief Tests that a slot no part holds is refused by its name. */
TEST_F(Small_CompositeOptimizer, ASlotNoPartHoldsIsRefused)
{
    const std::vector<ParameterSlot> all = model();

    SA_EXPECT_FAILURE(compose(all, sgd_over(picked(all, K_MATRICES), 0.5),
                              sgd_over(picked(all, {1}), 0.25)),
                      StatusCode::InvalidDescription, "'head.bias' is held by 0 parts");
}

/** @brief Tests that a slot two parts hold is refused by its name. */
TEST_F(Small_CompositeOptimizer, ASlotTwoPartsHoldIsRefused)
{
    const std::vector<ParameterSlot> all = model();

    SA_EXPECT_FAILURE(compose(all, sgd_over(picked(all, {0, 1, 2}), 0.5),
                              sgd_over(picked(all, {1, 3}), 0.25)),
                      StatusCode::InvalidDescription, "'body.bias' is held by 2 parts");
}

/** @brief Tests that a part over other tensors than the composite's is refused by name. */
TEST_F(Small_CompositeOptimizer, APartOverAnotherTensorOfTheSameNameIsRefused)
{
    const std::vector<ParameterSlot> all = model();
    const std::vector<ParameterSlot> other = model();

    SA_EXPECT_FAILURE(compose(all, sgd_over(picked(other, K_MATRICES), 0.5),
                              sgd_over(picked(all, K_VECTORS), 0.25)),
                      StatusCode::InvalidDescription, "'body.weight'", "another tensor");
}

/** @brief Tests that a part with a slot the composite was not given is refused. */
TEST_F(Small_CompositeOptimizer, APartWithASlotTheCompositeLacksIsRefused)
{
    const std::vector<ParameterSlot> all = model();

    SA_EXPECT_FAILURE(compose(picked(all, {0, 1, 2}), sgd_over(picked(all, K_MATRICES), 0.5),
                              sgd_over(picked(all, K_VECTORS), 0.25)),
                      StatusCode::InvalidDescription, "hold 4 parameters", "was given 3");
}

/** @brief Tests that a composite of no part is refused. */
TEST_F(Small_CompositeOptimizer, NoPartIsRefused)
{
    SA_EXPECT_FAILURE(CompositeOptimizer::make(backend, model(), {}),
                      StatusCode::InvalidDescription, "at least one part");
}

/** @brief Tests that a null part is refused. */
TEST_F(Small_CompositeOptimizer, ANullPartIsRefused)
{
    const std::vector<ParameterSlot> all = model();

    SA_EXPECT_FAILURE(compose(all, sgd_over(all, 0.5), nullptr),
                      StatusCode::InvalidDescription, "no null part");
}

/** @brief Tests that the rate a file states for a composite is its factor. */
TEST_F(Small_CompositeOptimizer, TheStatedRateOfACompositeIsItsFactor)
{
    const std::vector<ParameterSlot> all = model();
    SA_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<Optimizer> whole,
        from_file(all, R"({
            "learning_rate": 0.5,
            "parts": [
                {"match": "body.*", "optimizer": {"type": "sgd", "learning_rate": 0.5}},
                {"optimizer": {"type": "sgd", "learning_rate": 0.25}}
            ]
        })"));

    fill_gradients(all, 1.0);
    SA_EXPECT_OK(whole->step());

    EXPECT_EQ(whole->learning_rate(), 0.5);
    EXPECT_THAT(SaTest::read_tensor(all[1].parameter), ::testing::Each(::testing::Eq(0.75)));
    EXPECT_THAT(SaTest::read_tensor(all[2].parameter), ::testing::Each(::testing::Eq(0.875)));
}

/** @brief Tests that a file that states no composite is refused at the place at fault. */
TEST_P(Small_CompositeFile, AFileThatStatesNoCompositeIsRefused)
{
    SA_EXPECT_FAILURE(from_file(model(), GetParam().text), StatusCode::InvalidDescription,
                      GetParam().where, GetParam().needle);
}

INSTANTIATE_TEST_SUITE_P(
    Rows, Small_CompositeFile,
    ::testing::Values(
        FileRow{"NoPartsKey", R"({})", "optimizer", "has no 'parts'"},
        FileRow{"AnEmptyPartsList", R"({"parts": []})", "optimizer 'parts'", "lists no part"},
        FileRow{"AnUnknownKeyOfTheComposite",
                R"({"parts": [{"optimizer": {"type": "sgd"}}], "momentum": 0.9})", "optimizer",
                "does not accept 'momentum'"},
        FileRow{"AnUnknownKeyOfAPart",
                R"({"parts": [{"matches": "*", "optimizer": {"type": "sgd"}}]})",
                "optimizer 'parts' entry 0", "does not accept 'matches'"},
        FileRow{"APartWithoutAnOptimizer", R"({"parts": [{"match": "*"}]})",
                "optimizer 'parts' entry 0", "has no 'optimizer'"},
        FileRow{"AnOptimizerWithoutAType", R"({"parts": [{"optimizer": {}}]})",
                "optimizer 'parts' entry 0 'optimizer'", "has no 'type'"},
        FileRow{"AnUnknownTypeOfAPart", R"({"parts": [{"optimizer": {"type": "adam"}}]})",
                "unknown optimizer type 'adam'", "'composite'"},
        FileRow{"AParameterNoPartTakes",
                R"({"parts": [{"match": "body.*", "optimizer": {"type": "sgd"}}]})",
                "optimizer 'parts'", "no rule takes parameter 'head.weight'"},
        FileRow{"APartThatTakesNoParameter",
                R"({"parts": [{"optimizer": {"type": "sgd"}},
                              {"match": "head.*", "optimizer": {"type": "sgd"}}]})",
                "optimizer 'parts'", "rule 1 takes no parameter"},
        FileRow{"APartWithAClipOfItsOwn",
                R"({"parts": [{"optimizer": {"type": "sgd", "clip_norm": 1.0}}]})", "optimizer",
                "clip of its own"},
        FileRow{"AMuonPartGivenAVector", R"({"parts": [{"optimizer": {"type": "muon"}}]})",
                "'body.bias' is none", "'composite' optimizer"},
        FileRow{"ARateThatIsNotPositive",
                R"({"learning_rate": 0.0, "parts": [{"optimizer": {"type": "sgd"}}]})",
                "optimizer 'learning_rate'", "must be positive"}),
    file_row_name);

/** @brief Tests that asking for a part past the last stops the process. */
TEST_F(Medium_CompositeOptimizerFatal, APartPastTheLastStopsTheProcess)
{
    const std::vector<ParameterSlot> all = model();
    const std::unique_ptr<CompositeOptimizer> whole = two_rates(all);

    SA_EXPECT_FATAL(static_cast<void>(whole->part(2)), "2 part(s)", "part 2");
}
