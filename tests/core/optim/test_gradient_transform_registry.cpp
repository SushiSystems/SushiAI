/**************************************************************************/
/* test_gradient_transform_registry.cpp                                   */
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
 * @file test_gradient_transform_registry.cpp
 * @brief Tests the table of gradient transforms and the keys that add them to an optimizer.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <SushiAI/config/value.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/optim/gradient_transform.hpp>
#include <SushiAI/optim/gradient_transform_chain.hpp>
#include <SushiAI/optim/gradient_transform_registry.hpp>
#include <SushiAI/optim/optimizer.hpp>
#include <SushiAI/optim/optimizer_registry.hpp>
#include <SushiAI/optim/parameter_slot.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/tensor_values/tensor_values.hpp>

#include <tolerance.hpp>

#include "transform_run.hpp"

using namespace SushiAI;
using TransformTest::HostSlot;
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief Holds a quiet NaN. */
    constexpr double K_NAN = std::numeric_limits<double>::quiet_NaN();

    /** @brief Holds positive infinity. */
    constexpr double K_INFINITY = std::numeric_limits<double>::infinity();

    /** @brief Holds the learning rate of the chain's optimizer. */
    constexpr double K_RATE = 0.5;

    /** @brief Holds the numbers the chain of six is made with. */
    constexpr double K_LIMIT = 8.0;
    constexpr double K_THRESHOLD = 3.0;
    constexpr double K_CLIPPING = 0.5;
    constexpr double K_EPS = 1e-3;
    constexpr double K_MAX_NORM = 2.0;

    /**
     * @brief Bounds an update through the six stages in units of the element type's roundoff.
     *
     * About 32 rounded operations lie between a gradient and its update of order one, and the
     * subtraction from a parameter of up to 4 adds 4 more; 64 is the next power of two.
     */
    constexpr double K_CHAIN_ROUNDOFFS = 64.0;

    /** @brief Spells an SGD of rate K_RATE behind the six transforms, in chain order. */
    constexpr const char* K_CHAIN_OF_SIX = R"({
        "learning_rate": 0.5,
        "gradient_transforms": [
            {"type": "zero_nans"},
            {"type": "clip_by_value", "limit": 8.0},
            {"type": "clip_by_block_rms", "threshold": 3.0},
            {"type": "adaptive_grad_clip", "clipping": 0.5, "eps": 0.001},
            {"type": "centralize"},
            {"type": "clip_by_global_norm", "max_norm": 2.0}
        ]})";

    /** @brief Returns the three slots of the chain case: two matrices and a vector. */
    std::vector<HostSlot> chain_slots()
    {
        return {
            HostSlot{{3.0, 4.0, 0.0, 0.0, 0.5, 0.5, 0.5, 0.5},
                     {40.0, K_NAN, -30.0, 2.0, 0.25, -0.5, 0.75, K_INFINITY}, 2, 4, true},
            HostSlot{{0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0},
                     {0.5, -9.0, 1.5, 12.0, -2.5, 3.0, 0.125, -0.25}, 2, 1, true},
            HostSlot{{0.125, -0.25, 0.375}, {5.0, -7.0, 0.5}, 1, 3, false}};
    }

    /** @brief Returns each parameter of @p slots after the six stages and one SGD update. */
    std::vector<std::vector<double>> reference_parameters(std::vector<HostSlot> slots)
    {
        for (HostSlot& slot : slots)
        {
            TransformTest::zero_non_finite(slot);
            TransformTest::clip_by_value(slot, K_LIMIT);
            TransformTest::clip_by_block_rms(slot, K_THRESHOLD);
            TransformTest::adaptive_clip(slot, K_CLIPPING, K_EPS);
            TransformTest::centralize(slot);
        }

        const double factor = TransformTest::global_norm_factor(slots, K_MAX_NORM);
        std::vector<std::vector<double>> parameters;
        for (const HostSlot& slot : slots)
        {
            std::vector<double> moved = slot.parameter;
            for (std::size_t i = 0; i < moved.size(); ++i)
                moved[i] -= K_RATE * factor * slot.gradient[i];
            parameters.push_back(std::move(moved));
        }

        return parameters;
    }

    /** @brief Names one element type and the roundoff its chain is held to. */
    struct ChainRow
    {
        DType dtype;      /**< @brief Holds the element type of every slot. */
        double roundoff;  /**< @brief Holds the unit roundoff of that type. */
    };

    /** @brief Names one transform type and the keys that build it. */
    struct TypeRow
    {
        std::string_view type;  /**< @brief Holds the "type" of the entry. */
        const char* attributes; /**< @brief Holds the entry without its "type". */
    };

    /** @brief Provides slots, an SGD over them and the names of its chain. */
    class Small_GradientTransformRegistry : public TransformTest::TransformRun
    {
        protected:
            /** @brief Returns the slots of chain_slots() as tensors of @p dtype. */
            std::vector<Optim::ParameterSlot> device_slots(DType dtype = DType::Float32)
            {
                const std::vector<HostSlot> host = chain_slots();
                std::vector<Optim::ParameterSlot> slots;
                slots.push_back(shaped(host[0], Shape{2, 4}, 0, dtype));
                slots.push_back(shaped(host[1], Shape{4, 2}, 1, dtype));
                slots.push_back(shaped(host[2], Shape{3}, 0, dtype));
                return slots;
            }

            /** @brief Returns an SGD over device_slots() that @p text describes. */
            Result<std::unique_ptr<Optim::Optimizer>> sgd_of(std::string_view text,
                                                             DType dtype = DType::Float32)
            {
                return Optim::make_optimizer(backend, "sgd", device_slots(dtype),
                                             attributes(text), "optimizer");
            }

            /** @brief Returns the type names of the chain of @p optimizer, in order. */
            static std::vector<std::string> chain_of(const Optim::Optimizer& optimizer)
            {
                std::vector<std::string> names;
                const Optim::GradientTransformChain& chain = optimizer.gradient_transforms();
                for (std::size_t index = 0; index < chain.size(); ++index)
                    names.emplace_back(chain.at(index).type_name());
                return names;
            }

        private:
            /** @brief Returns @p host as a slot of @p shape whose units lie along @p unit_axis. */
            Optim::ParameterSlot shaped(const HostSlot& host, const Shape& shape,
                                        std::int32_t unit_axis, DType dtype)
            {
                Optim::ParameterSlot slot{"slot", tensor_of(host.parameter, shape, dtype),
                                          tensor_of(host.gradient, shape, dtype)};
                slot.unit_axis = unit_axis;
                return slot;
            }
    };

    /** @brief Provides one element type to the chain case. */
    class Small_GradientTransformChainOfSix : public Small_GradientTransformRegistry,
                                              public ::testing::WithParamInterface<ChainRow>
    {
    };

    /** @brief Provides one transform type to the cases over every type. */
    class Small_GradientTransformType : public Small_GradientTransformRegistry,
                                        public ::testing::WithParamInterface<TypeRow>
    {
    };

    /** @brief Returns the types of the registry, in table order. */
    std::vector<std::string> registered_types()
    {
        std::vector<std::string> types;
        for (const Optim::GradientTransformEntry& entry : Optim::K_GRADIENT_TRANSFORM_REGISTRY)
            types.emplace_back(entry.type);
        return types;
    }
} // namespace

/** @brief Tests that the table names the six transforms, sorted by type. */
TEST(Small_GradientTransformTable, TheTableNamesTheSixTransformsSortedByType)
{
    EXPECT_THAT(registered_types(),
                ::testing::ElementsAre("adaptive_grad_clip", "centralize", "clip_by_block_rms",
                                       "clip_by_global_norm", "clip_by_value", "zero_nans"));
}

/** @brief Tests that each type of the table builds the transform of that name. */
TEST_P(Small_GradientTransformType, EachTypeBuildsTheTransformOfItsName)
{
    const std::vector<Optim::ParameterSlot> slots = device_slots();

    SA_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<Optim::GradientTransform> transform,
        Optim::make_gradient_transform(backend.engine(), GetParam().type, span_of(slots),
                                       attributes(GetParam().attributes), "entry"));

    EXPECT_EQ(transform->type_name(), GetParam().type);
}

INSTANTIATE_TEST_SUITE_P(
    Rows, Small_GradientTransformType,
    ::testing::Values(TypeRow{"adaptive_grad_clip", R"({"clipping": 0.5})"},
                      TypeRow{"centralize", "{}"},
                      TypeRow{"clip_by_block_rms", R"({"threshold": 3.0})"},
                      TypeRow{"clip_by_global_norm", R"({"max_norm": 2.0})"},
                      TypeRow{"clip_by_value", R"({"limit": 8.0})"},
                      TypeRow{"zero_nans", "{}"}));

/** @brief Tests that a type the table does not hold is refused with the ones it holds. */
TEST_F(Small_GradientTransformRegistry, ATypeTheTableDoesNotHoldIsRefused)
{
    const std::vector<Optim::ParameterSlot> slots = device_slots();

    SA_EXPECT_FAILURE(Optim::make_gradient_transform(backend.engine(), "trust_ratio",
                                                     span_of(slots), attributes("{}"), "entry"),
                      StatusCode::InvalidDescription,
                      "unknown gradient transform type 'trust_ratio'", "'zero_nans'");
}

/** @brief Tests that a chain of the six moves the parameters as the host reference does. */
TEST_P(Small_GradientTransformChainOfSix, AChainOfTheSixEqualsItsHostReference)
{
    const std::vector<std::vector<double>> expected = reference_parameters(chain_slots());
    const double tolerance = K_CHAIN_ROUNDOFFS * GetParam().roundoff;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Optim::Optimizer> optimizer,
                            sgd_of(K_CHAIN_OF_SIX, GetParam().dtype));

    SA_EXPECT_OK(optimizer->step());

    EXPECT_THAT(SaTest::read_tensor(optimizer->parameters()[0].parameter),
                ::testing::Pointwise(::testing::DoubleNear(tolerance), expected[0]));
    EXPECT_THAT(SaTest::read_tensor(optimizer->parameters()[1].parameter),
                ::testing::Pointwise(::testing::DoubleNear(tolerance), expected[1]));
    EXPECT_THAT(SaTest::read_tensor(optimizer->parameters()[2].parameter),
                ::testing::Pointwise(::testing::DoubleNear(tolerance), expected[2]));
}

INSTANTIATE_TEST_SUITE_P(
    Rows, Small_GradientTransformChainOfSix,
    ::testing::Values(ChainRow{DType::Float32, TestSupport::unit_roundoff<float>()},
                      ChainRow{DType::Float64, TestSupport::unit_roundoff<double>()}));

/** @brief Tests that the list is added to the optimizer in the order it is written. */
TEST_F(Small_GradientTransformRegistry, TheListIsAddedInTheOrderItIsWritten)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Optim::Optimizer> optimizer,
                            sgd_of(K_CHAIN_OF_SIX));

    EXPECT_THAT(chain_of(*optimizer),
                ::testing::ElementsAre("zero_nans", "clip_by_value", "clip_by_block_rms",
                                       "adaptive_grad_clip", "centralize",
                                       "clip_by_global_norm"));
    EXPECT_EQ(optimizer->gradient_clip(), nullptr);
}

/** @brief Tests that the clip_norm key is the chain's ClipByGlobalNorm. */
TEST_F(Small_GradientTransformRegistry, TheClipNormKeyIsTheChainsClipByGlobalNorm)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Optim::Optimizer> optimizer,
                            sgd_of(R"({"learning_rate": 0.5, "clip_norm": 2.0})"));

    EXPECT_THAT(chain_of(*optimizer), ::testing::ElementsAre("clip_by_global_norm"));
    ASSERT_NE(optimizer->gradient_clip(), nullptr);
    EXPECT_EQ(optimizer->gradient_clip()->max_norm(), 2.0);
    EXPECT_EQ(optimizer->gradient_transforms().at(0).update_scale(),
              &optimizer->gradient_clip()->scale());
}

/** @brief Tests that clip_norm beside a list ends the chain behind the listed transforms. */
TEST_F(Small_GradientTransformRegistry, TheClipNormKeyEndsTheListedChain)
{
    SA_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<Optim::Optimizer> optimizer,
        sgd_of(R"({"learning_rate": 0.5, "clip_norm": 2.0,
                   "gradient_transforms": [{"type": "zero_nans"}, {"type": "centralize"}]})"));

    EXPECT_THAT(chain_of(*optimizer),
                ::testing::ElementsAre("zero_nans", "centralize", "clip_by_global_norm"));
}

/** @brief Tests that an optimizer with neither key has an empty chain. */
TEST_F(Small_GradientTransformRegistry, NeitherKeyLeavesTheChainEmpty)
{
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Optim::Optimizer> optimizer,
                            sgd_of(R"({"learning_rate": 0.5})"));

    SA_EXPECT_OK(Optim::apply_gradient_keys(backend, *optimizer, attributes("{}"), "optimizer"));

    EXPECT_EQ(optimizer->gradient_transforms().size(), 0u);
    EXPECT_EQ(optimizer->gradient_clip(), nullptr);
}

/** @brief Tests that clip_norm beside a listed global-norm clip is refused. */
TEST_F(Small_GradientTransformRegistry, AClipNormBesideAListedGlobalNormClipIsRefused)
{
    SA_EXPECT_FAILURE(
        sgd_of(R"({"learning_rate": 0.5, "clip_norm": 2.0, "gradient_transforms":
                   [{"type": "clip_by_global_norm", "max_norm": 1.0}]})"),
        StatusCode::InvalidDescription, "optimizer 'clip_norm'",
        "'clip_by_global_norm' cannot follow it");
}

/** @brief Tests that a transform listed behind the global-norm clip is refused by position. */
TEST_F(Small_GradientTransformRegistry, ATransformBehindTheGlobalNormClipIsRefused)
{
    SA_EXPECT_FAILURE(
        sgd_of(R"({"learning_rate": 0.5, "gradient_transforms":
                   [{"type": "clip_by_global_norm", "max_norm": 1.0}, {"type": "zero_nans"}]})"),
        StatusCode::InvalidDescription, "optimizer 'gradient_transforms' entry 1",
        "the last gradient transform", "'zero_nans' cannot follow it");
}

/** @brief Tests that an entry with no type, a bad entry and a list that is no array are refused. */
TEST_F(Small_GradientTransformRegistry, AListItCannotReadIsRefused)
{
    SA_EXPECT_FAILURE(
        sgd_of(R"({"learning_rate": 0.5, "gradient_transforms": [{"limit": 1.0}]})"),
        StatusCode::InvalidDescription, "optimizer 'gradient_transforms' entry 0 has no 'type'");
    SA_EXPECT_FAILURE(
        sgd_of(R"({"learning_rate": 0.5, "gradient_transforms":
                   [{"type": "zero_nans"}, {"type": "clip_by_value"}]})"),
        StatusCode::InvalidDescription, "entry 1 has no 'limit'");
    SA_EXPECT_FAILURE(
        sgd_of(R"({"learning_rate": 0.5, "gradient_transforms": [{"type": "trust_ratio"}]})"),
        StatusCode::InvalidDescription,
        "'gradient_transforms' entry 0: unknown gradient transform type 'trust_ratio'");
    SA_EXPECT_FAILURE(sgd_of(R"({"learning_rate": 0.5, "gradient_transforms": 3})"),
                      StatusCode::InvalidDescription, "optimizer 'gradient_transforms'");
}
