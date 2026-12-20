/**************************************************************************/
/* test_unit_layout.cpp                                                   */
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
 * @file test_unit_layout.cpp
 * @brief Tests the units of a parameter slot along its unit axis.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/optim/parameter_slot.hpp>
#include <SushiAI/optim/unit_layout.hpp>
#include <SushiAI/shape/shape.hpp>

#include "transform_run.hpp"

using namespace SushiAI;

namespace
{
    /** @brief Names one layer shape, its unit axis and the layout it gives. */
    struct LayoutRow
    {
        std::vector<std::int64_t> extents; /**< @brief Holds the layer shape. */
        std::int32_t unit_axis;            /**< @brief Holds the axis of the units. */
        std::size_t units;                 /**< @brief Holds the expected unit count. */
        std::size_t inner;                 /**< @brief Holds the expected inner count. */
        std::size_t fan;                   /**< @brief Holds the expected fan. */
    };

    /** @brief Provides slots of a stated layer shape. */
    class Small_UnitLayout : public TransformTest::TransformRun
    {
        protected:
            /** @brief Returns a slot of zeros whose tensors have the shape @p extents. */
            Optim::ParameterSlot shaped_slot(const std::vector<std::int64_t>& extents,
                                             std::int32_t unit_axis)
            {
                const Shape shape(
                    SushiRuntime::span<const std::int64_t>(extents.data(), extents.size()));
                const std::vector<double> zeros(
                    static_cast<std::size_t>(shape.num_elements()), 0.0);
                return layer_slot(shape, unit_axis, zeros, zeros);
            }
    };

    /** @brief Provides one layout row to the cases over every row. */
    class Small_UnitLayoutRow : public Small_UnitLayout,
                                public ::testing::WithParamInterface<LayoutRow>
    {
    };
} // namespace

/** @brief Tests that each layer shape and axis give the stated units, inner count and fan. */
TEST_P(Small_UnitLayoutRow, TheLayoutCountsTheUnitsAlongTheStatedAxis)
{
    const Optim::ParameterSlot slot = shaped_slot(GetParam().extents, GetParam().unit_axis);

    SA_ASSERT_OK_AND_ASSIGN(const Optim::UnitLayout layout, Optim::unit_layout_of(slot));

    EXPECT_EQ(layout.units, GetParam().units);
    EXPECT_EQ(layout.inner, GetParam().inner);
    EXPECT_EQ(layout.fan, GetParam().fan);
}

INSTANTIATE_TEST_SUITE_P(Rows, Small_UnitLayoutRow,
                         ::testing::Values(LayoutRow{{5}, 0, 1, 5, 5},
                                           LayoutRow{{2, 3}, 0, 2, 3, 3},
                                           LayoutRow{{2, 3}, 1, 3, 1, 2},
                                           LayoutRow{{2, 3, 4}, 0, 2, 12, 12},
                                           LayoutRow{{2, 3, 4}, 1, 3, 4, 8},
                                           LayoutRow{{2, 3, 4}, 2, 4, 1, 6}));

/** @brief Tests that a vector has no fan axis and a matrix has one. */
TEST_F(Small_UnitLayout, OnlyALayerShapeOfTwoOrMoreAxesHasAFan)
{
    EXPECT_FALSE(Optim::has_fan_axes(shaped_slot({5}, 0)));
    EXPECT_TRUE(Optim::has_fan_axes(shaped_slot({2, 3}, 0)));
}

/** @brief Tests that the stated layer shape decides the units of a flat parameter. */
TEST_F(Small_UnitLayout, AStatedLayerShapeDecidesTheUnitsOfAFlatParameter)
{
    Optim::ParameterSlot slot = shaped_slot({6}, 0);
    slot.original_shape = Shape{2, 3};

    SA_ASSERT_OK_AND_ASSIGN(const Optim::UnitLayout layout, Optim::unit_layout_of(slot));

    EXPECT_TRUE(Optim::has_fan_axes(slot));
    EXPECT_EQ(layout.units, 2u);
    EXPECT_EQ(layout.inner, 3u);
}

/** @brief Tests that a unit axis the layer shape does not have is refused by name. */
TEST_F(Small_UnitLayout, AnAxisTheShapeDoesNotHaveIsRefused)
{
    SA_EXPECT_FAILURE(Optim::unit_layout_of(shaped_slot({2, 3}, 2)),
                      StatusCode::InvalidDescription, "'layer'", "unit axis 2", "2 axes");
    SA_EXPECT_FAILURE(Optim::unit_layout_of(shaped_slot({2, 3}, -1)),
                      StatusCode::InvalidDescription, "unit axis -1");
}

/** @brief Tests that a layer shape of another element count than the parameter is refused. */
TEST_F(Small_UnitLayout, ALayerShapeOfAnotherSizeIsRefused)
{
    Optim::ParameterSlot slot = shaped_slot({6}, 0);
    slot.original_shape = Shape{2, 4};

    SA_EXPECT_FAILURE(Optim::unit_layout_of(slot), StatusCode::InvalidDescription,
                      "holds 6 elements", "layer shape holds 8");
}
