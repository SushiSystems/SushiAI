/**************************************************************************/
/* test_fusion_summary.cpp                                                */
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
 * @file test_fusion_summary.cpp
 * @brief Tests the counts a report prints for what the fusion pass did and refused.
 * @author Mustafa Garip
 * @see tests/applications/programs/source/test_fusion_summary.md
 */

#include "fusion_summary.hpp"

#include <vector>

#include <gtest/gtest.h>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/graph/fusion.hpp>
#include <SushiAI/ops/ops.hpp>

using namespace SushiAI;

namespace
{
    /** @brief Returns a chain that became a node of @p form. */
    Graph::FusedSubtree fused_as(Graph::FusedForm form)
    {
        Graph::FusedSubtree subtree;
        subtree.form = form;
        return subtree;
    }

    /** @brief Returns a chain @p reason kept from @p form. */
    Graph::DeclinedFusion declined_form(Graph::FusedForm form, Graph::FusionDecline reason)
    {
        Graph::DeclinedFusion refused;
        refused.form = form;
        refused.reason = reason;
        return refused;
    }

    /** @brief Returns a gelu that had no catalog entry to try. */
    Graph::DeclinedFusion declined_gelu()
    {
        Graph::DeclinedFusion refused;
        refused.op = Ops::K_GELU.id;
        refused.reason = Graph::FusionDecline::NoCatalogEntry;
        return refused;
    }
} // namespace

/** @brief Tests that fused chains are counted by form, in the order each form first appears. */
TEST(Small_FusionSummary, FusedChainsAreCountedByFormInTheOrderOfFirstAppearance)
{
    const std::vector<Graph::FusedSubtree> fused = {fused_as(Graph::FusedForm::GEMMBiasReLU),
                                                    fused_as(Graph::FusedForm::GEMMBias),
                                                    fused_as(Graph::FusedForm::GEMMBiasReLU)};

    const std::vector<Apps::FusedCount> counts = Apps::count_fused(
        SushiRuntime::span<const Graph::FusedSubtree>(fused.data(), fused.size()));

    ASSERT_EQ(counts.size(), 2u);
    EXPECT_EQ(counts[0].form, "gemm+bias+relu");
    EXPECT_EQ(counts[0].count, 2u);
    EXPECT_EQ(counts[1].form, "gemm+bias");
    EXPECT_EQ(counts[1].count, 1u);
}

/** @brief Tests that refused chains are counted by what they would have become and why. */
TEST(Small_FusionSummary, RefusedChainsAreCountedBySubjectAndReason)
{
    const std::vector<Graph::DeclinedFusion> declined = {
        declined_form(Graph::FusedForm::GEMMBiasReLU, Graph::FusionDecline::ValueIsObserved),
        declined_form(Graph::FusedForm::GEMMBiasReLU,
                      Graph::FusionDecline::ValueHasOtherConsumers),
        declined_form(Graph::FusedForm::GEMMBiasReLU, Graph::FusionDecline::ValueIsObserved)};

    const std::vector<Apps::DeclineCount> counts = Apps::count_declines(
        SushiRuntime::span<const Graph::DeclinedFusion>(declined.data(), declined.size()));

    ASSERT_EQ(counts.size(), 2u);
    EXPECT_EQ(counts[0].subject, "gemm+bias+relu");
    EXPECT_EQ(counts[0].reason, Graph::FusionDecline::ValueIsObserved);
    EXPECT_EQ(counts[0].count, 2u);
    EXPECT_EQ(counts[1].reason, Graph::FusionDecline::ValueHasOtherConsumers);
    EXPECT_EQ(counts[1].count, 1u);
}

/** @brief Tests that a chain with no form to try is named by its operation. */
TEST(Small_FusionSummary, AChainWithNoFormIsNamedByItsOperation)
{
    const std::vector<Graph::DeclinedFusion> declined = {declined_gelu()};

    const std::vector<Apps::DeclineCount> counts = Apps::count_declines(
        SushiRuntime::span<const Graph::DeclinedFusion>(declined.data(), declined.size()));

    ASSERT_EQ(counts.size(), 1u);
    EXPECT_EQ(counts[0].subject, "sushiai.gelu");
    EXPECT_EQ(counts[0].reason, Graph::FusionDecline::NoCatalogEntry);
}

/** @brief Tests that a report of nothing gives no count. */
TEST(Small_FusionSummary, AReportOfNothingGivesNoCount)
{
    EXPECT_TRUE(Apps::count_fused(SushiRuntime::span<const Graph::FusedSubtree>()).empty());
    EXPECT_TRUE(Apps::count_declines(SushiRuntime::span<const Graph::DeclinedFusion>()).empty());
}
