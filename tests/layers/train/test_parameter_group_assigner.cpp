/**************************************************************************/
/* test_parameter_group_assigner.cpp                                      */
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
 * @file test_parameter_group_assigner.cpp
 * @brief Tests the check of a group assignment and its write into the slots of an optimizer.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <vector>
#include <gtest/gtest.h>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/failure/check.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/optim/optimizer.hpp>
#include <SushiAI/optim/parameter_group.hpp>
#include <SushiAI/train/parameter_group_assigner.hpp>
#include <SushiAI/train/training_graph.hpp>

#include "named_bindings.hpp"

namespace
{
    using SushiAI::Result;
    using SushiAI::StatusCode;
    using SushiAI::Optim::ParameterGroup;
    using SushiAI::Optim::ParameterSlot;
    using SushiAI::Test::named_binding;
    using SushiAI::Test::span_of;
    using SushiAI::Train::assign_slot_groups;
    using SushiAI::Train::check_group_assignment;
    using SushiAI::Train::GroupAssignment;
    using SushiAI::Train::ParameterBinding;

    /** @brief Returns the assignment it was built with, whatever the bindings are. */
    class FixedAssigner final : public SushiAI::Train::ParameterGroupAssigner
    {
        public:
            /** @brief Takes the assignment every call returns. */
            explicit FixedAssigner(GroupAssignment assignment) : assignment_(std::move(assignment))
            {
            }

            /** @brief Returns the assignment the assigner was built with. */
            [[nodiscard]] Result<GroupAssignment> assign(
                SushiRuntime::span<const ParameterBinding>) const noexcept override
            {
                return assignment_;
            }

        private:
            /** @brief Holds the assignment every call returns. */
            GroupAssignment assignment_;
    };

    /** @brief Refuses every list of bindings. */
    class RefusingAssigner final : public SushiAI::Train::ParameterGroupAssigner
    {
        public:
            /** @brief Returns InvalidDescription that names the assigner. */
            [[nodiscard]] Result<GroupAssignment> assign(
                SushiRuntime::span<const ParameterBinding>) const noexcept override
            {
                SA_FAIL_IF(true, StatusCode::InvalidDescription, "the refusing assigner refuses");
                return GroupAssignment();
            }
    };

    /** @brief Returns an assignment of @p group_count groups over the indices @p group_of. */
    GroupAssignment assignment_of(std::size_t group_count, std::vector<std::uint32_t> group_of)
    {
        GroupAssignment assignment;
        assignment.groups.resize(group_count);
        assignment.group_of = std::move(group_of);
        return assignment;
    }

    /** @brief Returns the group_id of each of @p slots. */
    std::vector<std::uint32_t> ids_of(const std::vector<ParameterSlot>& slots)
    {
        std::vector<std::uint32_t> ids;
        for (const ParameterSlot& slot : slots)
            ids.push_back(slot.group_id);
        return ids;
    }

    /** @brief Holds the two bindings every case of this file sorts. */
    const std::vector<ParameterBinding> K_BINDINGS{named_binding("weight"), named_binding("bias")};
} // namespace

/** @brief Tests that an assignment whose indices all name a group is accepted. */
TEST(Small_GroupAssignment, AnAssignmentThatCoversItsParametersIsAccepted)
{
    SA_EXPECT_OK(check_group_assignment(assignment_of(2, {1, 0, 1}), 3));
}

/** @brief Tests that an assignment without a group is refused. */
TEST(Small_GroupAssignment, AnAssignmentWithoutAGroupIsRefused)
{
    SA_EXPECT_FAILURE(check_group_assignment(assignment_of(0, {}), 0),
                      StatusCode::InvalidDescription, "holds no group");
}

/** @brief Tests that an assignment over another count of parameters is refused with both. */
TEST(Small_GroupAssignment, AnAssignmentOfAnotherCountIsRefusedWithBothCounts)
{
    SA_EXPECT_FAILURE(check_group_assignment(assignment_of(1, {0, 0}), 3),
                      StatusCode::InvalidDescription, "2 parameter(s)", "has 3");
}

/** @brief Tests that an index past the groups is refused with the parameter and the group. */
TEST(Small_GroupAssignment, AnIndexPastTheGroupsIsRefused)
{
    SA_EXPECT_FAILURE(check_group_assignment(assignment_of(2, {0, 2}), 2),
                      StatusCode::InvalidDescription, "parameter 1", "group 2", "2 group(s)");
}

/** @brief Tests that each slot takes the group of the binding at its index. */
TEST(Small_SlotGroups, EachSlotTakesTheGroupOfItsBinding)
{
    const FixedAssigner assigner(assignment_of(3, {2, 1}));
    std::vector<ParameterSlot> slots(2);

    SA_EXPECT_OK(assign_slot_groups(assigner, span_of(K_BINDINGS),
                                    SushiRuntime::span<ParameterSlot>(slots.data(), slots.size())));

    EXPECT_EQ(ids_of(slots), (std::vector<std::uint32_t>{2, 1}));
}

/** @brief Tests that the groups of the assignment come back, in its order. */
TEST(Small_SlotGroups, TheGroupsOfTheAssignmentComeBack)
{
    GroupAssignment assignment = assignment_of(2, {0, 1});
    assignment.groups[1].lr_scale = 0.25;
    const FixedAssigner assigner(assignment);
    std::vector<ParameterSlot> slots(2);

    SA_ASSERT_OK_AND_ASSIGN(
        const std::vector<ParameterGroup> groups,
        assign_slot_groups(assigner, span_of(K_BINDINGS),
                           SushiRuntime::span<ParameterSlot>(slots.data(), slots.size())));

    ASSERT_EQ(groups.size(), 2u);
    EXPECT_EQ(groups[1].lr_scale, 0.25);
}

/** @brief Tests that another count of slots than bindings is refused with both counts. */
TEST(Small_SlotGroups, AnotherCountOfSlotsIsRefused)
{
    const FixedAssigner assigner(assignment_of(1, {0, 0}));
    std::vector<ParameterSlot> slots(3);

    SA_EXPECT_FAILURE(
        assign_slot_groups(assigner, span_of(K_BINDINGS),
                           SushiRuntime::span<ParameterSlot>(slots.data(), slots.size())),
        StatusCode::InvalidDescription, "3 slot(s)", "2 trainable parameter(s)");
}

/** @brief Tests that an assignment the check refuses leaves every slot in its group. */
TEST(Small_SlotGroups, ARefusedAssignmentLeavesTheSlots)
{
    const FixedAssigner assigner(assignment_of(2, {1, 5}));
    std::vector<ParameterSlot> slots(2);

    SA_EXPECT_FAILURE(
        assign_slot_groups(assigner, span_of(K_BINDINGS),
                           SushiRuntime::span<ParameterSlot>(slots.data(), slots.size())),
        StatusCode::InvalidDescription, "group 5");

    EXPECT_EQ(ids_of(slots), (std::vector<std::uint32_t>{0, 0}));
}

/** @brief Tests that the refusal of the assigner comes back as it was given. */
TEST(Small_SlotGroups, TheRefusalOfTheAssignerComesBack)
{
    const RefusingAssigner assigner;
    std::vector<ParameterSlot> slots(2);

    SA_EXPECT_FAILURE(
        assign_slot_groups(assigner, span_of(K_BINDINGS),
                           SushiRuntime::span<ParameterSlot>(slots.data(), slots.size())),
        StatusCode::InvalidDescription, "the refusing assigner refuses");
}
