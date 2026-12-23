/**************************************************************************/
/* test_lora_plus_assigner.cpp                                            */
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
 * @file test_lora_plus_assigner.cpp
 * @brief Tests the rate groups LoRA+ gives the up matrices.
 * @author Mustafa Garip
 */

#include <memory>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/train/lora_plus_assigner.hpp>
#include <SushiAI/train/parameter_groups.hpp>
#include <SushiAI/train/role_group_assigner.hpp>

using namespace SushiAI;

/** @brief Tests that the up matrices move to one scaled copy of their group. */
TEST(Small_LoraPlusAssigner, RaisesTheRateOfTheUpMatricesAlone)
{
    std::vector<Train::ParameterBinding> bindings;
    for (const char* name : {"a.weight", "a.lora_a", "a.lora_b", "b.lora_b"})
    {
        Train::ParameterBinding binding;
        binding.name = name;
        bindings.push_back(binding);
    }
    const Train::LoraPlusAssigner assigner(std::make_unique<Train::RoleGroupAssigner>(), 4.0);

    SA_ASSERT_OK_AND_ASSIGN(const Train::GroupAssignment assignment,
                            assigner.assign({bindings.data(), bindings.size()}));

    const auto rate = [&assignment](std::size_t i)
    {
        return assignment.groups[assignment.group_of[i]].lr_scale;
    };
    EXPECT_EQ(assignment.group_of[0], assignment.group_of[1]);
    EXPECT_EQ(assignment.group_of[2], assignment.group_of[3]);
    EXPECT_EQ(rate(2), 4.0 * rate(1));
}
