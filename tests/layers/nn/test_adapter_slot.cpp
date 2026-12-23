/**************************************************************************/
/* test_adapter_slot.cpp                                                  */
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
 * @file test_adapter_slot.cpp
 * @brief Tests the walk and the copy of the slot a layer holds its adapter in.
 * @author Mustafa Garip
 */

#include <memory>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include <SushiAI/nn/adapter_slot.hpp>
#include <SushiAI/nn/layers.hpp>
#include <SushiAI/nn/lora_adapter.hpp>
#include <SushiAI/nn/module.hpp>

using namespace SushiAI;

namespace
{
    /** @brief Returns the names of the layers @p layer offers a slot of. */
    std::vector<std::string> slot_names(NN::Linear& layer)
    {
        std::vector<std::string> names;
        auto ignore = [](const std::string&, auto&)
        {

        };
        auto on_slot = [&names](const std::string& name, NN::AdapterSlot&)
        {
            names.push_back(name);
        };
        const NN::StateVisitor visitor(ignore, ignore, on_slot);
        NN::walk_state(layer, "head", visitor);
        return names;
    }
} // namespace

/** @brief Tests that a walk offers the slot under the layer's own name. */
TEST(Small_AdapterSlot, AWalkOffersTheSlotUnderTheLayersName)
{
    NN::Linear layer{4, 3};

    EXPECT_EQ(slot_names(layer), std::vector<std::string>{"head"});
    EXPECT_FALSE(layer.adapter.attached());
}

/** @brief Tests that a copy of an adapted layer holds an adapter of its own. */
TEST(Small_AdapterSlot, ACopyClonesTheAdapter)
{
    NN::Linear layer{4, 3};
    layer.adapter.attach(std::make_unique<NN::LoraAdapter>(NN::AdapterOptions{}));

    const NN::Linear copy = layer;

    ASSERT_TRUE(copy.adapter.attached());
    EXPECT_NE(copy.adapter.adapter(), layer.adapter.adapter());
}
