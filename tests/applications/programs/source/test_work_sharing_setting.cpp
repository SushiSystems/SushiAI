/**************************************************************************/
/* test_work_sharing_setting.cpp                                          */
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
 * @file test_work_sharing_setting.cpp
 * @brief Tests that apply_work_sharing hands a training file's sharing to the engine.
 * @author Mustafa Garip
 * @see tests/applications/programs/README.md
 */

#include "work_sharing_setting.hpp"

#include <gtest/gtest.h>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiBLAS/engine/work_sharing.hpp>
#include <SushiAI/config/train_config.hpp>

using namespace SushiAI;

namespace
{
    /** @brief Returns a training file's spec that states @p sharing and nothing else. */
    Config::TrainSpec spec_with(Config::WorkSharing sharing)
    {
        Config::TrainSpec spec;
        spec.work_sharing = sharing;
        return spec;
    }
} // namespace

/** @brief Tests that a file stating "time" turns time sharing on in the engine. */
TEST(Small_WorkSharingSetting, ATimeFileSetsTheEngineToTime)
{
    SushiBLAS::Engine engine{SushiBLAS::Engine::Host{}};

    Apps::apply_work_sharing(spec_with(Config::WorkSharing::Time), engine);

    EXPECT_EQ(engine.work_sharing(), SushiBLAS::WorkSharing::Time);
}

/** @brief Tests that a file stating "energy" turns energy sharing on in the engine. */
TEST(Small_WorkSharingSetting, AnEnergyFileSetsTheEngineToEnergy)
{
    SushiBLAS::Engine engine{SushiBLAS::Engine::Host{}};

    Apps::apply_work_sharing(spec_with(Config::WorkSharing::Energy), engine);

    EXPECT_EQ(engine.work_sharing(), SushiBLAS::WorkSharing::Energy);
}

/** @brief Tests that a file without the key turns sharing off, whatever the engine held. */
TEST(Small_WorkSharingSetting, AFileWithoutTheKeySetsTheEngineOff)
{
    SushiBLAS::Engine engine{SushiBLAS::Engine::Host{}};
    engine.set_work_sharing(SushiBLAS::WorkSharing::Time);

    Apps::apply_work_sharing(Config::TrainSpec{}, engine);

    EXPECT_EQ(engine.work_sharing(), SushiBLAS::WorkSharing::Off);
}
