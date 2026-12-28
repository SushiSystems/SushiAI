/**************************************************************************/
/* test_replay_setting.cpp                                                */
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
 * @file test_replay_setting.cpp
 * @brief Tests how step_submission_of reads a training file's replay key.
 * @author Mustafa Garip
 * @see tests/applications/programs/README.md
 */

#include "replay_setting.hpp"

#include <gtest/gtest.h>
#include <SushiAI/config/train_config.hpp>
#include <SushiAI/execution/step_submission.hpp>

using namespace SushiAI;

/** @brief Tests that a file without the key asks for what a backend does by default. */
TEST(Small_ReplaySetting, AFileWithoutTheKeyAsksForTheDefaultOfABackend)
{
    EXPECT_EQ(Apps::step_submission_of(Config::TrainSpec{}), K_DEFAULT_STEP_SUBMISSION);
}

/** @brief Tests that a file stating "replay": true has its steps recorded as one command graph. */
TEST(Small_ReplaySetting, AFileThatTurnsReplayOnAsksForACommandGraph)
{
    Config::TrainSpec spec;
    spec.replay = true;

    EXPECT_EQ(Apps::step_submission_of(spec), StepSubmission::CommandGraph);
}

/** @brief Tests that a file stating "replay": false has every task submitted at every step. */
TEST(Small_ReplaySetting, AFileThatTurnsReplayOffAsksForEachTask)
{
    Config::TrainSpec spec;
    spec.replay = false;

    EXPECT_EQ(Apps::step_submission_of(spec), StepSubmission::EachTask);
}
