/**************************************************************************/
/* run_start.hpp                                                          */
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
 * @file run_start.hpp
 * @brief Declares where the model state and the run state of `sushiai train` start from.
 * @author Mustafa Garip
 */

#pragma once

#include <string>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiAI/config/train_config.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/io/run_checkpoint.hpp>
#include <SushiAI/io/run_progress.hpp>
#include <SushiAI/nn/model_state.hpp>
#include <SushiAI/optim/optimizer.hpp>

namespace SushiAI
{
    namespace Apps
    {
        /** @brief Returns what the header prints for where the model state comes from. */
        [[nodiscard]] std::string describe_start(const Config::TrainSpec& spec);

        /**
         * @brief Reports whether the run draws weights a head's bias priors still have to start:
         *        a new run without "weights", or one with "fresh_weights".
         */
        [[nodiscard]] bool draws_new_weights(const Config::TrainSpec& spec) noexcept;

        /**
         * @brief Loads the model state and, on a resume, the run state; "initialization" draws
         *        what no file supplies, "fresh_weights" and absent adapter entries included.
         * @param start Takes the seed of @p spec and, on a resume, where the saved run stood.
         * @param keepers What a resume restores beside the optimizer's state.
         * @return Incompatible for another seed, or the failure of the section or of a load.
         * @pre Config::check_start(spec) has returned success.
         */
        [[nodiscard]] Status start_state(const Config::TrainSpec& spec, ExecutionBackend& backend,
                                         NN::ModelState& state, Optim::Optimizer& optimizer,
                                         IO::RunProgress* start = nullptr,
                                         IO::RunStateKeepers keepers = {});

    } // namespace Apps
} // namespace SushiAI
