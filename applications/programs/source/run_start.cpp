/**************************************************************************/
/* run_start.cpp                                                          */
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
 * @file run_start.cpp
 * @brief Implements the start of a run: initialised, from weights, or resumed.
 * @author Mustafa Garip
 */

#include "run_start.hpp"

#include <SushiAI/failure/result.hpp>
#include <SushiAI/io/checkpoint.hpp>
#include <SushiAI/io/run_checkpoint.hpp>
#include <SushiAI/nn/init.hpp>
#include <SushiAI/profile/profile.hpp>

namespace SushiAI
{
    namespace Apps
    {
        std::string describe_start(const Config::TrainSpec& spec)
        {
            if (!spec.resume.empty())
                return "resumed from " + spec.resume.string();

            return spec.weights.empty() ? std::string("initialised") : spec.weights.string();
        }

        Status start_state(const Config::TrainSpec& spec, ExecutionBackend& backend,
                           NN::ModelState& state, Optim::Optimizer& optimizer,
                           IO::RunProgress* start, IO::RunStateKeepers keepers)
        {
            IO::RunProgress progress;
            SA_TRY_ASSIGN(progress.seed, Config::read_run_seed(spec, "the training file"));

            if (!spec.resume.empty())
            {
                IO::RunProgress saved;
                {
                    SA_ZONE("io", "checkpoint");
                    SA_TRY(IO::load_run_checkpoint(spec.resume, state, optimizer, &saved,
                                                   keepers));
                }
                SA_TRY(IO::check_run_seed(saved, progress.seed, spec.resume.string()));
                progress = saved;
            }
            else if (!spec.weights.empty())
            {
                // A weight file supplies every parameter and buffer, so no initialiser runs.
                SA_ZONE("io", "checkpoint");
                SA_TRY(IO::load_checkpoint(spec.weights, state));
            }
            else
            {
                SA_TRY(NN::initialize(backend, state));
            }

            if (start != nullptr)
                *start = progress;

            return Status();
        }

    } // namespace Apps
} // namespace SushiAI
