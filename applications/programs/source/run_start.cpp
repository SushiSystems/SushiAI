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
#include <SushiAI/nn/init_policy_reader.hpp>
#include <SushiAI/profile/profile.hpp>

namespace SushiAI
{
    namespace Apps
    {
        namespace
        {
            /** @brief Reports whether @p state holds a parameter a weight adapter declared. */
            [[nodiscard]] bool holds_adapter(const NN::ModelState& state) noexcept
            {
                for (const NN::StateEntry& entry : state.entries())
                {
                    if (entry.adapter)
                        return true;
                }

                return false;
            }
        } // namespace

        std::string describe_start(const Config::TrainSpec& spec)
        {
            if (!spec.resume.empty())
                return "resumed from " + spec.resume.string();

            if (spec.weights.empty())
                return "initialised";

            std::string description = spec.weights.string();
            for (std::size_t index = 0; index < spec.fresh_weights.size(); ++index)
            {
                description.append(index == 0 ? ", initialised: " : ", ");
                description.append(spec.fresh_weights[index]);
            }
            return description;
        }

        bool draws_new_weights(const Config::TrainSpec& spec) noexcept
        {
            return spec.resume.empty()
                   && (spec.weights.empty() || !spec.fresh_weights.empty());
        }

        Status start_state(const Config::TrainSpec& spec, ExecutionBackend& backend,
                           NN::ModelState& state, Optim::Optimizer& optimizer,
                           IO::RunProgress* start, IO::RunStateKeepers keepers)
        {
            IO::RunProgress progress;
            SA_TRY_ASSIGN(progress.seed, Config::read_run_seed(spec, "the training file"));
            // Read on every start, so a wrong section is refused even when no initialiser runs.
            SA_TRY_ASSIGN(NN::InitPolicy initialisers,
                          NN::read_init_policy(spec.initialization,
                                               "the training file's 'initialization'"));
            // The run seed moves the initialiser's stream; seed 0 leaves it where it was.
            initialisers.seed ^= progress.seed;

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
                // Adapter parameters may be absent and fresh records are not read; draw first.
                if (holds_adapter(state) || !spec.fresh_weights.empty())
                    SA_TRY(NN::initialize(backend, state, initialisers));

                SA_ZONE("io", "checkpoint");
                SA_TRY(IO::load_checkpoint(spec.weights, state, spec.fresh_weights));
            }
            else
            {
                SA_TRY(NN::initialize(backend, state, initialisers));
            }

            if (start != nullptr)
                *start = progress;

            return Status();
        }

    } // namespace Apps
} // namespace SushiAI
