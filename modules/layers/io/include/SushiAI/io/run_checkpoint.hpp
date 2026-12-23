/**************************************************************************/
/* run_checkpoint.hpp                                                     */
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
 * @file run_checkpoint.hpp
 * @brief Declares checkpoint save and load over a model state and an optimizer's run state.
 * @author Mustafa Garip
 */

#pragma once

#include <filesystem>

#include <SushiRuntime/core/span.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/io/run_progress.hpp>
#include <SushiAI/nn/model_state.hpp>
#include <SushiAI/optim/optimizer.hpp>
#include <SushiAI/optim/run_state_keeper.hpp>

namespace SushiAI
{
    namespace IO
    {
        /** @brief Lists the objects whose state a run checkpoint holds beside the optimizer's. */
        using RunStateKeepers = SushiRuntime::span<Optim::RunStateKeeper* const>;

        /**
         * @brief Writes a model state and, in the run-state section, what @p optimizer keeps.
         * @param optimizer Its type names the section; its scalars and tensors fill it.
         * @param progress Fills the four closing records; the default is a run at its start.
         * @param keepers Each appends its scalars and tensors behind the optimizer's.
         * @pre The tasks that wrote @p state, @p optimizer and @p keepers have run.
         * @return Success, or InvalidFile when the file cannot be written.
         */
        [[nodiscard]] Status save_run_checkpoint(const std::filesystem::path& path,
                                                 NN::ModelState& state,
                                                 Optim::Optimizer& optimizer,
                                                 const RunProgress& progress = RunProgress(),
                                                 RunStateKeepers keepers = {}) noexcept;

        /**
         * @brief Reads the position a run checkpoint stands at, loading no tensor.
         * @return The seed, the step run count, the epoch and the batch; FileNotFound,
         *         InvalidFile, or Incompatible for a file with no run state.
         */
        [[nodiscard]] Result<RunProgress> read_run_progress(
            const std::filesystem::path& path) noexcept;

        /**
         * @brief Loads a model state and an optimizer's run state, both strictly both ways.
         * @param optimizer Every scalar and tensor of its run_state() must be supplied once.
         * @param progress Takes the four progress records; a failed load leaves it as it was.
         * @param keepers Every scalar and tensor each appends must be supplied once as well.
         * @return Incompatible for no run state, another optimizer type, or a record that is
         *         missing, surplus, repeated or of another type or shape; see README.md.
         */
        [[nodiscard]] Status load_run_checkpoint(const std::filesystem::path& path,
                                                 NN::ModelState& state,
                                                 Optim::Optimizer& optimizer,
                                                 RunProgress* progress = nullptr,
                                                 RunStateKeepers keepers = {}) noexcept;

    } // namespace IO
} // namespace SushiAI
