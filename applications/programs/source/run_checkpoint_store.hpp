/**************************************************************************/
/* run_checkpoint_store.hpp                                               */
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
 * @file run_checkpoint_store.hpp
 * @brief Declares the store that writes the checkpoints a checkpoint policy decides on.
 * @author Mustafa Garip
 * @see applications/programs/README.md, "The life of a run".
 */

#pragma once

#include <filesystem>

#include <SushiAI/failure/status.hpp>
#include <SushiAI/io/run_progress.hpp>
#include <SushiAI/train/checkpoint_policy.hpp>

namespace SushiAI
{
    namespace Apps
    {
        struct PreparedRun;

        /**
         * @class RunCheckpointStore
         * @brief Writes the state, the optimizer and the keepers of a run as a run checkpoint
         *        at the progress it was last given, and removes a file it wrote.
         */
        class RunCheckpointStore final : public Train::CheckpointStore
        {
            public:
                /** @brief Binds the run whose checkpoints are written; it outlives the store. */
                void bind(const PreparedRun& run) noexcept;

                /** @brief Sets where the run stands, which the next file records. */
                void set_progress(const IO::RunProgress& progress) noexcept;

                /**
                 * @brief Writes the run to @p path, creating the folders above it.
                 * @pre bind() was called and the tasks that wrote the run's state have run.
                 * @return Success, or InvalidFile when a folder or the file cannot be written.
                 */
                [[nodiscard]] Status save(const std::filesystem::path& path) noexcept override;

                /** @brief Removes @p path; InvalidFile when a file that exists stays. */
                [[nodiscard]] Status remove(const std::filesystem::path& path) noexcept override;

            private:
                /** @brief Holds the run whose checkpoints are written; not owned. */
                const PreparedRun* run_ = nullptr;

                /** @brief Holds where the run stands. */
                IO::RunProgress progress_{};
        };
    } // namespace Apps
} // namespace SushiAI
