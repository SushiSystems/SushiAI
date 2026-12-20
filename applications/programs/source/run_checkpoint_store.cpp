/**************************************************************************/
/* run_checkpoint_store.cpp                                               */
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
 * @file run_checkpoint_store.cpp
 * @brief Writes and removes the checkpoints a checkpoint policy decides on.
 * @author Mustafa Garip
 * @see applications/programs/README.md, "The life of a run".
 */

#include "run_checkpoint_store.hpp"

#include <system_error>

#include <SushiLog/text/text_format.hpp>

#include <SushiAI/failure/check.hpp>
#include <SushiAI/io/run_checkpoint.hpp>
#include <SushiAI/profile/profile.hpp>
#include <SushiAI/seam/seam.hpp>

#include "training_run.hpp"

namespace SushiAI
{
    namespace Apps
    {
        void RunCheckpointStore::bind(const PreparedRun& run) noexcept
        {
            run_ = &run;
        }

        void RunCheckpointStore::set_progress(const IO::RunProgress& progress) noexcept
        {
            progress_ = progress;
        }

        Status RunCheckpointStore::save(const std::filesystem::path& path) noexcept
        {
            SA_FATAL_IF(run_ == nullptr, "A checkpoint store was asked to save before bind()");
            SA_ZONE("io", "checkpoint");

            return Detail::guard(Detail::SeamPhase::Allocate, [&]() -> Status
            {
                std::error_code failed;
                const std::filesystem::path folder = path.parent_path();
                if (!folder.empty())
                    std::filesystem::create_directories(folder, failed);

                SA_FAIL_IF(static_cast<bool>(failed), StatusCode::InvalidFile,
                           "could not create the folder '{}' of a checkpoint: {}",
                           folder.generic_string(), failed.message());

                return IO::save_run_checkpoint(path, run_->state, run_->optimizer, progress_,
                                               run_->keepers);
            });
        }

        Status RunCheckpointStore::remove(const std::filesystem::path& path) noexcept
        {
            return Detail::guard(Detail::SeamPhase::Allocate, [&]() -> Status
            {
                std::error_code failed;
                std::filesystem::remove(path, failed);
                SA_FAIL_IF(static_cast<bool>(failed), StatusCode::InvalidFile,
                           "could not remove the checkpoint '{}': {}", path.generic_string(),
                           failed.message());

                return Status();
            });
        }
    } // namespace Apps
} // namespace SushiAI
