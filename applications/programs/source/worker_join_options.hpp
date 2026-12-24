/**************************************************************************/
/* worker_join_options.hpp                                                */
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
 * @file worker_join_options.hpp
 * @brief Declares worker_join_options(), the flags of a worker completed by its cluster section.
 * @author Mustafa Garip
 */

#pragma once

#include <SushiRuntime/distributed/worker_main.hpp>
#include <SushiAI/distribution/cluster_section.hpp>

namespace SushiAI
{
    namespace Apps
    {
        /**
         * @brief Returns @p flags with the secret file of @p section when they name none.
         *
         * The master and every worker read one training file, so one key names the secret of
         * both; "--secret-file" and SR_CLUSTER_SECRET_FILE name another path on one machine.
         */
        [[nodiscard]] SushiRuntime::Distributed::WorkerOptions worker_join_options(
            SushiRuntime::Distributed::WorkerOptions flags,
            const Distribution::ClusterSection& section);

    } // namespace Apps
} // namespace SushiAI
