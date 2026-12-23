/**************************************************************************/
/* training_audit.hpp                                                     */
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
 * @file training_audit.hpp
 * @brief Declares the audit of a training file's data that `sushiai audit` prints.
 * @author Mustafa Garip
 * @see applications/programs/README.md
 */

#pragma once

#include <cstddef>
#include <iosfwd>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <SushiAI/config/train_config.hpp>
#include <SushiAI/data/dataset_audit.hpp>
#include <SushiAI/execution/execution_backend.hpp>
#include <SushiAI/failure/result.hpp>

namespace SushiAI
{
    namespace Apps
    {
        /** @brief Holds what the audit of one split of a training file found. */
        struct SplitAudit
        {
            std::string name;                     /**< "data" or "validation". */
            std::size_t files = 0;                /**< The sample files that could be read. */
            std::vector<Data::AuditFault> faults; /**< What its files, or its reader, broke. */
            std::optional<Data::DatasetAudit> values; /**< Absent when it could not be built. */
        };

        /** @brief Holds what the audit of a training file found. */
        struct TrainingAudit
        {
            std::vector<SplitAudit> splits;       /**< The training split, then validation. */
            std::vector<Data::AuditFault> shared; /**< Files both splits hold. */
        };

        /**
         * @brief Audits the data of @p spec: the files of every split, the values of every batch
         *        and the files two splits share.
         *
         * A split that cannot be read is a fault of the report, not a failure of the call.
         * @param origin What names the file in a message.
         * @return The report, or the failure of the model file or of the registries.
         */
        [[nodiscard]] Result<TrainingAudit> audit_training_file(std::string_view origin,
                                                                const Config::TrainSpec& spec,
                                                                ExecutionBackend& backend);

        /** @brief Returns how many faults the report holds. */
        [[nodiscard]] std::size_t count_faults(const TrainingAudit& audit) noexcept;

        /** @brief Writes the report, at most twenty faults of one kind in one list. */
        void print_training_audit(std::ostream& out, std::string_view origin,
                                  const TrainingAudit& audit);
    } // namespace Apps
} // namespace SushiAI
