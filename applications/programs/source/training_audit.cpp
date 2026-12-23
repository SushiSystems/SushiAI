/**************************************************************************/
/* training_audit.cpp                                                     */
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
 * @file training_audit.cpp
 * @brief Audits the data a training file names and writes the report.
 * @author Mustafa Garip
 * @see applications/programs/README.md
 */

#include "training_audit.hpp"

#include <algorithm>
#include <map>
#include <memory>
#include <ostream>
#include <utility>

#include <SushiLog/text/text_format.hpp>
#include <SushiLog/text/value_text.hpp>

#include <SushiAI/config/data_adapt.hpp>
#include <SushiAI/config/model_config.hpp>
#include <SushiAI/config/value.hpp>
#include <SushiAI/data/dataset.hpp>
#include <SushiAI/data/dataset_audit.hpp>
#include <SushiAI/data/dataset_registry.hpp>

#include "registries.hpp"

namespace SushiAI
{
    namespace Apps
    {
        namespace
        {
            /** @brief Holds how many faults of one kind a list prints. */
            constexpr std::size_t K_PRINTED_PER_KIND = 20;

            /** @brief Holds how many classes or channels a line lists one by one. */
            constexpr std::size_t K_LISTED_VALUES = 20;

            /** @brief Holds what the audit of every split of one file is made with. */
            struct SplitSources
            {
                const Registries& registries;   /**< The dataset rows. */
                const Config::ModelSpec& model; /**< The model the data is fitted to. */
                std::string model_name;         /**< What names the model file in a message. */
                SushiBLAS::Engine& engine;      /**< What the batches are allocated on. */
            };

            /** @brief Records that a split could not be read, with the reader's own words. */
            void add_unreadable(SplitAudit& split, const Status& status)
            {
                split.faults.push_back({Data::AuditFaultKind::UnreadableSplit, split.name,
                                        std::string(status.message())});
            }

            /**
             * @brief Adds to @p split and @p digests what the files of a dataset hold, and
             *        those of every dataset it is built of.
             *
             * A section that cannot be looked at adds an unreadable fault; the rest are read.
             * @return Whether every section was read.
             */
            [[nodiscard]] bool audit_files(const Data::DatasetRegistry& datasets,
                                           std::string_view type, const Config::Value& block,
                                           std::string_view context, SplitAudit& split,
                                           std::vector<Data::FileDigest>& digests)
            {
                const auto row = Data::find_dataset_row(datasets, type);
                if (!row.has_value())
                {
                    add_unreadable(split, row.status());
                    return false;
                }

                if (row.value()->list_sources != nullptr)
                {
                    const auto sections = row.value()->list_sources(block, context);
                    if (!sections.has_value())
                    {
                        add_unreadable(split, sections.status());
                        return false;
                    }

                    bool is_read = true;
                    for (const Data::DatasetSource& section : sections.value())
                        is_read = audit_files(datasets, section.type, section.section,
                                              section.context, split, digests) &&
                                  is_read;
                    return is_read;
                }
                if (row.value()->audit_files == nullptr)
                    return true;

                const Result<Data::FileAudit> read = row.value()->audit_files(block, context);
                if (!read.has_value())
                {
                    add_unreadable(split, read.status());
                    return false;
                }

                const Data::FileAudit& found = read.value();
                split.files += found.files.size();
                split.faults.insert(split.faults.end(), found.faults.begin(), found.faults.end());
                digests.insert(digests.end(), found.files.begin(), found.files.end());
                return true;
            }

            /**
             * @brief Audits one split: its files when its dataset row audits files, then the
             *        values of its batches.
             * @param digests Takes the digest of every sample file of the split.
             */
            [[nodiscard]] Result<SplitAudit> audit_split(const SplitSources& sources,
                                                         const Config::DataSpec& data,
                                                         std::string name,
                                                         std::string_view context,
                                                         std::vector<Data::FileDigest>& digests)
            {
                SplitAudit split;
                split.name = std::move(name);

                SA_TRY_ASSIGN(const Config::Value block,
                              Config::adapt_data_to_model(data.attributes, sources.model,
                                                          sources.model_name));
                SA_TRY(Data::find_dataset_row(sources.registries.datasets, data.type).status());

                if (!audit_files(sources.registries.datasets, data.type, block, context, split,
                                 digests))
                    return split;

                Result<std::unique_ptr<Data::Dataset>> dataset = Data::make_dataset(
                    sources.registries.datasets, sources.engine, data.type, block, context);
                if (!dataset.has_value())
                {
                    add_unreadable(split, dataset.status());
                    return split;
                }
                SA_TRY_ASSIGN(Data::DatasetAudit values, Data::audit_dataset(*dataset.value()));
                split.values = std::move(values);
                return split;
            }

            /** @brief Writes one line a fault, and how many of a kind were left unwritten. */
            void print_faults(std::ostream& out, const std::vector<Data::AuditFault>& faults)
            {
                std::map<Data::AuditFaultKind, std::size_t> seen;
                for (const Data::AuditFault& fault : faults)
                {
                    if (++seen[fault.kind] <= K_PRINTED_PER_KIND)
                        out << SushiLog::format_text(
                            "  fault      : {}: {}: {}\n",
                            Data::describe_fault_kind(fault.kind), fault.subject, fault.detail);
                }

                for (const auto& kind : seen)
                {
                    if (kind.second > K_PRINTED_PER_KIND)
                        out << SushiLog::format_text(
                            "  fault      : {}: {} more\n",
                            Data::describe_fault_kind(kind.first),
                            kind.second - K_PRINTED_PER_KIND);
                }
            }

            /** @brief Writes the count of every class, and the two extremes of a long list. */
            void print_classes(std::ostream& out, const Data::ClassCounts& held)
            {
                if (held.counts.empty())
                    return;

                // A JSON list, so it can be pasted into the "class_counts" of an objective.
                out << SushiLog::format_text("  classes    : '{}': [", held.role);
                for (std::size_t index = 0; index < held.counts.size(); ++index)
                    out << (index == 0 ? "" : ", ") << held.counts[index];
                out << "]\n";

                if (held.counts.size() <= K_LISTED_VALUES)
                    return;

                const auto range = std::minmax_element(held.counts.begin(), held.counts.end());
                out << SushiLog::format_text(
                    "  classes    : {} classes; class {} has the fewest, {}, and class {} the "
                    "most, {}\n",
                    held.counts.size(), range.first - held.counts.begin(), *range.first,
                    range.second - held.counts.begin(), *range.second);
            }

            /** @brief Writes one value a channel, or nothing for more channels than a line. */
            void print_channels(std::ostream& out, std::string_view label,
                                const std::vector<double>& values)
            {
                if (values.empty() || values.size() > K_LISTED_VALUES)
                    return;

                out << SushiLog::format_text("  {}:", label);
                for (const double value : values)
                    out << SushiLog::format_text(" {}", SushiLog::fixed(value, 4));
                out << '\n';
            }

            /** @brief Writes what one split holds and what is wrong with it. */
            void print_split(std::ostream& out, const SplitAudit& split)
            {
                out << SushiLog::format_text("\nsplit      : '{}'", split.name);
                if (split.files > 0)
                    out << SushiLog::format_text(", {} files", split.files);
                if (split.values)
                    out << SushiLog::format_text(", {} samples in full batches",
                                                 split.values->samples);
                out << '\n';

                print_faults(out, split.faults);
                if (!split.values)
                    return;

                for (const Data::ClassCounts& held : split.values->classes)
                    print_classes(out, held);
                print_channels(out, "mean       ", split.values->channel_mean);
                print_channels(out, "deviation  ", split.values->channel_deviation);
                print_faults(out, split.values->faults);
            }
        } // namespace

        Result<TrainingAudit> audit_training_file(std::string_view origin,
                                                  const Config::TrainSpec& spec,
                                                  ExecutionBackend& backend)
        {
            SA_TRY_ASSIGN(const Config::ModelSpec model_spec,
                          Config::load_model(spec.model_path));
            SA_TRY_ASSIGN(const Registries registries, compose_registries());

            const SplitSources sources{registries, model_spec, spec.model_path.string(),
                                       backend.engine()};
            const std::string named = "'" + std::string(origin) + "': ";

            TrainingAudit audit;
            std::vector<Data::FileDigest> trained;
            SA_TRY_ASSIGN(SplitAudit training,
                          audit_split(sources, spec.data, "data", named + "the data block",
                                      trained));
            audit.splits.push_back(std::move(training));

            if (!spec.validation)
                return audit;

            std::vector<Data::FileDigest> held_out;
            SA_TRY_ASSIGN(SplitAudit validation,
                          audit_split(sources, spec.validation->data, "validation",
                                      named + "the data block of 'validation'", held_out));
            audit.splits.push_back(std::move(validation));

            SA_TRY_ASSIGN(audit.shared, Data::find_shared_files(trained, held_out));
            return audit;
        }

        std::size_t count_faults(const TrainingAudit& audit) noexcept
        {
            std::size_t faults = audit.shared.size();
            for (const SplitAudit& split : audit.splits)
            {
                faults += split.faults.size();
                if (split.values)
                    faults += split.values->faults.size();
            }
            return faults;
        }

        void print_training_audit(std::ostream& out, std::string_view origin,
                                  const TrainingAudit& audit)
        {
            out << "sushiai audit\n"
                << "----------------------------------------------------------------\n"
                << SushiLog::format_text("file       : {}\n", origin);

            for (const SplitAudit& split : audit.splits)
                print_split(out, split);

            if (!audit.shared.empty())
            {
                out << "\nbetween the splits:\n";
                print_faults(out, audit.shared);
            }

            out << SushiLog::format_text("\nfaults     : {}\n", count_faults(audit));
        }
    } // namespace Apps
} // namespace SushiAI
