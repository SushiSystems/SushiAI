/**************************************************************************/
/* training_inspection.cpp                                                */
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
 * @file training_inspection.cpp
 * @brief Prepares the run of a training file without running it and prints what it built.
 * @author Mustafa Garip
 * @see applications/programs/README.md
 */

#include "training_inspection.hpp"

#include <memory>
#include <ostream>
#include <utility>

#include <SushiLog/text/text_format.hpp>
#include <SushiLog/text/value_text.hpp>

#include <SushiAI/config/model_config.hpp>
#include <SushiAI/config/value.hpp>
#include <SushiAI/data/dataset.hpp>
#include <SushiAI/graph/fusion.hpp>
#include <SushiAI/graph/ir.hpp>
#include <SushiAI/graph/memory_plan.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/nn/model_state.hpp>
#include <SushiAI/train/objective.hpp>
#include <SushiAI/train/objective_context.hpp>

#include "byte_text.hpp"
#include "footprint_remedies.hpp"
#include "graph_controls.hpp"
#include "registries.hpp"
#include "run_preparation.hpp"
#include "training_run.hpp"
#include "training_setup.hpp"

namespace SushiAI
{
    namespace Apps
    {
        namespace
        {
            /** @brief Holds the width of the label of a memory line. */
            constexpr int K_MEMORY_LABEL_WIDTH = 18;

            /** @brief Returns one line of the memory table. */
            [[nodiscard]] std::string memory_line(std::string_view label, std::uint64_t bytes)
            {
                return SushiLog::format_text(
                    "  {}{}\n", SushiLog::left(label, K_MEMORY_LABEL_WIDTH), byte_text(bytes));
            }

            /** @brief Writes what the fusion pass did to the graph and what it refused. */
            void print_fusion(std::ostream& out, const TrainingInspection& inspection)
            {
                if (!inspection.fusion_enabled)
                {
                    out << SushiLog::format_text("graph      : {} nodes; fusion is off\n",
                                                 inspection.nodes_after);
                    return;
                }

                out << SushiLog::format_text("graph      : {} nodes, {} behind fusion\n",
                                             inspection.nodes_before, inspection.nodes_after);
                for (const FusedCount& fused : inspection.fused)
                    out << SushiLog::format_text("fused      : {} x {}\n", fused.count, fused.form);
                for (const DeclineCount& declined : inspection.declined)
                {
                    out << SushiLog::format_text("declined   : {} x {}: {}\n", declined.count,
                                                 declined.subject,
                                                 Graph::fusion_decline_reason(declined.reason));
                }
            }

            /** @brief Writes the bytes of the run, one line a holder, and their total. */
            void print_memory(std::ostream& out, const TrainingInspection& inspection)
            {
                const RunFootprint& footprint = inspection.footprint;
                out << "\nmemory of the run:\n"
                    << memory_line("parameters", footprint.parameters)
                    << memory_line("buffers", footprint.buffers)
                    << memory_line("gradients", footprint.gradients)
                    << memory_line("optimizer state", footprint.optimizer_state)
                    << memory_line("kept run state", footprint.kept_state);

                for (const Graph::Arena& arena : footprint.arenas)
                {
                    out << SushiLog::format_text(
                        "  {}{} in {} buffers, {} one by one\n",
                        SushiLog::left(SushiLog::format_text("arena {}",
                                                             Graph::lifetime_name(arena.lifetime)),
                                       K_MEMORY_LABEL_WIDTH),
                        byte_text(arena.bytes), arena.buffers, byte_text(arena.unpacked_bytes));
                }

                out << memory_line("total", total_bytes(footprint));
                if (!inspection.size_note.empty())
                    out << SushiLog::format_text("  {}\n", inspection.size_note);
                if (!inspection.reuse_note.empty())
                    out << SushiLog::format_text("  the arenas overlap no buffer: {}\n",
                                                 inspection.reuse_note);
            }

            /** @brief Writes how the run stands to @p budget and, when over it, the remedies. */
            void print_budget(std::ostream& out, const Config::TrainSpec& spec,
                              const RunFootprint& footprint, std::uint64_t budget)
            {
                const std::uint64_t total = total_bytes(footprint);
                if (total <= budget)
                {
                    out << SushiLog::format_text("\nbudget     : {}; the run holds {} less\n",
                                                 byte_text(budget), byte_text(budget - total));
                    return;
                }

                out << SushiLog::format_text("\nbudget     : {}; the run holds {} more\n",
                                             byte_text(budget), byte_text(total - budget));
                for (const std::string& remedy : suggest_remedies(footprint, spec))
                    out << SushiLog::format_text("  - {}\n", remedy);
            }
        } // namespace

        Config::TrainSpec inspected_spec(const Config::TrainSpec& spec)
        {
            Config::TrainSpec quiet = spec;
            quiet.metric_sinks = Config::Value();
            quiet.weights.clear();
            quiet.resume.clear();
            return quiet;
        }

        Status check_inspected_file(std::string_view origin, const Config::TrainSpec& spec)
        {
            SA_FAIL_IF(!spec.cluster.is_null(), StatusCode::Unsupported,
                       "'{}' has a 'cluster' section, and a dry run measures one machine; "
                       "inspect the file without the section",
                       origin);
            return Config::check_start(spec, origin);
        }

        Result<TrainingInspection> inspect_training_file(std::string_view origin,
                                                         const Config::TrainSpec& spec,
                                                         ExecutionBackend& backend)
        {
            SA_TRY(check_inspected_file(origin, spec));
            SA_TRY_ASSIGN(const Config::ModelSpec model_spec,
                          Config::load_model(spec.model_path));
            SA_TRY_ASSIGN(const Registries registries, compose_registries());

            const Config::TrainSpec quiet = inspected_spec(spec);
            SA_TRY_ASSIGN(const std::unique_ptr<RunBuild> build,
                          prepare_run(registries, origin, quiet, model_spec, backend,
                                      SetupScope::Step));
            PreparedRun& run = build->prepared();

            TrainingInspection inspection;
            inspection.model = total_state(run.state.entries());
            SA_TRY_ASSIGN(inspection.footprint, measure_footprint(*build));
            inspection.outputs = run.given.outputs;
            inspection.objective = std::string(run.objective.name());
            inspection.data = SushiLog::format_text("{} ({} x {})", run.dataset.name(),
                                                    run.dataset.batch_count(),
                                                    run.dataset.batch_size());
            inspection.precision = build->setup().controls().describe();
            inspection.average = build->average_description();

            const Graph::FusionReport& fusion = run.built.fusion;
            inspection.fusion_enabled = fusion.enabled();
            inspection.nodes_before = fusion.nodes_before();
            inspection.nodes_after = fusion.nodes_after();
            inspection.fused = count_fused(fusion.fused());
            inspection.declined = count_declines(fusion.declined());

            if (run.pool.has_plan() && !run.pool.arenas().plan().reuse_enabled())
                inspection.reuse_note = std::string(run.pool.arenas().plan().reuse_note());

            if (!spec.multi_scale.is_null())
            {
                inspection.size_note = "'multi_scale' trains other sizes too; the figures are "
                                       "those of the data's size";
            }

            return std::move(inspection);
        }

        void print_training_inspection(std::ostream& out, std::string_view origin,
                                       const Config::TrainSpec& spec,
                                       const TrainingInspection& inspection,
                                       std::optional<std::uint64_t> budget)
        {
            out << "sushiai inspect\n"
                << "----------------------------------------------------------------\n"
                << SushiLog::format_text("Config     : {}\n", origin)
                << SushiLog::format_text("Model      : {}\n", spec.model_path.string())
                << SushiLog::format_text("Objective  : {}\n", inspection.objective)
                << SushiLog::format_text("Data       : {}\n", inspection.data)
                << SushiLog::format_text("Optimizer  : {}\n", spec.optimizer_type)
                << SushiLog::format_text("Precision  : {}\n", inspection.precision)
                << SushiLog::format_text("Average    : {}\n\n", inspection.average);

            print_model_inspection(out, inspection.model);

            out << "\n";
            for (const Train::OutputShape& output : inspection.outputs)
                out << SushiLog::format_text("output     : {} {}\n", output.name,
                                             output.shape.to_string());

            print_fusion(out, inspection);
            print_memory(out, inspection);
            if (budget.has_value())
                print_budget(out, spec, inspection.footprint, *budget);
        }
    } // namespace Apps
} // namespace SushiAI
