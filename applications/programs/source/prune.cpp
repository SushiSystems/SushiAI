/**************************************************************************/
/* prune.cpp                                                              */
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
 * @file prune.cpp
 * @brief Runs `sushiai prune`, which drops channels from a model and writes the smaller one.
 * @author Mustafa Garip
 */

#include <cstdlib>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

#include <SushiAI/config/train_config.hpp>
#include <SushiAI/execution/execution.hpp>
#include <SushiAI/execution/host_execution_backend.hpp>
#include <SushiAI/execution/runtime_execution_backend.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiLog/text/text_format.hpp>
#include <SushiRuntime/core/span.hpp>

#include "cluster_training.hpp"
#include "pruning_run.hpp"
#include "registries.hpp"
#include "replay_setting.hpp"

namespace sb = SushiBLAS;
namespace sr = SushiRuntime;

namespace
{
    namespace sa = SushiAI;

    /** @brief Holds the text `--help` prints. */
    constexpr std::string_view K_USAGE =
        "sushiai prune - drop the lowest ranked channels of a model and write the smaller one.\n"
        "\n"
        "Usage: sushiai prune <model.json> <weights.sushi> --sparsity <share> --output <dir>\n"
        "                     [--training <train.json>] [--batches <n>]\n"
        "                     [--stage <k> --stages <n>] [--force]\n"
        "\n"
        "  --sparsity  the share of each chain's channels dropped, in (0, 1)\n"
        "  --output    the folder that receives model.json and weights.sushi\n"
        "  --training  ranks channels by |w dL/dw| over this file's data instead of |w|\n"
        "  --batches   the batches that ranking reads; 8\n"
        "  --stage     this run's stage of a cubic schedule of --stages stages\n"
        "  --force     replace files that are already there\n"
        "\n"
        "Only a linear or conv2d row whose outputs one linear or conv2d row reads, through\n"
        "channel keeping rows, is narrowed. Train the written model with a 'teacher' that\n"
        "names the original model to recover its accuracy.\n";

    /** @brief Prunes on the runtime the ranking's training file asks for, or on the host. */
    [[nodiscard]] sa::Result<sa::Apps::PruneReport> prune_on_its_backend(
        const sa::Apps::PruneRequest& request, const sa::Apps::Registries& registries)
    {
        // A magnitude ranking reads weights alone, so it builds no runtime.
        if (request.training.empty())
        {
            sa::HostExecutionBackend backend;
            return sa::Apps::prune_model(request, registries, backend);
        }

        SA_TRY_ASSIGN(const sa::Config::TrainSpec spec,
                      sa::Config::load_train(request.training));
        SA_TRY_ASSIGN(const sr::RuntimeConfig runtime_config,
                      sa::Apps::training_runtime_config(spec));
        SA_TRY_ASSIGN(sr::Runtime runtime, sa::Detail::create_runtime(runtime_config));
        sb::Engine engine(runtime);
        sa::RuntimeExecutionBackend backend(runtime, engine,
                                            sa::Apps::step_submission_of(spec));
        return sa::Apps::prune_model(request, registries, backend);
    }

    /**
     * @brief Prunes the model the arguments name and prints what each chain keeps.
     * @return Success, or the first failure of the command line or of the pruning.
     */
    [[nodiscard]] sa::Status run(int argc, char** argv)
    {
        if (argc == 2 && (std::string(argv[1]) == "-h" || std::string(argv[1]) == "--help"))
        {
            std::cout << K_USAGE;
            return sa::Status();
        }

        const std::vector<std::string_view> words(argv + 1, argv + argc);
        SA_TRY_ASSIGN(const sa::Apps::PruneRequest request,
                      sa::Apps::read_prune_request(
                          sr::span<const std::string_view>(words.data(), words.size())));
        SA_TRY_ASSIGN(const sa::Apps::Registries registries, sa::Apps::compose_registries());

        // The engine throws when it cannot be allocated; the guard returns that as a status.
        return sa::Detail::guard(sa::Detail::SeamPhase::Allocate, [&]() -> sa::Status
        {
            SA_TRY_ASSIGN(const sa::Apps::PruneReport report,
                          prune_on_its_backend(request, registries));

            std::cout << "sushiai prune\n"
                      << "----------------------------------------------------------------\n";
            for (const sa::Apps::PrunedRow& row : report.rows)
                std::cout << SushiLog::format_text("row {:<4} : {} of {} channels\n", row.row,
                                                   row.after, row.before);

            std::cout << SushiLog::format_text("\nwrote {}\nwrote {}\n",
                                               report.model.string(),
                                               report.weights.string());
            return sa::Status();
        });
    }
} // namespace

/** @brief Runs the pruning and returns its exit code. */
int main(int argc, char** argv)
{
    const sa::Status status = run(argc, argv);
    if (status.is_ok())
        return EXIT_SUCCESS;

    std::cerr << "sushiai prune failed: " << status.message() << "\n"
              << "  kind: " << sa::status_code_name(status.code()) << "\n";
    return EXIT_FAILURE;
}
