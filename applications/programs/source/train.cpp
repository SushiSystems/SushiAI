/**************************************************************************/
/* train.cpp                                                              */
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
 * @file train.cpp
 * @brief Runs `sushiai train`: trains the model a JSON configuration describes, by registry lookup.
 * @author Mustafa Garip
 * @see applications/programs/README.md, "train.cpp".
 */

#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>
#include <SushiAI/config/train_config.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/execution/execution.hpp>
#include <SushiAI/execution/runtime_execution_backend.hpp>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiRuntime/core/span.hpp>
#include "cluster_training.hpp"
#include "profile_arguments.hpp"
#include "profile_session.hpp"
#include "signal_stop_request.hpp"
#include "training_program.hpp"

namespace sa = SushiAI;
namespace sb = SushiBLAS;

namespace
{
    /** @brief Holds the text `--help` prints. */
    constexpr std::string_view K_USAGE =
        "sushiai train - train a model described by a JSON configuration.\n"
        "\n"
        "Usage: sushiai train <train.json> [--profile <profile.json>]\n"
        "\n"
        "  train.json names the architecture file, the objective, the data, the\n"
        "  optimizer, the epoch count, the seed, the weights to start from or the\n"
        "  checkpoint to resume, and where to write the checkpoint. The model, weights,\n"
        "  resume and checkpoint paths resolve against its own directory.\n"
        "\n"
        "  --profile starts a SushiProfiler session from profile.json for the run and\n"
        "  writes the record that file names, whether the run succeeds or not.\n"
        "\n"
        "  A file with a 'cluster' section makes this program the master: it trains over\n"
        "  the replicas the section names, each served by `sushiai_worker` on its machine.\n"
        "  A build without `sa build --distributed` refuses such a file.\n"
        "\n"
        "  \"work_sharing\": \"time\" or \"energy\" lets the runtime cut each operation\n"
        "  that states a split into parts on several devices, sized for the shortest\n"
        "  step or the least energy; \"off\", the default, runs every operation whole.\n"
        "\n"
        "  \"save_on_signal\": true ends the run behind the update it is in when the\n"
        "  process is interrupted or terminated, writes the checkpoint where the run\n"
        "  stood and exits with 130; a second signal ends the process at once.\n";

    /** @brief Holds the exit code of a run a signal ended, 128 + SIGINT as a shell reports it. */
    constexpr int K_INTERRUPTED_EXIT = 130;

    /**
     * @brief Trains the model the configuration at `argv[1]` describes.
     * @return The exit code of a run that trained, K_INTERRUPTED_EXIT for one a signal
     *         ended; or the first failure a step of the run returned.
     */
    [[nodiscard]] sa::Result<int> run(int argc, char** argv)
    {
        SA_TRY_ASSIGN(const sa::Apps::ProfileArguments arguments,
                      sa::Apps::read_profile_arguments(
                          SushiRuntime::span<const char* const>(argv + 1, argc - 1)));
        if (arguments.positional.size() == 1
            && (arguments.positional[0] == "-h" || arguments.positional[0] == "--help"))
        {
            std::cout << K_USAGE;
            return EXIT_SUCCESS;
        }

        SA_FAIL_IF(arguments.positional.size() != 1, sa::StatusCode::InvalidDescription,
                   "usage: sushiai train <train.json> [--profile <profile.json>]");
        const std::string& spec_path = arguments.positional[0];

        SA_TRY_ASSIGN(const sa::Config::TrainSpec spec, sa::Config::load_train(spec_path));

        SA_TRY_ASSIGN(const sr::RuntimeConfig runtime_config,
                      sa::Apps::training_runtime_config(spec));
        SA_TRY_ASSIGN(sr::Runtime runtime, sa::Detail::create_runtime(runtime_config));
        sb::Engine engine(runtime);
        sa::RuntimeExecutionBackend backend(runtime, engine);

        // The session opens after the engine and closes before it, so both outlive it.
        std::unique_ptr<sa::Apps::ProfileSession> profile;
        if (arguments.config)
        {
            SA_TRY_ASSIGN(profile, sa::Apps::ProfileSession::open(*arguments.config, runtime));
        }

        // The request holds the two signals until the run has written its checkpoint.
        std::unique_ptr<sa::Apps::SignalStopRequest> stop;
        if (spec.save_on_signal)
        {
            SA_TRY_ASSIGN(stop, sa::Apps::SignalStopRequest::make());
        }

        const sa::Result<sa::Apps::TrainingOutcome> trained =
            sa::Apps::run_training_file(spec_path, spec, backend, stop.get());
        SA_TRY(sa::Apps::end_profiled_run(profile, trained.status()));
        return trained.value().summary.interrupted ? K_INTERRUPTED_EXIT : EXIT_SUCCESS;
    }
} // namespace

int main(int argc, char** argv)
{
    const sa::Result<int> code = run(argc, argv);
    if (code.has_value())
        return code.value();

    const sa::Status status = code.status();
    std::cerr << "sushiai train failed: " << status.message() << "\n"
              << "  kind: " << sa::status_code_name(status.code()) << "\n";
    return EXIT_FAILURE;
}
