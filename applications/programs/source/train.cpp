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
#include <filesystem>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include <SushiAI/config/train_config.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/execution/execution.hpp>
#include <SushiAI/execution/runtime_execution_backend.hpp>
#include <SushiBLAS/engine/engine.hpp>
#include "cluster_training.hpp"
#include "command_line.hpp"
#include "profile_session.hpp"
#include "replay_setting.hpp"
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
        "  \"replay\": true, the default, lets the runtime record a step whose tasks all\n"
        "  allow it as one command graph of the device and launch that; false submits\n"
        "  every task at every step.\n"
        "\n"
        "  \"product_precision\": \"tensor_float32\" lets a device with float32 matrix units\n"
        "  round each factor of a product to 11 bits; \"float32\", the default, keeps every\n"
        "  bit.\n"
        "\n"
        "  \"save_on_signal\": true ends the run behind the update it is in when the\n"
        "  process is interrupted or terminated, writes the checkpoint where the run\n"
        "  stood and exits with 130; a second signal ends the process at once.\n";

    /** @brief Holds the usage line a refused command line quotes. */
    constexpr std::string_view K_USAGE_LINE =
        "usage: sushiai train <train.json> [--profile <profile.json>]";

    /** @brief Lists the flags of `sushiai train`. */
    constexpr sa::Apps::FlagRule K_FLAGS[] = {
        {sa::Apps::K_PROFILE_FLAG, {}, "path of a profile configuration"},
    };

    /** @brief Holds the files of one training command line. */
    struct TrainCommand
    {
        std::vector<std::string> files;               /**< The training file, alone. */
        std::optional<std::filesystem::path> profile; /**< The value of --profile. */
    };

    /**
     * @brief Reads the words behind the program's name.
     * @return The command, or InvalidDescription unless they name exactly one training file.
     */
    [[nodiscard]] sa::Result<TrainCommand> read_train_command(int argc, char** argv)
    {
        const sa::Apps::CommandSyntax syntax{"train", K_USAGE_LINE, K_FLAGS};
        SA_TRY_ASSIGN(const std::vector<sa::Apps::CommandWord> words,
                      sa::Apps::read_command_line(argc, argv, 1, syntax));
        TrainCommand command;
        for (const sa::Apps::CommandWord& word : words)
        {
            if (word.flag == sa::Apps::K_PROFILE_FLAG)
                command.profile = std::filesystem::path(word.text);
            else
                command.files.emplace_back(word.text);
        }

        SA_FAIL_IF(command.files.size() != 1, sa::StatusCode::InvalidDescription, "{}",
                   K_USAGE_LINE);
        return std::move(command);
    }

    /** @brief Holds the exit code of a run a signal ended, 128 + SIGINT as a shell reports it. */
    constexpr int K_INTERRUPTED_EXIT = 130;

    /**
     * @brief Trains the model the training file on the command line describes.
     * @return The exit code of a run that trained, K_INTERRUPTED_EXIT for one a signal
     *         ended; or the first failure a step of the run returned.
     */
    [[nodiscard]] sa::Result<int> run(int argc, char** argv)
    {
        const std::string_view first = argc == 2 ? std::string_view(argv[1]) : std::string_view();
        if (first == "-h" || first == "--help")
        {
            std::cout << K_USAGE;
            return EXIT_SUCCESS;
        }

        SA_TRY_ASSIGN(const TrainCommand command, read_train_command(argc, argv));
        const std::string& spec_path = command.files[0];

        SA_TRY_ASSIGN(const sa::Config::TrainSpec spec, sa::Config::load_train(spec_path));

        SA_TRY_ASSIGN(const sr::RuntimeConfig runtime_config,
                      sa::Apps::training_runtime_config(spec));
        SA_TRY_ASSIGN(sr::Runtime runtime, sa::Detail::create_runtime(runtime_config));
        sb::Engine engine(runtime);
        sa::RuntimeExecutionBackend backend(runtime, engine,
                                            sa::Apps::step_submission_of(spec));

        // The session opens after the engine and closes before it, so both outlive it.
        std::unique_ptr<sa::Apps::ProfileSession> profile;
        if (command.profile)
        {
            SA_TRY_ASSIGN(profile, sa::Apps::ProfileSession::open(*command.profile, runtime));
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
