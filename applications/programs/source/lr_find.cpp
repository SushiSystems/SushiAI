/**************************************************************************/
/* lr_find.cpp                                                            */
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
 * @file lr_find.cpp
 * @brief Implements `sushiai lr-find`, which sweeps the learning rate of a training file.
 * @author Mustafa Garip
 * @see docs/guides/FINDING_A_LEARNING_RATE.md
 */

#include <cstdlib>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

#include <SushiAI/config/train_config.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/execution/execution.hpp>
#include <SushiAI/execution/runtime_execution_backend.hpp>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiRuntime/core/span.hpp>

#include "cluster_training.hpp"
#include "rate_find_program.hpp"
#include "rate_find_request.hpp"
#include "replay_setting.hpp"

namespace sa = SushiAI;
namespace sb = SushiBLAS;

namespace
{
    /** @brief Holds the text `--help` prints. */
    constexpr std::string_view K_USAGE =
        "sushiai lr-find - sweep the learning rate of a training file and suggest one.\n"
        "\n"
        "Usage: sushiai lr-find <train.json> [--min-rate <rate>] [--max-rate <rate>]\n"
        "                       [--steps <count>] [--smoothing <weight>]\n"
        "                       [--stop-factor <factor>]\n"
        "\n"
        "  train.json    the file `sushiai train` would train; its model, data, objective\n"
        "                and optimizer are built as that program builds them\n"
        "  --min-rate    the rate of the first update; 1e-7 when not given\n"
        "  --max-rate    the rate of the last update; 10 when not given\n"
        "  --steps       the updates the sweep takes at most; 100 when not given\n"
        "  --smoothing   the weight the smoothed loss keeps per update; 0.98\n"
        "  --stop-factor the sweep ends once the smoothed loss passes this many times\n"
        "                its lowest value; 4\n"
        "\n"
        "The rate climbs by a constant factor from update to update. The sweep starts\n"
        "from the weights of the file, or from the model state of the checkpoint its\n"
        "'resume' names, with a fresh optimizer. It writes no file: the checkpoint, the\n"
        "metric sinks, the average and the validation of the file are left out.\n"
        "\n"
        "The suggested rate is where the smoothed loss fell fastest, or a tenth of the\n"
        "rate of the lowest loss when that is smaller.\n";

    /**
     * @brief Sweeps the rate of the training file the arguments name and prints the curve.
     * @return Success, or the first failure of the command line, of the file or of a step.
     */
    [[nodiscard]] sa::Status run(int argc, char** argv)
    {
        if (argc == 2 && (std::string(argv[1]) == "-h" || std::string(argv[1]) == "--help"))
        {
            std::cout << K_USAGE;
            return sa::Status();
        }

        const std::vector<std::string_view> words(argv + 1, argv + argc);
        SA_TRY_ASSIGN(const sa::Apps::RateFindRequest request,
                      sa::Apps::read_rate_find_request(
                          SushiRuntime::span<const std::string_view>(words.data(), words.size())));
        const std::string origin = request.train_file.string();
        SA_TRY_ASSIGN(const sa::Config::TrainSpec spec,
                      sa::Config::load_train(request.train_file));
        // A file with a cluster section is refused before a runtime is built for its master.
        SA_TRY(sa::Apps::check_rate_find_file(origin, spec));
        SA_TRY_ASSIGN(const sr::RuntimeConfig runtime_config,
                      sa::Apps::training_runtime_config(spec));
        SA_TRY_ASSIGN(sr::Runtime runtime, sa::Detail::create_runtime(runtime_config));
        sb::Engine engine(runtime);
        sa::RuntimeExecutionBackend backend(runtime, engine,
                                            sa::Apps::step_submission_of(spec));

        SA_TRY_ASSIGN(const sa::Apps::RateFindOutcome outcome,
                      sa::Apps::find_rate_of_file(origin, spec, backend, request.sweep));
        sa::Apps::print_rate_find(std::cout, origin, spec, request.sweep, outcome);

        return sa::Status();
    }
} // namespace

/** @brief Runs the range test and returns its exit code. */
int main(int argc, char** argv)
{
    const sa::Status status = run(argc, argv);

    if (status.is_ok())
        return EXIT_SUCCESS;

    std::cerr << "sushiai lr-find failed: " << status.message() << "\n"
              << "  kind: " << sa::status_code_name(status.code()) << "\n";

    return EXIT_FAILURE;
}
