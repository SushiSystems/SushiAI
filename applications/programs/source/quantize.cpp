/**************************************************************************/
/* quantize.cpp                                                           */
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
 * @file quantize.cpp
 * @brief Runs `sushiai quantize`, which fits the scales of float weights without training.
 * @author Mustafa Garip
 */

#include <cstdlib>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

#include <SushiAI/config/train_config.hpp>
#include <SushiAI/execution/execution.hpp>
#include <SushiAI/execution/runtime_execution_backend.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiLog/text/text_format.hpp>
#include <SushiRuntime/core/span.hpp>

#include "cluster_training.hpp"
#include "quantize_run.hpp"
#include "registries.hpp"
#include "replay_setting.hpp"

namespace sb = SushiBLAS;
namespace sr = SushiRuntime;

namespace
{
    namespace sa = SushiAI;

    /** @brief Holds the text `--help` prints. */
    constexpr std::string_view K_USAGE =
        "sushiai quantize - fit the integer grids of float weights without training them.\n"
        "\n"
        "Usage: sushiai quantize <model.json> <weights.sushi> --training <train.json>\n"
        "                        --output <quantised.sushi> [--force]\n"
        "\n"
        "  --training  its 'quantization' block states the grids and its data calibrates\n"
        "              the activation scales; {} takes every default\n"
        "  --output    receives the weights and the scales in one checkpoint\n"
        "  --force     replace a file that is already there\n"
        "\n"
        "Run the result with `sushiai inference ... --training <train.json>`, or write\n"
        "rounded weights with `sushiai export --merge-adapters`.\n";

    /** @brief Calibrates on the runtime the training file of @p request asks for. */
    [[nodiscard]] sa::Result<sa::Apps::QuantizeReport> quantize_on_its_backend(
        const sa::Apps::QuantizeRequest& request, const sa::Apps::Registries& registries)
    {
        SA_TRY_ASSIGN(const sa::Config::TrainSpec spec,
                      sa::Config::load_train(request.training));
        SA_TRY_ASSIGN(const sr::RuntimeConfig runtime_config,
                      sa::Apps::training_runtime_config(spec));
        SA_TRY_ASSIGN(sr::Runtime runtime, sa::Detail::create_runtime(runtime_config));
        sb::Engine engine(runtime);
        sa::RuntimeExecutionBackend backend(runtime, engine,
                                            sa::Apps::step_submission_of(spec));
        return sa::Apps::quantize_model(request, registries, backend);
    }

    /**
     * @brief Quantises the weights the arguments name and prints what was fitted.
     * @return Success, or the first failure of the command line or of the calibration.
     */
    [[nodiscard]] sa::Status run(int argc, char** argv)
    {
        if (argc == 2 && (std::string(argv[1]) == "-h" || std::string(argv[1]) == "--help"))
        {
            std::cout << K_USAGE;
            return sa::Status();
        }

        const std::vector<std::string_view> words(argv + 1, argv + argc);
        SA_TRY_ASSIGN(const sa::Apps::QuantizeRequest request,
                      sa::Apps::read_quantize_request(
                          sr::span<const std::string_view>(words.data(), words.size())));
        SA_TRY_ASSIGN(const sa::Apps::Registries registries, sa::Apps::compose_registries());

        // The engine throws when it cannot be allocated; the guard returns that as a status.
        return sa::Detail::guard(sa::Detail::SeamPhase::Allocate, [&]() -> sa::Status
        {
            SA_TRY_ASSIGN(const sa::Apps::QuantizeReport report,
                          quantize_on_its_backend(request, registries));

            std::cout << SushiLog::format_text(
                "sushiai quantize\n"
                "----------------------------------------------------------------\n"
                "layers  : {}\n"
                "batches : {}\n\n"
                "wrote {}\n",
                report.scales.layers, report.scales.batches, report.output.string());
            return sa::Status();
        });
    }
} // namespace

/** @brief Runs the quantisation and returns its exit code. */
int main(int argc, char** argv)
{
    const sa::Status status = run(argc, argv);
    if (status.is_ok())
        return EXIT_SUCCESS;

    std::cerr << "sushiai quantize failed: " << status.message() << "\n"
              << "  kind: " << sa::status_code_name(status.code()) << "\n";
    return EXIT_FAILURE;
}
