/**************************************************************************/
/* inspect.cpp                                                            */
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
 * @file inspect.cpp
 * @brief Implements `sushiai inspect`: a model's state, or the dry run of a training file.
 * @author Mustafa Garip
 * @see docs/guides/INSPECTING_A_RUN.md
 */

#include <cstdlib>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

#include <SushiAI/config/model_config.hpp>
#include <SushiAI/config/train_config.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/execution/host_execution_backend.hpp>
#include <SushiAI/seam/seam.hpp>
#include <SushiRuntime/core/span.hpp>

#include "inspect_request.hpp"
#include "model_inspection.hpp"
#include "registries.hpp"
#include "training_inspection.hpp"

namespace sa = SushiAI;

namespace
{
    /** @brief Holds the text `--help` prints. */
    constexpr std::string_view K_USAGE =
        "sushiai inspect - list a model's state, or dry-run a training file on the host.\n"
        "\n"
        "Usage: sushiai inspect model <model.json>\n"
        "       sushiai inspect training <train.json> [--budget-mib <count>]\n"
        "\n"
        "  model         lists every parameter and buffer of the model with its shape and\n"
        "                type, and the totals of each kind; no tensor is allocated\n"
        "  training      builds the run `sushiai train` would build, on the host and with\n"
        "                no device, and prints the model's state, what the fusion pass did\n"
        "                and refused, and the bytes the run holds\n"
        "  --budget-mib  the mebibytes the run may hold; the report says by how much the\n"
        "                run is under or over, and what the file may change when over\n"
        "\n"
        "A dry run reads the model and the data of the file. It reads no weights and no\n"
        "checkpoint, opens no metric sink and runs no step. It allocates on the host what\n"
        "the run allocates on its device.\n";

    /** @brief Lists the state of the model file @p file and prints it. */
    [[nodiscard]] sa::Status inspect_model_file(const std::filesystem::path& file)
    {
        SA_TRY_ASSIGN(const sa::Config::ModelSpec model_spec, sa::Config::load_model(file));
        SA_TRY_ASSIGN(const sa::Apps::Registries registries, sa::Apps::compose_registries());
        SA_TRY_ASSIGN(const sa::Apps::ModelInspection inspection,
                      sa::Apps::inspect_model(registries.nodes, model_spec));

        std::cout << "sushiai inspect\n"
                  << "----------------------------------------------------------------\n"
                  << "Model      : " << file.string() << "\n\n";
        sa::Apps::print_model_inspection(std::cout, inspection);
        return sa::Status();
    }

    /** @brief Builds the run of the training file of @p request on the host and prints it. */
    [[nodiscard]] sa::Status inspect_training(const sa::Apps::InspectRequest& request)
    {
        const std::string origin = request.file.string();
        SA_TRY_ASSIGN(const sa::Config::TrainSpec spec, sa::Config::load_train(request.file));

        // The host engine throws when it cannot be allocated; the guard returns that as a status.
        return sa::Detail::guard(sa::Detail::SeamPhase::Allocate, [&]() -> sa::Status
        {
            sa::HostExecutionBackend backend;
            SA_TRY_ASSIGN(const sa::Apps::TrainingInspection inspection,
                          sa::Apps::inspect_training_file(origin, spec, backend));
            sa::Apps::print_training_inspection(std::cout, origin, spec, inspection,
                                                request.budget_bytes);
            return sa::Status();
        });
    }

    /**
     * @brief Reads the command line and runs the verb it names.
     * @return Success, or the first failure of the command line, of the file or of a build.
     */
    [[nodiscard]] sa::Status run(int argc, char** argv)
    {
        if (argc == 2 && (std::string(argv[1]) == "-h" || std::string(argv[1]) == "--help"))
        {
            std::cout << K_USAGE;
            return sa::Status();
        }

        const std::vector<std::string_view> words(argv + 1, argv + argc);
        SA_TRY_ASSIGN(const sa::Apps::InspectRequest request,
                      sa::Apps::read_inspect_request(
                          SushiRuntime::span<const std::string_view>(words.data(), words.size())));

        if (request.verb == sa::Apps::InspectVerb::Model)
            return inspect_model_file(request.file);
        return inspect_training(request);
    }
} // namespace

/** @brief Runs the inspection and returns its exit code. */
int main(int argc, char** argv)
{
    const sa::Status status = run(argc, argv);
    if (status.is_ok())
        return EXIT_SUCCESS;

    std::cerr << "sushiai inspect failed: " << status.message() << "\n"
              << "  kind: " << sa::status_code_name(status.code()) << "\n";
    return EXIT_FAILURE;
}
