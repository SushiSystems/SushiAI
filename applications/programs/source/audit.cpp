/**************************************************************************/
/* audit.cpp                                                              */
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
 * @file audit.cpp
 * @brief Implements `sushiai audit`: the faults and statistics of a training file's data.
 * @author Mustafa Garip
 * @see applications/programs/README.md
 */

#include <cstdlib>
#include <iostream>
#include <string>
#include <string_view>

#include <SushiAI/config/train_config.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/execution/host_execution_backend.hpp>
#include <SushiAI/seam/seam.hpp>

#include "training_audit.hpp"

namespace sa = SushiAI;

namespace
{
    /** @brief Holds the exit code of an audit that ran and found a fault. */
    constexpr int K_EXIT_FAULTS = 2;

    /** @brief Holds the text `--help` prints. */
    constexpr std::string_view K_USAGE =
        "sushiai audit - check the data a training file names, on the host.\n"
        "\n"
        "Usage: sushiai audit <train.json>\n"
        "\n"
        "It reads every file of the 'data' and 'validation' splits and every batch of them\n"
        "once, and reports empty, missing and corrupt files, boxes of no size or past their\n"
        "image, values that are not finite, class indices no class has, class skew, the\n"
        "mean and deviation of the input channels and files both splits hold. It trains\n"
        "nothing and reads no weights.\n"
        "\n"
        "Exit code: 0 no fault, 2 faults found, 1 the audit could not run.\n";

    /**
     * @brief Audits the data of the training file @p file and prints the report.
     * @param faults Takes how many faults the report holds.
     */
    [[nodiscard]] sa::Status audit_file(const std::filesystem::path& file, std::size_t& faults)
    {
        const std::string origin = file.string();
        SA_TRY_ASSIGN(const sa::Config::TrainSpec spec, sa::Config::load_train(file));

        // The host engine throws when it cannot be allocated; the guard returns that as a status.
        return sa::Detail::guard(sa::Detail::SeamPhase::Allocate, [&]() -> sa::Status
        {
            sa::HostExecutionBackend backend;
            SA_TRY_ASSIGN(const sa::Apps::TrainingAudit audit,
                          sa::Apps::audit_training_file(origin, spec, backend));
            sa::Apps::print_training_audit(std::cout, origin, audit);
            faults = sa::Apps::count_faults(audit);
            return sa::Status();
        });
    }
} // namespace

/** @brief Runs the audit and returns its exit code. */
int main(int argc, char** argv)
{
    const std::string_view first = argc == 2 ? std::string_view(argv[1]) : std::string_view();
    if (first == "-h" || first == "--help")
    {
        std::cout << K_USAGE;
        return EXIT_SUCCESS;
    }
    if (argc != 2)
    {
        std::cerr << K_USAGE;
        return EXIT_FAILURE;
    }

    std::size_t faults = 0;
    const sa::Status status = audit_file(argv[1], faults);
    if (!status.is_ok())
    {
        std::cerr << "sushiai audit failed: " << status.message() << "\n"
                  << "  kind: " << sa::status_code_name(status.code()) << "\n";
        return EXIT_FAILURE;
    }
    return faults == 0 ? EXIT_SUCCESS : K_EXIT_FAULTS;
}
