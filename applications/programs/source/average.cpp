/**************************************************************************/
/* average.cpp                                                            */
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
 * @file average.cpp
 * @brief Runs `sushiai average`: writes the uniform mean of several checkpoints as one.
 * @author Mustafa Garip
 * @see applications/programs/README.md, "average.cpp".
 */

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

#include <SushiAI/failure/status.hpp>
#include <SushiAI/io/checkpoint_average.hpp>
#include <SushiLog/text/text_format.hpp>

#include "checkpoint_mean.hpp"

namespace
{
    namespace sa = SushiAI;

    /** @brief Holds the text `--help` prints. */
    constexpr std::string_view K_USAGE =
        "sushiai average - write the uniform mean of several checkpoints as one.\n"
        "\n"
        "Usage: sushiai average <checkpoint.sushi>... --output <file.sushi> [--force]\n"
        "\n"
        "  checkpoint  a .sushi file; every one must hold the same records\n"
        "  --output    the .sushi file that receives the mean; its folder is created\n"
        "  --force     replace a file that is already there\n"
        "\n"
        "A float32 or float64 record of the output holds the mean of that record over\n"
        "the files. An integer record is taken from the first file. The output holds\n"
        "model state only, so it is the 'weights' of a run and not a file to resume.\n";

    /**
     * @brief Takes the mean of the checkpoints the arguments name and prints what was written.
     * @return Success, or the first failure of the command line or of the mean.
     */
    [[nodiscard]] sa::Status run(int argc, char** argv)
    {
        if (argc == 2 && (std::string(argv[1]) == "-h" || std::string(argv[1]) == "--help"))
        {
            std::cout << K_USAGE;
            return sa::Status();
        }

        const std::vector<std::string_view> words(argv + 1, argv + argc);
        SA_TRY_ASSIGN(const sa::Apps::CheckpointMeanRequest request,
                      sa::Apps::read_checkpoint_mean_request(
                          SushiRuntime::span<const std::string_view>(words.data(), words.size())));
        SA_TRY_ASSIGN(const sa::IO::AverageReport report,
                      sa::Apps::write_checkpoint_mean(request));

        std::cout << "sushiai average\n"
                  << "----------------------------------------------------------------\n";
        for (const std::filesystem::path& input : request.inputs)
            std::cout << SushiLog::format_text("Checkpoint : {}\n", input.string());

        std::cout << SushiLog::format_text("Records    : {} averaged, {} copied\n\n",
                                           report.averaged, report.copied)
                  << SushiLog::format_text("wrote {}\n", request.output.string());
        return sa::Status();
    }
} // namespace

/** @brief Runs the averaging driver and returns its exit code. */
int main(int argc, char** argv)
{
    const sa::Status status = run(argc, argv);
    if (status.is_ok())
        return EXIT_SUCCESS;

    std::cerr << "sushiai average failed: " << status.message() << "\n"
              << "  kind: " << sa::status_code_name(status.code()) << "\n";
    return EXIT_FAILURE;
}
