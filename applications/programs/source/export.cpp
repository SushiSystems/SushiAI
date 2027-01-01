/**************************************************************************/
/* export.cpp                                                             */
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
 * @file export.cpp
 * @brief Runs `sushiai export`: writes SushiAI's files as the files of another framework.
 * @author Mustafa Garip
 * @see applications/programs/README.md, "export.cpp".
 */

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/io/imported_model_writer.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/io/exporter_registry.hpp>
#include <SushiLog/text/text_format.hpp>
#include "adapter_merge.hpp"
#include "command_line.hpp"
#include "model_export.hpp"
#include "registries.hpp"
#include "weights_export.hpp"

namespace sa = SushiAI;

namespace
{
    /** @brief Holds the text `--help` prints. */
    constexpr std::string_view K_USAGE =
        "sushiai export - write a SushiAI model as the files of another framework.\n"
        "\n"
        "Usage: sushiai export <format> <model.json> [<weights.sushi>] --output <directory>\n"
        "                      [--training <train.json>] [--name <stem>] [--force]\n"
        "\n"
        "  format      the exporter to write with: onnx, onnx_primitive, caffe or darknet;\n"
        "              onnx_primitive writes ONNX in few operators, for an edge runtime\n"
        "  model.json  the model file\n"
        "  weights     the .sushi file whose model-state records become the weights\n"
        "  --output    the directory that receives the files; it is created when absent\n"
        "  --training  the training file, for a format that states a training recipe\n"
        "  --name      the stem of every written file; model when absent\n"
        "  --force     replace a file that is already there\n"
        "\n"
        "Usage: sushiai export weights <safetensors|torch> <model.json> <weights.sushi>\n"
        "                              --output <file> [--map <map.json>] [--force]\n"
        "\n"
        "  model.json     the model file; it says which records are convolution kernels\n"
        "  weights.sushi  the .sushi file whose model-state records are written\n"
        "  --map          the name map `import weights` takes; its renames are applied\n"
        "                 backwards and its state_dict names the key of the dictionary\n"
        "  --output       the weight file to write\n"
        "\n"
        "Usage: sushiai export --merge-adapters <model.json> <weights.sushi>\n"
        "                      --training <train.json> --output <merged.sushi>\n"
        "                      [--adapter <adapter.sushi>] [--force]\n"
        "\n"
        "  weights.sushi  the base weights, or a run's file that holds the adapters too\n"
        "  --training     the training file whose 'adapters' or 'quantization' block\n"
        "                 says what was attached\n"
        "  --adapter      the adapter file of the run, when the weights hold no adapters\n";

    /** @brief Holds the usage line a refused command line quotes. */
    constexpr std::string_view K_USAGE_LINE =
        "usage: sushiai export <format> <model.json> [<weights.sushi>] --output <directory> "
        "[--training <train.json>] [--name <stem>] [--force]";

    /** @brief Holds the usage line a refused weights command line quotes. */
    constexpr std::string_view K_WEIGHTS_USAGE_LINE =
        "usage: sushiai export weights <safetensors|torch> <model.json> <weights.sushi> "
        "--output <file> [--map <map.json>] [--force]";

    /** @brief Holds the word that asks for a merge of adapters. */
    constexpr std::string_view K_MERGE_WORD = "--merge-adapters";

    /** @brief Holds the usage line a refused merge command line quotes. */
    constexpr std::string_view K_MERGE_USAGE_LINE =
        "usage: sushiai export --merge-adapters <model.json> <weights.sushi> --training "
        "<train.json> --output <merged.sushi> [--adapter <adapter.sushi>] [--force]";

    /** @brief Holds the flag that names the adapter file. */
    constexpr std::string_view K_ADAPTER_FLAG = "--adapter";

    /** @brief Holds the flag that names the name map. */
    constexpr std::string_view K_MAP_FLAG = "--map";

    /** @brief Holds the flag that names the training file. */
    constexpr std::string_view K_TRAINING_FLAG = "--training";

    /** @brief Holds the flag that names the stem of the written files. */
    constexpr std::string_view K_NAME_FLAG = "--name";

    /** @brief Holds the flag that names the output, and its short form. */
    constexpr std::string_view K_OUTPUT_FLAG = "--output";

    /** @brief Holds the flag that lets the export replace existing files. */
    constexpr std::string_view K_FORCE_FLAG = "--force";

    /** @brief Lists the flags of a model export. */
    constexpr sa::Apps::FlagRule K_MODEL_FLAGS[] = {
        {K_FORCE_FLAG, {}, {}},
        {K_NAME_FLAG, {}, "stem"},
        {K_OUTPUT_FLAG, "-o", "path"},
        {K_TRAINING_FLAG, {}, "path"},
    };

    /** @brief Lists the flags of `export weights`. */
    constexpr sa::Apps::FlagRule K_WEIGHTS_FLAGS[] = {
        {K_FORCE_FLAG, {}, {}},
        {K_MAP_FLAG, {}, "file"},
        {K_OUTPUT_FLAG, "-o", "file"},
    };

    /** @brief Lists the flags of `export --merge-adapters`. */
    constexpr sa::Apps::FlagRule K_MERGE_FLAGS[] = {
        {K_FORCE_FLAG, {}, {}},
        {K_OUTPUT_FLAG, "-o", "file"},
        {K_TRAINING_FLAG, {}, "file"},
        {K_ADAPTER_FLAG, {}, "file"},
    };

    /**
     * @brief Reads the command line of a model export into a request.
     * @return The request; InvalidDescription quoting the usage line for no format, a model
     *         file count other than one or two, no output directory, a flag without a value or
     *         a flag given twice.
     */
    [[nodiscard]] sa::Result<sa::Apps::ModelExportRequest> read_request(int argc, char** argv)
    {
        SA_FAIL_IF(argc < 2, sa::StatusCode::InvalidDescription, "{}", K_USAGE_LINE);

        const sa::Apps::CommandSyntax syntax{"export", K_USAGE_LINE, K_MODEL_FLAGS};
        SA_TRY_ASSIGN(const std::vector<sa::Apps::CommandWord> words,
                      sa::Apps::read_command_line(argc, argv, 2, syntax));
        sa::Apps::ModelExportRequest request;
        request.format = argv[1];
        std::vector<std::filesystem::path> files;
        for (const sa::Apps::CommandWord& word : words)
        {
            if (word.flag == K_FORCE_FLAG)
                request.existing = sa::IO::ExistingFiles::Replace;
            else if (word.flag == K_NAME_FLAG)
                request.name = word.text;
            else if (word.flag == K_OUTPUT_FLAG)
                request.output = word.text;
            else if (word.flag == K_TRAINING_FLAG)
                request.training = word.text;
            else
                files.emplace_back(word.text);
        }

        SA_FAIL_IF(files.empty() || files.size() > 2, sa::StatusCode::InvalidDescription,
                   "expected a model file and optionally a weight file, got {} files; {}",
                   files.size(), K_USAGE_LINE);
        SA_FAIL_IF(request.output.empty(), sa::StatusCode::InvalidDescription,
                   "no output directory was given; {}", K_USAGE_LINE);
        request.model = files[0];
        if (files.size() == 2)
            request.weights = files[1];
        return request;
    }

    /**
     * @brief Reads the command line of `export weights` into a request.
     * @return The request; InvalidDescription quoting the usage line for a file count other than
     *         a format, a model file and a weight file, no output, a flag without a value or a
     *         flag given twice.
     */
    [[nodiscard]] sa::Result<sa::Apps::WeightsExportRequest> read_weights_request(int argc,
                                                                                  char** argv)
    {
        const sa::Apps::CommandSyntax syntax{"export weights", K_WEIGHTS_USAGE_LINE,
                                             K_WEIGHTS_FLAGS};
        SA_TRY_ASSIGN(const std::vector<sa::Apps::CommandWord> read,
                      sa::Apps::read_command_line(argc, argv, 2, syntax));
        sa::Apps::WeightsExportRequest request;
        std::vector<std::string> words;
        for (const sa::Apps::CommandWord& word : read)
        {
            if (word.flag == K_FORCE_FLAG)
                request.existing = sa::IO::ExistingFiles::Replace;
            else if (word.flag == K_MAP_FLAG)
                request.map = word.text;
            else if (word.flag == K_OUTPUT_FLAG)
                request.output = word.text;
            else
                words.emplace_back(word.text);
        }

        SA_FAIL_IF(words.size() != 3, sa::StatusCode::InvalidDescription,
                   "expected a format, a model file and a weight file, got {} arguments; {}",
                   words.size(), K_WEIGHTS_USAGE_LINE);
        SA_FAIL_IF(request.output.empty(), sa::StatusCode::InvalidDescription,
                   "no output file was given; {}", K_WEIGHTS_USAGE_LINE);
        request.format = words[0];
        request.model = words[1];
        request.weights = words[2];
        return request;
    }

    /**
     * @brief Reads the command line of `export --merge-adapters` into a request.
     * @return The request; InvalidDescription quoting the usage line for a file count other
     *         than two, no training file or output, or a flag without a value or given twice.
     */
    [[nodiscard]] sa::Result<sa::Apps::AdapterMergeRequest> read_merge_request(int argc,
                                                                               char** argv)
    {
        const sa::Apps::CommandSyntax syntax{"export --merge-adapters", K_MERGE_USAGE_LINE,
                                             K_MERGE_FLAGS};
        SA_TRY_ASSIGN(const std::vector<sa::Apps::CommandWord> words,
                      sa::Apps::read_command_line(argc, argv, 2, syntax));
        sa::Apps::AdapterMergeRequest request;
        std::vector<std::filesystem::path> files;
        for (const sa::Apps::CommandWord& word : words)
        {
            if (word.flag == K_FORCE_FLAG)
                request.existing = sa::IO::ExistingFiles::Replace;
            else if (word.flag == K_OUTPUT_FLAG)
                request.output = word.text;
            else if (word.flag == K_TRAINING_FLAG)
                request.training = word.text;
            else if (word.flag == K_ADAPTER_FLAG)
                request.adapter = word.text;
            else
                files.emplace_back(word.text);
        }

        SA_FAIL_IF(files.size() != 2 || request.training.empty() || request.output.empty(),
                   sa::StatusCode::InvalidDescription, "{}", K_MERGE_USAGE_LINE);
        request.model = files[0];
        request.weights = files[1];
        return request;
    }

    /** @brief Prints every note under a heading, or that there is none. */
    void print_notes(const std::vector<std::string>& notes)
    {
        std::cout << "\nnotes:\n";
        for (const std::string& note : notes)
            std::cout << "  - " << note << "\n";
        if (notes.empty())
            std::cout << "  - none\n";
    }

    /** @brief Exports one `.sushi` file as a foreign weight file and prints what was written. */
    [[nodiscard]] sa::Status run_weights(int argc, char** argv)
    {
        SA_TRY_ASSIGN(const sa::Apps::WeightsExportRequest request,
                      read_weights_request(argc, argv));
        SA_TRY_ASSIGN(const sa::Apps::Registries registries, sa::Apps::compose_registries());
        SA_TRY_ASSIGN(const sa::Apps::WeightsExportReport report,
                      sa::Apps::export_weights_file(request, registries));

        std::cout << "sushiai export weights\n"
                  << "----------------------------------------------------------------\n"
                  << SushiLog::format_text("Format     : {}\n", request.format)
                  << SushiLog::format_text("Model      : {}\n", request.model.string())
                  << SushiLog::format_text("Weights    : {}\n", request.weights.string())
                  << SushiLog::format_text("Map        : {}\n",
                                           request.map.empty() ? std::string("none")
                                                               : request.map.string())
                  << SushiLog::format_text("Tensors    : {} written\n\n", report.written)
                  << SushiLog::format_text("wrote {}\n", request.output.string());
        print_notes(report.notes);
        return sa::Status();
    }

    /** @brief Folds the adapters into a plain weight file and prints what was written. */
    [[nodiscard]] sa::Status run_merge(int argc, char** argv)
    {
        SA_TRY_ASSIGN(const sa::Apps::AdapterMergeRequest request,
                      read_merge_request(argc, argv));
        SA_TRY_ASSIGN(const sa::Apps::Registries registries, sa::Apps::compose_registries());
        SA_TRY_ASSIGN(const sa::Apps::AdapterMergeReport report,
                      sa::Apps::merge_adapter_weights(request, registries));

        std::cout << "sushiai export --merge-adapters\n"
                  << "----------------------------------------------------------------\n"
                  << SushiLog::format_text("Model      : {}\n", request.model.string())
                  << SushiLog::format_text("Weights    : {}\n", request.weights.string())
                  << SushiLog::format_text("Training   : {}\n", request.training.string())
                  << SushiLog::format_text("Tensors    : {} written\n\n", report.records)
                  << SushiLog::format_text("wrote {}\n", request.output.string());
        return sa::Status();
    }

    /**
     * @brief Exports the files the arguments name and writes the files of the format.
     * @return Success, or the first failure of the command line, the exporter or the writer.
     */
    [[nodiscard]] sa::Status run(int argc, char** argv)
    {
        if (argc == 2 && (std::string(argv[1]) == "-h" || std::string(argv[1]) == "--help"))
        {
            std::cout << K_USAGE;
            return sa::Status();
        }

        if (argc >= 2 && sa::IO::K_WEIGHT_EXPORT_WORD == argv[1])
            return run_weights(argc, argv);

        if (argc >= 2 && K_MERGE_WORD == argv[1])
            return run_merge(argc, argv);

        SA_TRY_ASSIGN(const sa::Apps::ModelExportRequest request, read_request(argc, argv));
        SA_TRY_ASSIGN(const sa::Apps::Registries registries, sa::Apps::compose_registries());
        SA_TRY_ASSIGN(const sa::Apps::ModelExportReport report,
                      sa::Apps::export_model_files(request, registries));

        std::cout << "sushiai export\n"
                  << "----------------------------------------------------------------\n"
                  << SushiLog::format_text("Format     : {}\n", request.format)
                  << SushiLog::format_text("Model      : {}\n", request.model.string());
        if (!request.weights.empty())
            std::cout << SushiLog::format_text("Weights    : {}\n", request.weights.string());
        if (!request.training.empty())
            std::cout << SushiLog::format_text("Training   : {}\n", request.training.string());
        std::cout << "\n";
        for (const std::filesystem::path& file : report.written)
            std::cout << SushiLog::format_text("wrote {}\n", file.string());
        print_notes(report.notes);
        return sa::Status();
    }
} // namespace

/** @brief Runs the export driver and returns its exit code. */
int main(int argc, char** argv)
{
    const sa::Status status = run(argc, argv);
    if (status.is_ok())
        return EXIT_SUCCESS;

    std::cerr << "sushiai export failed: " << status.message() << "\n"
              << "  kind: " << sa::status_code_name(status.code()) << "\n";
    return EXIT_FAILURE;
}
