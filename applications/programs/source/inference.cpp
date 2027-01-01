/**************************************************************************/
/* inference.cpp                                                          */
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
 * @file inference.cpp
 * @brief Runs `sushiai inference`: evaluates a checkpoint over a dataset, forward pass only.
 * @author Mustafa Garip
 * @see applications/programs/README.md, "inference.cpp".
 */

#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <optional>
#include <string>
#include <string_view>
#include <vector>
#include <SushiAI/config/model_config.hpp>
#include <SushiAI/config/train_config.hpp>
#include <SushiAI/config/value.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/execution/execution.hpp>
#include <SushiAI/execution/runtime_execution_backend.hpp>
#include <SushiAI/graph/inference_precision.hpp>
#include <SushiAI/graph/precision_section.hpp>
#include <SushiBLAS/engine/engine.hpp>
#include "image_input.hpp"
#include "inference_program.hpp"
#include "command_line.hpp"
#include "profile_session.hpp"
#include "quantization_setup.hpp"

namespace sa = SushiAI;

/** @brief Shortens the SushiBLAS namespace. */
namespace sb = SushiBLAS;

namespace
{
    /** @brief Holds the text `--help` prints. */
    constexpr std::string_view K_USAGE =
        "sushiai inference - evaluate a trained checkpoint over a dataset.\n"
        "\n"
        "Usage: sushiai inference <model.json> <model.sushi> <eval.json | image>\n"
        "                         [--profile <profile.json>] [--calibrate <out.sushi>]\n"
        "                         [--training <train.json>] [--tta <scales>]\n"
        "                         [--precision <fp32 | fp16>]\n"
        "                         [--product-precision <float32 | tensor_float32>]\n"
        "\n"
        "  model.json   the architecture the checkpoint was trained under\n"
        "  model.sushi  the weights `sushiai train` or `sushiai import` wrote\n"
        "  eval.json    the data to evaluate on; the architecture file carries none\n"
        "  image        one .jpg, .jpeg or .png file in place of eval.json: the report lists\n"
        "               its detections and scores nothing\n"
        "  --profile    starts a SushiProfiler session from profile.json for the run and\n"
        "               writes the record that file names, whether the run succeeds or not\n"
        "  --calibrate  fits the temperature of a classifier on the data and writes the\n"
        "               weights with it to out.sushi; a later run applies it\n"
        "  --training   runs the weights and activations rounded onto the grids of this\n"
        "               file's 'quantization' block; model.sushi holds the fitted scales,\n"
        "               as `sushiai quantize` or a quantised training run writes them\n"
        "  --tta        runs each input at every scale of a comma list, such as\n"
        "               0.83,1,1.17, plain and mirrored, and merges the answers;\n"
        "               for a classifier or a detector\n"
        "  --precision  fp16 computes the forward pass in half precision from a converted\n"
        "               copy of the weights; fp32 is the default\n"
        "  --product-precision  tensor_float32 lets a device with float32 matrix units\n"
        "               round each factor of a product to 11 bits; float32, the default,\n"
        "               keeps every bit\n"
        "\n"
        "  A model file without a task section is reported as a classifier. One with\n"
        "  a task section is reported by the row of its task type; the data of a\n"
        "  `next_token_generation` model is a `prompt` block, and the report prints\n"
        "  the prompt and its continuation.\n";

    /** @brief Names the flag that writes calibrated weights. */
    constexpr std::string_view K_CALIBRATE_FLAG = "--calibrate";

    /** @brief Names the flag that states the training file of a quantised run. */
    constexpr std::string_view K_TRAINING_FLAG = "--training";

    /** @brief Names the flag that runs augmented views. */
    constexpr std::string_view K_VIEWS_FLAG = "--tta";

    /** @brief Names the flag that states the precision of the forward pass. */
    constexpr std::string_view K_PRECISION_FLAG = "--precision";

    /** @brief Names the flag that says how a float32 product may round its factors. */
    constexpr std::string_view K_PRODUCT_PRECISION_FLAG = "--product-precision";

    /** @brief Lists the flags of `sushiai inference`. */
    constexpr sa::Apps::FlagRule K_FLAGS[] = {
        {sa::Apps::K_PROFILE_FLAG, {}, "path of a profile configuration"},
        {K_CALIBRATE_FLAG, {}, "path"},
        {K_TRAINING_FLAG, {}, "path"},
        {K_VIEWS_FLAG, {}, "scales"},
        {K_PRECISION_FLAG, {}, "precision"},
        {K_PRODUCT_PRECISION_FLAG, {}, "product precision"},
    };

    /** @brief Holds the usage line a refused command line quotes. */
    constexpr std::string_view K_USAGE_LINE =
        "usage: sushiai inference <model.json> <model.sushi> <eval.json> "
        "[--profile <profile.json>] [--calibrate <out.sushi>] [--training <train.json>] "
        "[--tta <scales>] [--precision <fp32 | fp16>] "
        "[--product-precision <float32 | tensor_float32>]";

    /** @brief Holds the files and flags of one inference command line. */
    struct InferenceCommand
    {
        std::vector<std::filesystem::path> files;        /**< Model, weights and data. */
        std::optional<std::filesystem::path> profile;    /**< The value of --profile. */
        std::optional<std::filesystem::path> calibrated; /**< The value of --calibrate. */
        std::optional<std::filesystem::path> training;   /**< The value of --training. */
        std::optional<sa::Apps::AugmentedViews> views;   /**< The value of --tta. */

        /** @brief The policy of --precision; nothing for fp32. */
        std::optional<sa::Graph::InferencePrecisionPolicy> precision;

        /** @brief The value of --product-precision. */
        sa::Config::ProductPrecision product_precision = sa::Config::ProductPrecision::Float32;
    };

    /** @brief Returns the scales of the comma list @p text, or InvalidDescription. */
    [[nodiscard]] sa::Result<sa::Apps::AugmentedViews> read_view_scales(std::string_view text)
    {
        sa::Apps::AugmentedViews views;
        std::string_view rest = text;
        while (true)
        {
            const std::size_t comma = rest.find(',');
            const std::string word(rest.substr(0, comma));
            char* end = nullptr;
            const float scale = std::strtof(word.c_str(), &end);
            SA_FAIL_IF(word.empty() || *end != '\0' || !std::isfinite(scale) || scale <= 0.0f,
                       sa::StatusCode::InvalidDescription,
                       "--tta takes scales above 0 separated by commas; got '{}'", text);
            views.scales.push_back(scale);
            if (comma == std::string_view::npos)
                return std::move(views);
            rest.remove_prefix(comma + 1);
        }
    }

    /** @brief Returns the policy @p text names, nothing for fp32, or InvalidDescription. */
    [[nodiscard]] sa::Result<std::optional<sa::Graph::InferencePrecisionPolicy>> read_precision(
        std::string_view text)
    {
        SA_TRY_ASSIGN(const sa::Graph::PrecisionSection section,
                      sa::Graph::read_precision_section(
                          sa::Config::Value::string(std::string(text))));
        std::optional<sa::Graph::InferencePrecisionPolicy> policy;
        if (section.low)
        {
            SA_TRY_ASSIGN(policy, sa::Graph::InferencePrecisionPolicy::make(*section.low));
        }
        return std::move(policy);
    }

    /**
     * @brief Reads the words behind the program's name.
     * @return The command, or InvalidDescription unless they name exactly three files.
     */
    [[nodiscard]] sa::Result<InferenceCommand> read_inference_command(int argc, char** argv)
    {
        const sa::Apps::CommandSyntax syntax{"inference", K_USAGE_LINE, K_FLAGS};
        SA_TRY_ASSIGN(const std::vector<sa::Apps::CommandWord> words,
                      sa::Apps::read_command_line(argc, argv, 1, syntax));
        InferenceCommand command;
        for (const sa::Apps::CommandWord& word : words)
        {
            if (word.flag == sa::Apps::K_PROFILE_FLAG)
                command.profile = std::filesystem::path(word.text);
            else if (word.flag == K_CALIBRATE_FLAG)
                command.calibrated = std::filesystem::path(word.text);
            else if (word.flag == K_TRAINING_FLAG)
                command.training = std::filesystem::path(word.text);
            else if (word.flag == K_VIEWS_FLAG)
            {
                SA_TRY_ASSIGN(command.views, read_view_scales(word.text));
            }
            else if (word.flag == K_PRECISION_FLAG)
            {
                SA_TRY_ASSIGN(command.precision, read_precision(word.text));
            }
            else if (word.flag == K_PRODUCT_PRECISION_FLAG)
            {
                SA_TRY_ASSIGN(command.product_precision,
                              sa::Config::parse_product_precision(word.text,
                                                                  K_PRODUCT_PRECISION_FLAG));
            }
            else
                command.files.emplace_back(word.text);
        }

        SA_FAIL_IF(command.files.size() != 3, sa::StatusCode::InvalidDescription, "{}",
                   K_USAGE_LINE);
        return std::move(command);
    }

    /** @brief Evaluates the checkpoint the arguments name and prints the report. */
    [[nodiscard]] sa::Status run(int argc, char** argv)
    {
        const std::string_view first = argc == 2 ? std::string_view(argv[1]) : std::string_view();
        if (first == "-h" || first == "--help")
        {
            std::cout << K_USAGE;
            return sa::Status();
        }

        SA_TRY_ASSIGN(const InferenceCommand command, read_inference_command(argc, argv));
        const std::filesystem::path& model_path = command.files[0];
        const std::filesystem::path& checkpoint_path = command.files[1];
        const std::filesystem::path& data_path = command.files[2];

        SA_TRY_ASSIGN(const sa::Config::ModelSpec model_spec, sa::Config::load_model(model_path));
        const bool one_image = sa::Apps::is_image_path(data_path);
        SA_TRY_ASSIGN(const sa::Config::DataDocument data_document,
                      one_image ? sa::Apps::image_data_document(data_path, model_spec)
                                : sa::Config::load_data_document(data_path));

        sa::Apps::InferenceHooks hooks;
        if (command.training)
        {
            SA_TRY_ASSIGN(hooks, sa::Apps::quantized_inference_hooks(*command.training));
        }

        SA_TRY_ASSIGN(sr::Runtime runtime, sa::Detail::create_runtime());
        sb::Engine engine(runtime);
        engine.set_product_precision(command.product_precision);
        sa::RuntimeExecutionBackend backend(runtime, engine);

        // The session opens after the engine and closes before it, so both outlive it.
        std::unique_ptr<sa::Apps::ProfileSession> profile;
        if (command.profile)
        {
            SA_TRY_ASSIGN(profile, sa::Apps::ProfileSession::open(*command.profile, runtime));
        }

        return sa::Apps::end_profiled_run(
            profile,
            sa::Apps::run_inference_file(model_path, checkpoint_path, model_spec,
                                         data_document.data, backend, data_document.detection,
                                         one_image ? sa::Apps::Comparison::DetectionsOnly
                                                   : sa::Apps::Comparison::WithTruth,
                                         command.calibrated, hooks, command.views,
                                         command.precision ? &*command.precision : nullptr));
    }
} // namespace

/** @brief Runs the inference driver and returns its exit code. */
int main(int argc, char** argv)
{
    const sa::Status status = run(argc, argv);
    if (status.is_ok())
        return EXIT_SUCCESS;

    std::cerr << "sushiai inference failed: " << status.message() << "\n"
              << "  kind: " << sa::status_code_name(status.code()) << "\n";
    return EXIT_FAILURE;
}
