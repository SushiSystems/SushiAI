/**************************************************************************/
/* test_decoder_reference.cpp                                             */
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
 * @file test_decoder_reference.cpp
 * @brief Tests a decoder imported from torch against the tensors torch computed with it.
 * @author Mustafa Garip
 * @see tools/reference/export_decoder_reference.py
 */

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <string_view>
#include <vector>
#include <gtest/gtest.h>
#include <tolerance.hpp>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/allocation/allocation.hpp>
#include <SushiAI/allocation/host_copy.hpp>
#include <SushiAI/config/model_config.hpp>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/graph/tensor_pool.hpp>
#include <SushiAI/io/checkpoint.hpp>
#include <SushiAI/io/weight_source.hpp>
#include <SushiAI/language/blocks/incremental.hpp>
#include <SushiAI/language/blocks/rotary_positions.hpp>
#include <SushiAI/language/decoder_models/decoder_model.hpp>
#include <SushiAI/language/generation/cached_generator.hpp>
#include <SushiAI/language/generation/greedy_sampler.hpp>
#include <SushiAI/language/generation/sampler.hpp>
#include <SushiAI/language/generation/window_generator.hpp>
#include <SushiAI/language/text/token.hpp>
#include <SushiAI/language/training/next_token_objective.hpp>
#include <SushiAI/language/training/next_token_targets.hpp>
#include <SushiAI/nn/model_graph.hpp>
#include <SushiAI/nn/model_state.hpp>
#include <SushiAI/optim/sgd.hpp>
#include <SushiAI/scratch_files/scratch_directory.hpp>
#include <SushiAI/train/evaluation_step.hpp>
#include <SushiAI/train/steps.hpp>
#include <SushiAI/train/trainer.hpp>
#include <SushiAI/train/training_step.hpp>

#include "registries.hpp"
#include "weights_import.hpp"

using namespace SushiAI;
namespace Generation = Language::Generation;
using Language::Text::TokenID;
// SaTest stays reachable inside a TEST_F body; see tests/applications/programs/README.md.
namespace SaTest = SushiAI::Test;

namespace
{
    /** @brief Holds the folder the exporter writes its files into. */
    const std::filesystem::path K_REFERENCE =
        std::filesystem::path(SA_TEST_FIXTURE_DIR) / "decoder_reference";

    /** @brief Holds the first three rows of the decoder: the embeddings and one block. */
    constexpr std::string_view K_ONE_BLOCK_MODEL = R"({
        "format_version": 2,
        "input": {"shape": [8], "dtype": "int32"},
        "layers": [
            {"type": "embedding", "num_embeddings": 32, "embedding_dim": 16},
            {"type": "position_embedding"},
            {"type": "transformer_block", "heads": 2}
        ]
    })";

    /** @brief Holds the learning rate of the exporter's one update. */
    constexpr double K_LEARNING_RATE = 0.5;

    /** @brief Holds the weight decay of the exporter's one update. */
    constexpr double K_WEIGHT_DECAY = 0.1;

    /** @brief Holds the gradient norm the exporter's one update clips to. */
    constexpr double K_MAX_GRADIENT_NORM = 0.5;

    /** @brief Holds N, the sequences of the exporter's training batch. */
    constexpr std::int64_t K_BATCH = 2;

    /** @brief Bounds the float32 error of a value of order one after the decoder. */
    constexpr double K_TOLERANCE = 1024.0 * TestSupport::unit_roundoff<float>();

    /** @brief Holds a decoder built from a model file, its state filled from a torch file. */
    struct Imported
    {
        Config::ModelSpec spec;               /**< @brief The parsed model file. */
        std::unique_ptr<NN::ModelGraph> model; /**< @brief The graph of the model. */
        std::unique_ptr<NN::ModelState> state; /**< @brief The imported parameters. */
        std::unique_ptr<Train::TracedStep> traced; /**< @brief The traced forward pass. */
    };

    /** @brief Returns the named tensor of reference.safetensors, row by row. */
    Result<std::vector<float>> reference(std::string_view name)
    {
        SA_TRY_ASSIGN(const IO::WeightSourceRegistry sources, Apps::compose_weight_sources());
        SA_TRY_ASSIGN(const std::unique_ptr<IO::WeightSource> source,
                      IO::open_weight_file(sources, K_REFERENCE / "reference.safetensors",
                                           IO::WeightSourceOptions{}));

        const auto tensors = source->tensors();
        for (std::size_t index = 0; index < tensors.size(); ++index)
        {
            if (tensors[index].name == name)
                return source->read_float32(index);
        }

        SA_FAIL_IF(true, StatusCode::InvalidDescription, "no reference tensor '{}'", name);
    }

    /** @brief Returns the named tensor of reference.safetensors as token ids. */
    Result<std::vector<TokenID>> reference_ids(std::string_view name)
    {
        SA_TRY_ASSIGN(const std::vector<float> values, reference(name));

        return std::vector<TokenID>(values.begin(), values.end());
    }

    /** @brief Provides the engine and imports the torch files through the import command. */
    class Medium_DecoderReference : public SaTest::EngineTest
    {
        protected:
            /**
             * @brief Imports @p weights into the model @p text describes by the map @p map.
             * @return The model and its state, or the first failure of the import or the load.
             */
            Result<Imported> import_model(std::string_view text, const char* weights,
                                          const char* map)
            {
                const std::filesystem::path model_path = scratch.path() / "model.json";
                const std::filesystem::path output =
                    scratch.path() / (std::string(weights) + ".sushi");
                std::filesystem::create_directories(scratch.path());
                std::ofstream(model_path, std::ios::binary) << text;

                SA_TRY_ASSIGN(const Apps::Registries registries, Apps::compose_registries());
                const Apps::WeightsImportRequest request{model_path, K_REFERENCE / weights,
                                                         K_REFERENCE / map, output,
                                                         IO::ExistingFiles::Replace};
                SA_TRY_ASSIGN(const Apps::WeightsImportReport report,
                              Apps::import_weights_file(request, registries));
                static_cast<void>(report);

                Imported made;
                SA_TRY_ASSIGN(made.spec, Config::load_model(model_path));
                SA_TRY_ASSIGN(NN::ModelGraph built,
                              NN::build_model(registries.nodes, made.spec));
                made.model = std::make_unique<NN::ModelGraph>(std::move(built));

                SA_TRY_ASSIGN(Train::TracedStep traced,
                              Train::build_evaluation_graph(
                                  *made.model, Shape{1, SaTest::K_DECODER_WINDOW},
                                  options_of(made.spec)));
                made.traced = std::make_unique<Train::TracedStep>(std::move(traced));

                SA_TRY_ASSIGN(NN::ModelState state,
                              NN::ModelState::create(*engine, *made.model));
                made.state = std::make_unique<NN::ModelState>(std::move(state));
                SA_TRY(IO::load_checkpoint(output, *made.state));

                return made;
            }

            /** @brief Returns the graph options of the model @p spec describes. */
            static Train::GraphOptions options_of(const Config::ModelSpec& spec)
            {
                Train::GraphOptions options;
                options.dtype = spec.input_dtype;

                return options;
            }

            /** @brief Returns the greedy tokens a generator continues the reference prompt by. */
            Result<std::vector<TokenID>> continue_prompt(Generation::Generator& generator)
            {
                SA_TRY_ASSIGN(const std::vector<TokenID> prompt, reference_ids("prompt"));
                SA_TRY_ASSIGN(const std::vector<TokenID> tokens, reference_ids("tokens"));

                const Generation::GreedySampler sampler;
                Generation::RandomGenerator random(0);
                std::vector<TokenID> made;
                SA_TRY(generator.generate(
                    SushiRuntime::span<const TokenID>(prompt.data(), prompt.size()),
                    static_cast<std::int64_t>(tokens.size()), sampler, random, made));

                return made;
            }

            /** @brief Holds the folder the model file and the imported weights go to, per case. */
            SaTest::ScratchDirectory scratch{
                ::testing::UnitTest::GetInstance()->current_test_info()->name()};
    };
} // namespace

/** @brief Tests that the first block of the imported decoder gives torch's values. */
TEST_F(Medium_DecoderReference, OneImportedBlockGivesTheValuesOfTorch)
{
    SA_ASSERT_OK_AND_ASSIGN(const Imported made,
                            import_model(K_ONE_BLOCK_MODEL, "decoder.safetensors",
                                         "block_name_map.json"));
    Graph::TensorPool pool(*engine);
    SA_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<Train::EvaluationStep> step,
        Train::EvaluationStep::make(backend(), *made.traced, *made.state, pool));
    SA_ASSERT_OK_AND_ASSIGN(const std::vector<TokenID> window, reference_ids("block_window"));
    SA_ASSERT_OK_AND_ASSIGN(const std::vector<float> expected, reference("block_output"));
    SA_ASSERT_OK_AND_ASSIGN(SushiBLAS::Tensor ids,
                            allocate_tensor(*engine, Shape{1, SaTest::K_DECODER_WINDOW},
                                            DType::Int32));
    SA_EXPECT_OK(write_elements(ids, std::vector<std::int32_t>(window.begin(), window.end())));

    SA_EXPECT_OK(step->run(ids));

    SA_ASSERT_OK_AND_ASSIGN(const SushiBLAS::Tensor* const output,
                            step->output(made.traced->outputs.all().front().first));
    SA_ASSERT_OK_AND_ASSIGN(const std::vector<float> values, read_elements<float>(*output));
    ASSERT_EQ(values.size(), expected.size());
    for (std::size_t index = 0; index < values.size(); ++index)
        EXPECT_NEAR(values[index], expected[index], K_TOLERANCE) << index;
}

/** @brief Tests that the window generator of the imported decoder gives torch's greedy tokens. */
TEST_F(Medium_DecoderReference, TheWindowGeneratorGivesTheTokensOfTorch)
{
    SA_ASSERT_OK_AND_ASSIGN(const Imported made,
                            import_model(SaTest::K_DECODER_MODEL, "decoder.safetensors",
                                         "name_map.json"));
    Graph::TensorPool pool(*engine);
    SA_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<Train::EvaluationStep> step,
        Train::EvaluationStep::make(backend(), *made.traced, *made.state, pool));
    SA_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<Generation::WindowGenerator> generator,
        Generation::WindowGenerator::make(*engine, *step,
                                          made.traced->outputs.all().front().first));
    SA_ASSERT_OK_AND_ASSIGN(const std::vector<TokenID> expected, reference_ids("tokens"));

    SA_ASSERT_OK_AND_ASSIGN(const std::vector<TokenID> generated, continue_prompt(*generator));

    EXPECT_EQ(generated, expected);
}

/** @brief Tests that the cached generator of the imported decoder gives torch's greedy tokens. */
TEST_F(Medium_DecoderReference, TheCachedGeneratorGivesTheTokensOfTorch)
{
    SA_ASSERT_OK_AND_ASSIGN(const Imported made,
                            import_model(SaTest::K_DECODER_MODEL, "decoder.safetensors",
                                         "name_map.json"));
    SA_ASSERT_OK_AND_ASSIGN(const Train::TracedStep one,
                            Train::build_incremental_graph(*made.model, Shape{1, 1},
                                                           options_of(made.spec)));
    Graph::TensorPool pool(*engine);
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Train::EvaluationStep> step,
                            Train::EvaluationStep::make(backend(), one, *made.state, pool));
    const Generation::CachedStepLeaves leaves{
        Language::Blocks::K_POSITION_LEAF, Language::Blocks::K_ATTENTION_MASK_LEAF,
        Language::Blocks::K_MASKED_ATTENTION_SCORE,
        Generation::RingStepLeaves{Language::Blocks::K_CACHE_SLOT_LEAF,
                                   Language::Blocks::K_ROTARY_COSINE_LEAF,
                                   Language::Blocks::K_ROTARY_SINE_LEAF,
                                   &Language::Blocks::write_rotary_row}};
    SA_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<Generation::CachedGenerator> generator,
        Generation::CachedGenerator::make(*engine, *step, one.outputs.all().front().first,
                                          leaves));
    SA_ASSERT_OK_AND_ASSIGN(const std::vector<TokenID> expected, reference_ids("tokens"));

    SA_ASSERT_OK_AND_ASSIGN(const std::vector<TokenID> generated, continue_prompt(*generator));

    EXPECT_EQ(generated, expected);
}

/** @brief Tests that one clipped, decayed SGD update gives torch's loss and torch's weights. */
TEST_F(Medium_DecoderReference, OneUpdateGivesTheLossAndTheWeightsOfTorch)
{
    SA_ASSERT_OK_AND_ASSIGN(const Imported made,
                            import_model(SaTest::K_DECODER_MODEL, "decoder.safetensors",
                                         "name_map.json"));
    SA_ASSERT_OK_AND_ASSIGN(const Imported updated,
                            import_model(SaTest::K_DECODER_MODEL, "updated.safetensors",
                                         "name_map.json"));
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Language::Training::NextTokenObjective>
                                objective,
                            Language::Training::NextTokenObjective::make(
                                K_BATCH, SaTest::K_DECODER_WINDOW,
                                SaTest::K_DECODER_VOCABULARY));
    SA_ASSERT_OK_AND_ASSIGN(Train::TrainingGraph built,
                            Train::build_training_graph(
                                *made.model, *objective,
                                Shape{K_BATCH, SaTest::K_DECODER_WINDOW},
                                options_of(made.spec)));
    Graph::TensorPool pool(*engine);
    SA_ASSERT_OK_AND_ASSIGN(std::vector<Optim::ParameterSlot> slots,
                            Train::bind_parameters(backend(), built, *made.state, pool));
    Optim::SGDOptions options;
    options.learning_rate = K_LEARNING_RATE;
    options.weight_decay = K_WEIGHT_DECAY;
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Optim::SGD> optimizer,
                            Optim::SGD::make(backend(), slots, options));
    SA_EXPECT_OK(optimizer->enable_gradient_clip(K_MAX_GRADIENT_NORM));
    SA_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Train::TrainingStep> step,
                            Train::TrainingStep::make(backend(), built.graph, pool, *optimizer,
                                                      {}));
    SA_ASSERT_OK_AND_ASSIGN(const std::vector<TokenID> inputs, reference_ids("train_inputs"));
    SA_ASSERT_OK_AND_ASSIGN(const std::vector<TokenID> labels, reference_ids("train_targets"));
    SA_ASSERT_OK_AND_ASSIGN(const std::vector<float> loss, reference("loss"));
    SA_EXPECT_OK(write_elements(pool.tensor(built.spec.inputs),
                                std::vector<std::int32_t>(inputs.begin(), inputs.end())));
    std::vector<std::int32_t> targets(labels.size());
    SA_EXPECT_OK(Language::Training::fill_next_token_targets(
        SushiRuntime::span<const std::int32_t>(labels.data(), labels.size()),
        SaTest::K_DECODER_VOCABULARY,
        SushiRuntime::span<std::int32_t>(targets.data(), targets.size())));
    SA_EXPECT_OK(write_elements(pool.tensor(built.spec.targets), targets));

    SA_EXPECT_OK(step->run());

    SA_ASSERT_OK_AND_ASSIGN(const std::vector<float> measured,
                            read_elements<float>(pool.tensor(built.spec.loss)));
    EXPECT_NEAR(measured.front(), loss.front(), K_TOLERANCE * loss.front());
    for (const NN::StateEntry& entry : made.state->entries())
    {
        SA_ASSERT_OK_AND_ASSIGN(SushiBLAS::Tensor* const trained,
                                made.state->tensor(entry.name));
        SA_ASSERT_OK_AND_ASSIGN(SushiBLAS::Tensor* const wanted,
                                updated.state->tensor(entry.name));
        SA_ASSERT_OK_AND_ASSIGN(const std::vector<float> values,
                                read_elements<float>(*trained));
        SA_ASSERT_OK_AND_ASSIGN(const std::vector<float> expected,
                                read_elements<float>(*wanted));
        ASSERT_EQ(values.size(), expected.size()) << entry.name;
        for (std::size_t index = 0; index < values.size(); ++index)
            EXPECT_NEAR(values[index], expected[index], K_TOLERANCE)
                << entry.name << ' ' << index;
    }
}
