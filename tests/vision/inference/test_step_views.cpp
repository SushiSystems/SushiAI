/**************************************************************************/
/* test_step_views.cpp                                                    */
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
 * @file test_step_views.cpp
 * @brief Tests the view detector and scorer that run a compiled model at one input size.
 * @author Mustafa Garip
 */

#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <SushiRuntime/core/span.hpp>
#include <SushiAI/engine_fixture/engine_test.hpp>
#include <SushiAI/failure_expectations/status_expectations.hpp>
#include <SushiAI/io/checkpoint.hpp>
#include <SushiAI/scratch_files/scratch_directory.hpp>
#include <SushiAI/vision/inference/anchor_detection_decoder.hpp>
#include <SushiAI/vision/inference/step_views.hpp>
#include "detector_files.hpp"

using namespace SushiAI;
using Vision::Imaging::ImageSize;
using Vision::Inference::ViewModel;

namespace
{
    /** @brief Holds the small anchor detector of detector_files.hpp, loaded. */
    struct Loaded
    {
        Config::ModelSpec spec;                /**< The model file. */
        NN::NodeRegistry nodes;                /**< The rows the model is built from. */
        std::optional<NN::ModelGraph> graph;   /**< The built model. */
        std::optional<NN::ModelState> state;   /**< Its saved weights, loaded. */
    };

    /** @brief Writes the detector under @p scratch and loads it into @p loaded. */
    Status load(ExecutionBackend& backend, const Test::ScratchDirectory& scratch, Loaded& loaded)
    {
        const auto model = scratch.path() / "model.json";
        const auto weights = scratch.path() / "weights.sushi";
        SA_TRY(Test::write_detector(backend, model, weights));
        SA_TRY_ASSIGN(loaded.spec, Config::load_model(model));
        SA_TRY(NN::register_layers(loaded.nodes));
        SA_TRY(Vision::register_nodes(loaded.nodes));
        SA_TRY_ASSIGN(NN::ModelGraph graph, NN::build_model(loaded.nodes, loaded.spec));
        loaded.graph.emplace(std::move(graph));
        SA_TRY_ASSIGN(const Shape batch, Train::batch_shape(1, loaded.spec.input_shape));
        SA_TRY_ASSIGN(const Train::TracedStep traced,
                      Train::build_evaluation_graph(*loaded.graph, batch, Train::GraphOptions{}));
        SA_TRY_ASSIGN(NN::ModelState state,
                      NN::ModelState::create(backend.engine(), *loaded.graph));
        loaded.state.emplace(std::move(state));
        return IO::load_checkpoint(weights, *loaded.state);
    }

    /** @brief Gives each case an engine on the shared test runtime. */
    class Medium_StepViews : public Test::EngineTest
    {

    };
} // namespace

/** @brief Tests that a detector compiled at twice the model's size boxes every image. */
TEST_F(Medium_StepViews, DetectorRunsTheModelAtItsOwnSize)
{
    const ::SushiAI::Test::ScratchDirectory scratch("sushiai_step_views_detect");
    Loaded loaded;
    SA_EXPECT_OK(load(backend(), scratch, loaded));
    const ViewModel model{backend(), *loaded.graph, *loaded.state, loaded.spec, 2};
    Vision::Inference::DetectOptions options;
    options.score_threshold = 0.0f;
    SA_ASSERT_OK_AND_ASSIGN(
        const auto view,
        Vision::Inference::make_step_view_detector(
            model, ImageSize{32, 32}, Vision::Inference::make_anchor_detection_decoder(),
            options));
    const std::vector<float> images(2 * 32 * 32 * 3, 0.5f);
    std::vector<std::vector<float>> rows;

    SA_EXPECT_OK(view->detect({images.data(), images.size()}, rows));

    EXPECT_TRUE(view->input_size() == (ImageSize{32, 32}));
    ASSERT_EQ(rows.size(), 2u);
    EXPECT_EQ(rows[0], rows[1]);
}

/** @brief Tests that a scorer reads the map and the classes of its output at its size. */
TEST_F(Medium_StepViews, ScorerReadsTheMapOfItsSize)
{
    const ::SushiAI::Test::ScratchDirectory scratch("sushiai_step_views_score");
    Loaded loaded;
    SA_EXPECT_OK(load(backend(), scratch, loaded));
    const ViewModel model{backend(), *loaded.graph, *loaded.state, loaded.spec, 1};
    SA_ASSERT_OK_AND_ASSIGN(
        const auto view,
        Vision::Inference::make_step_view_scorer(model, ImageSize{32, 32}, "head.0"));
    const std::vector<float> images(32 * 32 * 3, 0.5f);
    std::vector<float> logits;

    SA_EXPECT_OK(view->score({images.data(), images.size()}, logits));

    EXPECT_TRUE(view->map_size() == (ImageSize{16, 16}));
    EXPECT_EQ(view->classes(), 14);
    EXPECT_EQ(logits.size(), 16u * 16u * 14u);
}

/** @brief Tests that images of another size than the view's are refused. */
TEST_F(Medium_StepViews, RefusesImagesOfAnotherSize)
{
    const ::SushiAI::Test::ScratchDirectory scratch("sushiai_step_views_refuse");
    Loaded loaded;
    SA_EXPECT_OK(load(backend(), scratch, loaded));
    const ViewModel model{backend(), *loaded.graph, *loaded.state, loaded.spec, 1};
    SA_ASSERT_OK_AND_ASSIGN(
        const auto view,
        Vision::Inference::make_step_view_scorer(model, ImageSize{16, 16}, "head.0"));
    const std::vector<float> images(8 * 8 * 3, 0.0f);
    std::vector<float> logits;

    SA_EXPECT_FAILURE(view->score({images.data(), images.size()}, logits),
                      StatusCode::InvalidDescription, "a view reads");
}
