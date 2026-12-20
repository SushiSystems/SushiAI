/**************************************************************************/
/* rate_find_program.hpp                                                  */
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
 * @file rate_find_program.hpp
 * @brief Declares the range test of a training file, as `sushiai lr-find` runs and prints it.
 * @author Mustafa Garip
 * @see docs/guides/FINDING_A_LEARNING_RATE.md
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <optional>
#include <string>
#include <string_view>

#include <SushiAI/config/train_config.hpp>
#include <SushiAI/execution/execution.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/train/loss_curve.hpp>
#include <SushiAI/train/lr_finder.hpp>
#include <SushiAI/train/rate_sweep.hpp>

namespace SushiAI
{
    namespace Apps
    {
        /** @brief Holds what the range test of a training file found. */
        struct RateFindOutcome
        {
            Train::SweepCurve curve;                         /**< The points of the sweep. */
            std::optional<Train::RateSuggestion> suggestion; /**< Empty when none is made. */
            std::string unsuggested;                         /**< Why none is made. */
            std::size_t compile_count = 0;                   /**< The compiles of the step. */
            std::int64_t learnable_scalars = 0;              /**< The scalars the step trains. */
            std::string weights;                             /**< Where the sweep started. */
            std::string objective;                           /**< The objective's name. */
            std::string data;                                /**< The data and its batches. */
        };

        /**
         * @brief Returns the file a range test builds from @p spec: the same model, data,
         *        objective, optimizer and start, with no file written and no run state.
         * @return @p spec without its average, validation, watchers, sinks and checkpoints; a
         *         "resume" becomes the "weights" the sweep starts from.
         */
        [[nodiscard]] Config::TrainSpec sweep_spec(const Config::TrainSpec& spec);

        /**
         * @brief Checks that @p spec is a file a range test can run, before anything is built.
         * @return Unsupported for a file with a cluster section, or what
         *         Config::check_start() refuses.
         */
        [[nodiscard]] Status check_rate_find_file(std::string_view origin,
                                                  const Config::TrainSpec& spec);

        /**
         * @brief Runs the range test of a parsed training file and leaves no file behind.
         * @param origin What to call the file in a diagnostic.
         * @param spec The parsed file, its paths already resolved.
         * @return The outcome; InvalidDescription for a sweep check_rate_sweep() refuses;
         *         what check_rate_find_file() refuses; Unsupported for an objective that
         *         trains through a step of its own; or the first failure of a build or a step.
         */
        [[nodiscard]] Result<RateFindOutcome> find_rate_of_file(
            std::string_view origin, const Config::TrainSpec& spec, ExecutionBackend& backend,
            const Train::RateSweepOptions& sweep);

        /**
         * @brief Writes the header, one line a point and the suggestion of @p outcome.
         * @param origin What the header calls the training file.
         */
        void print_rate_find(std::ostream& out, std::string_view origin,
                             const Config::TrainSpec& spec,
                             const Train::RateSweepOptions& sweep,
                             const RateFindOutcome& outcome);
    } // namespace Apps
} // namespace SushiAI
