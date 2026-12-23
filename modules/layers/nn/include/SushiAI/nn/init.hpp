/**************************************************************************/
/* init.hpp                                                               */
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
 * @file init.hpp
 * @brief Declares parameter initialization schemes and fan-in calculation helpers.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiBLAS/random/random.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/nn/model_state.hpp>
#include <SushiAI/nn/module.hpp>

namespace SushiAI
{
    class ExecutionBackend;

    namespace NN
    {
        /**
         * @enum Nonlinearity
         * @brief The activation a layer feeds, which sets its initialisation gain.
         */
        enum class Nonlinearity : std::uint8_t
        {
            Linear,     /**< No activation, or an identity one. */
            Tanh,       /**< Hyperbolic tangent. */
            ReLU,       /**< Rectified linear unit; also GELU and SiLU in practice. */
            LeakyReLU, /**< Leaky rectified linear unit. */
            Sigmoid,    /**< Logistic sigmoid. */
        };

        /**
         * @brief The variance-preserving gain for @p nonlinearity.
         * @param nonlinearity Which activation follows the layer.
         * @param negative_slope The leaky-ReLU slope; ignored otherwise.
         * @return The multiplicative gain; always positive.
         */
        double calculate_gain(Nonlinearity nonlinearity, double negative_slope = 0.01) noexcept;

        /**
         * @brief Records a fill of @p tensor with @p value.
         * @param random The view that records the fill and draws the numbers from its stream.
         * @return Success, or the seam's failure of the recording.
         */
        [[nodiscard]] Status constant(SushiBLAS::RandomOps& random, SushiBLAS::Tensor& tensor,
                                      double value) noexcept;

        /**
         * @brief Records a fill of @p tensor from N(0, deviation^2).
         * @param random The view that records the fill and draws the numbers from its stream.
         * @return Success, InvalidDescription for a deviation that is not positive and
         *         finite, or the seam's failure of the recording.
         */
        [[nodiscard]] Status normal(SushiBLAS::RandomOps& random, SushiBLAS::Tensor& tensor,
                                    double deviation) noexcept;

        /**
         * @brief Records a fill of @p tensor from N(0, (gain / sqrt(fan_in))^2).
         * @param random The view that records the fill and draws the numbers from its stream.
         * @param fan_in Inputs feeding one output unit; must be positive.
         * @return Success, InvalidDescription for a fan-in that is not positive, or the seam's
         *         failure of the recording.
         */
        [[nodiscard]] Status kaiming_normal(SushiBLAS::RandomOps& random, SushiBLAS::Tensor& tensor,
                                            int64_t fan_in, double gain) noexcept;

        /**
         * @brief Records a fill of @p tensor uniformly on [-b, b] with b = gain * sqrt(3 / fan_in).
         * @param random The view that records the fill and draws the numbers from its stream.
         * @param fan_in Inputs feeding one output unit; must be positive.
         * @return Success, InvalidDescription for a fan-in that is not positive, or the seam's
         *         failure of the recording.
         */
        [[nodiscard]] Status kaiming_uniform(SushiBLAS::RandomOps& random,
                                             SushiBLAS::Tensor& tensor, int64_t fan_in,
                                             double gain) noexcept;

        /**
         * @brief Records a fill of @p tensor from N(0, (gain * sqrt(2 / (fan_in + fan_out)))^2).
         * @param fan_in Inputs feeding one output unit.
         * @param fan_out Outputs one input unit feeds; the two fans must sum to a positive value.
         * @return Success, InvalidDescription when the fans do not sum to a positive value, or
         *         the seam's failure of the recording.
         */
        [[nodiscard]] Status xavier_normal(SushiBLAS::RandomOps& random, SushiBLAS::Tensor& tensor,
                                           int64_t fan_in, int64_t fan_out, double gain) noexcept;

        /**
         * @brief Records a uniform fill of @p tensor on [-a, a].
         * @param fan_in Inputs feeding one output unit.
         * @param fan_out Outputs one input unit feeds; the two fans must sum to a positive value.
         * @param gain Scales the bound: a = gain * sqrt(6 / (fan_in + fan_out)).
         * @return Success, InvalidDescription when the fans do not sum to a positive value, or
         *         the seam's failure of the recording.
         */
        [[nodiscard]] Status xavier_uniform(SushiBLAS::RandomOps& random, SushiBLAS::Tensor& tensor,
                                            int64_t fan_in, int64_t fan_out, double gain) noexcept;

        /**
         * @brief Records a fill of @p tensor with zeros.
         * @param random The view that records the fill.
         * @return Success, or the seam's failure of the recording.
         */
        [[nodiscard]] Status zeros(SushiBLAS::RandomOps& random, SushiBLAS::Tensor& tensor) noexcept;

        /**
         * @brief Records a fill of @p tensor from N(0, deviation^2) cut at two deviations.
         * @return Success, InvalidDescription for a deviation that is not positive and
         *         finite, or the seam's failure of the recording.
         */
        [[nodiscard]] Status truncated_normal(SushiBLAS::RandomOps& random,
                                              SushiBLAS::Tensor& tensor, double deviation) noexcept;

        /**
         * @brief Records a (semi-)orthogonal fill of @p tensor, read as a matrix of its first
         *        extent against the product of the others, scaled by @p gain.
         * @return Success, InvalidDescription for a tensor of fewer than two extents or a gain
         *         that is not positive and finite, or the seam's failure of the recording.
         */
        [[nodiscard]] Status orthogonal(SushiBLAS::RandomOps& random, SushiBLAS::Tensor& tensor,
                                        double gain) noexcept;

        /**
         * @brief Returns the bias at which a sigmoid output equals @p prior.
         * @return -log((1 - prior) / prior), or InvalidDescription unless prior is within (0, 1).
         */
        [[nodiscard]] Result<double> prior_probability_bias(double prior) noexcept;

        /**
         * @enum InitFamily
         * @brief Which variance rule to apply to weights.
         */
        enum class InitFamily : std::uint8_t
        {
            Kaiming,         /**< Scale by fan-in; the right default for a rectifier stack. */
            Xavier,          /**< Scale by both fans; the right default for tanh or sigmoid. */
            TruncatedNormal, /**< One stated deviation, cut at two of them. */
            Orthogonal,      /**< (Semi-)orthogonal matrices at the activation's gain. */
        };

        /**
         * @struct InitPolicy
         * @brief How a whole model is initialised.
         */
        struct InitPolicy
        {
            /** @brief Which variance rule the weights follow. */
            InitFamily family = InitFamily::Kaiming;

            /** @brief The activation the hidden layers feed. */
            Nonlinearity nonlinearity = Nonlinearity::ReLU;

            /** @brief Draw uniformly rather than normally. */
            bool uniform = false;

            /** @brief The leaky-ReLU slope, when that is the nonlinearity. */
            double negative_slope = 0.01;

            /** @brief Zero the last fan-scaled entry. */
            bool zero_final_layer = true;

            /** @brief The Philox seed; the same seed gives the same weights. */
            std::uint64_t seed = 0x51757368'69414921ull;

            /** @brief The deviation of the TruncatedNormal family. */
            double deviation = 0.02;

            /** @brief The residual blocks L; above 0, residual projections scale by 1/sqrt(2L). */
            std::int64_t residual_depth = 0;

            /** @brief Zero the scale that ends each residual branch, so a block starts as I. */
            bool zero_residual_norm = false;

            /** @brief Above 0, the last fan-scaled layer's bias starts at this output prior. */
            double head_prior_probability = 0.0;
        };

        namespace Detail
        {
            /**
             * @brief Records the initial fill of the tensor of @p entry through @p random.
             * @param entry Its fill, fans and layout; a stated fill is taken before the zeroing.
             * @param is_final_layer True if the tensor belongs to the final classifier layer.
             * @return Success, or the failure of the fill it records.
             */
            [[nodiscard]] Status apply_initializer(SushiBLAS::RandomOps& random,
                                                   SushiBLAS::Tensor& tensor,
                                                   const StateEntry& entry,
                                                   const InitPolicy& policy, bool is_final_layer);
        }

        /**
         * @brief Records the initial fill of every entry of @p state and runs it on @p backend.
         * @param state The state whose entries were listed by ModelState::create().
         * @param policy How the fills are drawn and which entry is zeroed.
         * @return Success; InvalidDescription for a negative residual depth, a residual key over
         *         a state with no parameter marked for it, or a head prior with no bias to set;
         *         or the failure of a fill or of the run.
         */
        [[nodiscard]] Status initialize(ExecutionBackend& backend, ModelState& state,
                                        const InitPolicy& policy = {}) noexcept;

    } // namespace NN
} // namespace SushiAI
