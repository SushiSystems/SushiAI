/**************************************************************************/
/* margin_terms.hpp                                                       */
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
 * @file margin_terms.hpp
 * @brief Declares the terms of the cosine margin losses.
 * @author Mustafa Garip
 */

#pragma once

#include <memory>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/train/class_terms.hpp>

namespace SushiAI
{
    namespace Train
    {
        /**
         * @brief Returns CosFace terms: cross entropy of @p scale times the cosines, with
         *        @p margin taken off the target's cosine (Wang et al., 2018).
         * @param scale Finite and above 0.
         * @param margin Finite, at least 0 and below 2.
         * @return The terms, or InvalidDescription for a value out of range.
         */
        [[nodiscard]] Result<std::unique_ptr<const ClassTerms>> make_additive_margin_terms(
            double scale, double margin) noexcept;

        /**
         * @brief Returns ArcFace terms: cross entropy of @p scale times the cosines, with the
         *        target's angle widened by @p margin radians (Deng et al., 2019).
         * @param scale Finite and above 0.
         * @param margin Finite, at least 0 and below pi / 2.
         * @return The terms, or InvalidDescription for a value out of range.
         */
        [[nodiscard]] Result<std::unique_ptr<const ClassTerms>> make_angular_margin_terms(
            double scale, double margin) noexcept;

    } // namespace Train
} // namespace SushiAI
