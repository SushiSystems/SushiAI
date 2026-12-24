/**************************************************************************/
/* yolox_loss_terms.hpp                                                   */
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
 * @file yolox_loss_terms.hpp
 * @brief Declares YoloxLossTerms, the loss of a YOLOX step and its terms as numbers.
 * @author Mustafa Garip
 */

#pragma once

namespace SushiAI::Vision::Training
{
    /** @brief Holds the loss and its terms, each divided by the foreground count. */
    struct YoloxLossTerms
    {
        double total = 0.0;      /**< box_gain * box + objectness + classes + l1. */
        double box = 0.0;        /**< Sum of 1 - IoU^2 over the matched cells. */
        double objectness = 0.0; /**< Objectness cross entropy over every cell. */
        double classes = 0.0;    /**< Class cross entropy over the matched cells. */
        double l1 = 0.0;         /**< L1 of the raw boxes; 0 until the last epochs. */
    };

} // namespace SushiAI::Vision::Training
