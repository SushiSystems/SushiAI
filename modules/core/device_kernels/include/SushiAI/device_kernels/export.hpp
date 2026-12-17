/**************************************************************************/
/* export.hpp                                                             */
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
 * @file export.hpp
 * @brief Defines SA_DEVICE_API for symbols exported by the sushiai_device shared library.
 * @author Mustafa Garip
 */

#pragma once

/**
 * @brief Exports a symbol from sushiai_device when SUSHIAI_BUILDING_DEVICE is defined, or imports
 *        it into every host caller.
 */
#if defined(_WIN32) || defined(__CYGWIN__)
  #ifdef SUSHIAI_BUILDING_DEVICE
    #define SA_DEVICE_API __declspec(dllexport)
  #else
    #define SA_DEVICE_API __declspec(dllimport)
  #endif
#else
  #define SA_DEVICE_API __attribute__((visibility("default")))
#endif
