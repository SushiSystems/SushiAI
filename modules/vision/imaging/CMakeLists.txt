# CMakeLists.txt
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.

# imaging: the image type, its transforms and the augmentation pipeline.

sushiai_add_module(NAME imaging TIER vision
    SOURCES
        source/affine.cpp
        source/affine_nearest.cpp
        source/bilinear.cpp
        source/boxes.cpp
        source/darknet_augment.cpp
        source/darknet_letterbox.cpp
        source/darknet_resize.cpp
        source/dataset_partners.cpp
        source/flip.cpp
        source/gray.cpp
        source/hsv.cpp
        source/fit_transform.cpp
        source/image.cpp
        source/label_set.cpp
        source/labels.cpp
        source/letterbox.cpp
        source/adjustments.cpp
        source/augmix_transform.cpp
        source/magnitude_policy_transform.cpp
        source/one_of_pixel_transform.cpp
        source/policy_operations.cpp
        source/affine_transform.cpp
        source/clahe_transform.cpp
        source/color_jitter_transform.cpp
        source/gaussian_blur_transform.cpp
        source/grayscale_transform.cpp
        source/mosaic9_transform.cpp
        source/partner_mixup_transform.cpp
        source/motion_blur_transform.cpp
        source/sensor_noise_transform.cpp
        source/sharpness_transform.cpp
        source/tone_tables.cpp
        source/tone_transform.cpp
        source/aspect_pad_transform.cpp
        source/channel_means.cpp
        source/coarse_dropout_transform.cpp
        source/crop.cpp
        source/elastic_transform.cpp
        source/full_affine_transform.cpp
        source/gaussian_kernel.cpp
        source/grid_mask_transform.cpp
        source/outline_bounds.cpp
        source/min_iou_crop_transform.cpp
        source/object_centric_crop_transform.cpp
        source/random_erasing_transform.cpp
        source/random_resized_crop_transform.cpp
        source/resample.cpp
        source/rot90_transform.cpp
        source/vertical_flip_transform.cpp
        source/visible_object.cpp
        source/warp.cpp
        source/flip_transform.cpp
        source/hsv_transform.cpp
        source/mosaic.cpp
        source/mosaic_transform.cpp
        source/sample_loading.cpp
        source/transform_chain.cpp
        source/reference_order.cpp
        source/polygon.cpp
        source/random.cpp
        source/raw_cache.cpp
        source/rectangle.cpp
        source/resize.cpp
    PUBLIC_DEPENDS failure hash
    PRIVATE_DEPENDS seam)
