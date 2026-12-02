# Copyright (c) OpenMMLab. All rights reserved.
"""Model-format request reconciliation for compressed-tensors checkpoints."""

import pytest

from lmdeploy import turbomind

if not turbomind.is_available():
    pytest.skip('TurboMind is not built', allow_module_level=True)

from lmdeploy.turbomind.converter import _validate_model_format_request  # noqa: E402


def test_fp8_alias_accepts_only_float_quantized_compressed_tensors():
    _validate_model_format_request('fp8', 'compressed-tensors', 'float-quantized')

    for ct_format in ('pack-quantized', 'nvfp4-pack-quantized'):
        with pytest.raises(ValueError, match='mismatched quant method'):
            _validate_model_format_request('fp8', 'compressed-tensors', ct_format)


def test_direct_model_format_request_still_matches_quant_method():
    _validate_model_format_request('compressed-tensors', 'compressed-tensors', 'pack-quantized')
    _validate_model_format_request(None, 'compressed-tensors', 'nvfp4-pack-quantized')
