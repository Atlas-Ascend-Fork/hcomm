# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. Please do not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Version pinning for hcomm4py: which headers this binding was built against.

Mirrors nccl4py's governance action ("bindings are generated from NCCL x.y.z
headers"): the binding declares the HCCL header set it was registered against,
so header/runtime mismatches degrade to a clear warning instead of silent
misbehaviour.

Update BUILT_AGAINST_HCCL whenever the header scan baseline changes:
run ``python tools/check_api_sync.py --update-baseline`` and bump the value
to the toolkit version whose headers were used.
"""

from __future__ import annotations

HCOMM4PY_VERSION = "0.1.0"

# HCCL toolkit version whose headers this binding was registered against.
# The headers themselves ship only HCCL_COMM_CONFIG_VERSION (config ABI, 12
# at the time of writing); the toolkit version must be recorded here.
BUILT_AGAINST_HCCL = "9.2"

# Config ABI facts mirrored from hccl_types.h. These are *facts recorded
# at binding time*; the authoritative runtime constants live in
# hcomm4py.types (HCCL_COMM_CONFIG_VERSION_MAX etc.) and the offsetof
# probe keeps the layout honest. If they drift apart the probe goes red.
BUILT_AGAINST_CONFIG_VERSION = 12
BUILT_AGAINST_COMM_CONFIG_BYTES = 2304
