# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# 设备数量，默认值为：8
N ?= 8
SCRIPT = allreduce_aclgraph_demo.py

# Default target: Python 示例无需编译
all:
	@echo "Nothing to build for this Python example. Run 'make run N=<device count>' to execute it."

# Run the sample with torchrun (one process per device)
run:
	torchrun --nproc_per_node=$(N) $(SCRIPT)

# Alias of run, keeping the same target name as the C++ examples
test: run

# Clean build artifacts
clean:
	rm -rf __pycache__

# Help
help:
	@echo ""
	@echo "HCCL Example: AllReduce capture and replay with ACL Graph (torch_npu)"
	@echo "====================================================================="
	@echo ""
	@echo "This example shows how to capture torch.distributed all_reduce into an"
	@echo "ACL Graph through torch.npu.NPUGraph and replay it multiple times."
	@echo ""
	@echo "Requires torch + torch_npu and CANN >= 8.5."
	@echo ""
	@echo "Targets:"
	@echo "  all       - No-op (Python example, nothing to build)"
	@echo "  run       - Run with torchrun (N = number of devices, default 8)"
	@echo "  test      - Alias of run"
	@echo "  clean     - Remove Python cache artifacts"
	@echo "  help      - Show this help"
	@echo ""

.PHONY: all run test clean help
