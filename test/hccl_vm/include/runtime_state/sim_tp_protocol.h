/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SIM_TP_PROTOCOL_H
#define SIM_TP_PROTOCOL_H

#include "runtime_state/db_sim_runner_ops.h"

namespace sim::runtime {

inline bool ResolveJettyTpProtocol(const RaJetty& jetty, uint8_t& protocol)
{
    auto local = Db::GetById<RaTp>(jetty.local_tp_handle);
    auto peer = Db::GetById<RaTp>(jetty.peer_tp_handle);
    auto context = Db::GetById<RaContext>(jetty.ctx_handle);
    auto peerContext = Db::GetById<RaContext>(jetty.tp_import_ctx);
    if (!local.ok() || !peer.ok() || !context.ok() || !peerContext.ok() || local->status != 1U || peer->status != 1U
        || local->ctx_handle != jetty.ctx_handle || peer->ctx_handle != jetty.tp_import_ctx
        || local->local_endpoint_id != context->endpoint_id || local->remote_endpoint_id != jetty.peer_endpoint_id
        || peerContext->endpoint_id != jetty.peer_endpoint_id || peer->local_endpoint_id != local->remote_endpoint_id
        || peer->remote_endpoint_id != local->local_endpoint_id || local->protocol != peer->protocol) {
        return false;
    }
    if (local->protocol != HcclSim::HIXL_CTP_PROTOCOL) {
        return false;
    }
    auto localEndpoint = Db::GetById<EndPoint>(local->local_endpoint_id);
    auto peerEndpoint = Db::GetById<EndPoint>(local->remote_endpoint_id);
    if (!localEndpoint.ok() || !peerEndpoint.ok() || localEndpoint->is_uboe || peerEndpoint->is_uboe) {
        return false;
    }
    protocol = local->protocol;
    return true;
}
} // namespace sim::runtime

#endif
