# RootInfo Layer Selection Verification Protocol

This document describes the layer selection trailer used by `rank_info_detect` during single-root RootInfo initialization, compatibility with older peers, and how the root broadcasts verification failures.

## Feature Description

During single-root RootInfo initialization, each rank resolves its layer selection against its local topology. If the configuration structure is invalid or the expression used by this rank is malformed (for example, `"x"`), the initialization call returns `HCCL_E_PARA` before the rank sends its report.

If any rank sets a valid `HCCL_LOGIC_SUPERPOD_ID`, the root ignores all explicit layer selection requests and logs one `WARNING` if there are any. Each non-root rank that requested layer selection also logs a `WARNING` with its ignored expression. With a valid ID, these requests are still ignored if the communicator has only one rank or the topology prevents a split into logical SuperPoDs. A request for an unavailable layer or one that would leave no layers does not cause initialization to fail.

If no rank has a valid logical SuperPoD ID and any rank selects layers explicitly, the root checks that every member supports verification and that all members allow the same set of layers. The comparison uses the effective layer mask. For example, both `0,2` and `2,0` resolve to `0x05`.

## Directory Description

| File | Role in the layer selection protocol |
| --- | --- |
| `root_handle_v2.h` | Defines `NetLayerCheckInfo`, trailer serialization and parsing, and the mask consistency check. |
| `rank_info_detect_client.cc` | Prepares and sends the local report, then receives and verifies the root's reply. |
| `rank_info_detect_service.cc` | Stores reports by rank ID and computes the result for the communicator. |
| `rank_info_dispatcher.cc` | Appends the result to the global rank table when required and broadcasts the reply to connected members. |

## Flow Description

```mermaid
sequenceDiagram
    participant C as RankInfoDetectClient
    participant S as RankInfoDetectService
    participant D as RankInfoDispatcher
    C->>C: PrepareNetLayerCheck
    C->>S: SendLocalRankTable
    S->>S: ParseRankTable
    S->>D: BroadcastRankTable
    D->>S: GetNetLayerCheckResult
    S-->>D: NetLayerCheckInfo
    D-->>C: RankTableInfo + step + rootRankId + failedAgentIdList [+ NetLayerCheckInfo]
    C->>C: VerifyNetLayerConsistency
```

1. The client determines the candidate layers from its rank's topology and resolves the effective layer mask. A V1 client appends its report, including the local result, after the local rank table and `step`.
2. The service records each report by rank ID. If a selection trailer fails to parse, the service records the error and continues collecting reports so that the other members can receive the same failure.
3. When all reports succeed and use defaults, candidate layers may differ across ranks and the root omits the reply trailer. When logical SuperPoD IDs override a layer selection request, the root retains the logical SuperPoD IDs in the broadcast and omits the reply trailer. If explicit selection applies or verification fails, it appends the summary trailer after the global rank table, `step`, `rootRankId` and `failedAgentIdList`.
4. The client returns the broadcast error code if verification failed. If the root confirms an explicit selection, the client checks its local mask against the summary mask.

## Data Description

The V1 trailer contains five consecutive `u32` values, totaling 20 bytes, in the order shown below.

| Field | Meaning |
| --- | --- |
| `MAGIC` | Fixed marker `0x4e4c5331`. |
| `version` | V1 has wire value 1. Decoding an empty trailer sets the in-memory version to 0. |
| `explicitSelection` | A member reports 0 for defaults and 1 for explicit selection. In a successful summary, this is 1 only if explicit selection applies. It is 0 when logical SuperPoD IDs override the request. |
| `layers` | The low eight bits represent layer IDs 0 through 7. After successful explicit selection, the summary contains the effective layer mask shared by all ranks. |
| `result` | The report carries the local result and the reply carries the communicator-wide result. Valid values are `HCCL_SUCCESS`, `HCCL_E_PARA` and `HCCL_E_NOT_SUPPORT`. |

## Interface Description

| Interface | Input and result |
| --- | --- |
| `RankInfoDetectClient::PrepareNetLayerCheck` | Builds the candidate mask from the local rank's `rankLevelInfos` and stores the selection result in the local report. |
| `NetLayerCheckInfo::Serialize` / `Deserialize` | Writes the trailer to or reads it from a `BinaryStream`. Parsing checks the marker and version before validating the V1 length and fields. |
| `RankInfoDetectService::GetNetLayerCheckResult` | Summarizes the collected reports. Verifying an explicit selection requires one report per member, V1 support on every member and matching nonzero effective layer masks. |
| `RankInfoDetectClient::VerifyNetLayerConsistency` | Checks the root's result. If logical SuperPoD IDs override the selection, the rank passes this check. Otherwise, initialization returns an error if an explicit selection is unconfirmed or the summary mask differs from the local mask. |

## Usage Limitations

The limits on explicit layer selection below apply when no rank has a valid logical SuperPoD ID. Selection trailer errors are handled as shown regardless of logical SuperPoD IDs.

| Scenario | Outcome |
| --- | --- |
| The reply has no trailer, as with an older root | A client using defaults returns its local verification result. A client using explicit selection returns `HCCL_E_NOT_SUPPORT`. |
| One member selects layers explicitly and another sends a report without a trailer | The root cannot verify the older member's effective layers and broadcasts `HCCL_E_NOT_SUPPORT`. |
| At least one member selects layers explicitly and all members support V1, but a requested layer is unavailable, the selection leaves no layers, or the effective layer masks differ, for example `0x05` and `0x04` | The root logs an `ERROR` and broadcasts `HCCL_E_PARA`. |
| A nonempty trailer arrives | An unknown version returns `HCCL_E_NOT_SUPPORT`. A truncated header, an incorrect marker, or invalid V1 length or fields return `HCCL_E_PARA`. |
