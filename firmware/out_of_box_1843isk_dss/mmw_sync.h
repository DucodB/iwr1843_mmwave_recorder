/**
 *   @file  mmw_sync.h
 *
 *   @brief
 *      Shared inter-core DSS cycle counter synchronization IOCTL definitions.
 */
#ifndef MMW_SYNC_H
#define MMW_SYNC_H

#include <stdint.h>
#include <ti/control/dpm/dpm.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Custom Object Detection DPC IOCTL command to sample DSS TSCL cycles.
 *        Existing commands in objectdetection.h use +0U through +15U.
 */
#define DPC_OBJDET_IOCTL__GET_SYNC_CYCLES    (DPM_CMD_DPC_START_INDEX + 16U)

/**
 * @brief Payload exchanged between MSS and DSS for DPC_OBJDET_IOCTL__GET_SYNC_CYCLES.
 */
typedef struct MmwDemo_DpcSyncCycles_t
{
    /*! @brief Sequence number echoed back to match request and reply. */
    uint32_t seq;

    /*! @brief DSS TSCL cycle count captured on IOCTL receipt. */
    uint32_t dssRxCycles;

    /*! @brief DSS TSCL cycle count captured immediately before reply copy. */
    uint32_t dssReplyCycles;
} MmwDemo_DpcSyncCycles;

#ifdef SUBSYS_MSS
extern int32_t MmwDemo_getDspSyncCycles(uint32_t seq, MmwDemo_DpcSyncCycles *syncCycles);
#endif

#ifdef __cplusplus
}
#endif

#endif /* MMW_SYNC_H */
