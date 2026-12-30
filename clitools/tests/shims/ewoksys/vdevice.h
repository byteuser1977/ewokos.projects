#ifndef SHIM_VDEVICE_H
#define SHIM_VDEVICE_H
#include <ewoksys/ipc.h>
#define DEV_CMD_UMOUNT ((int)0x80000001)
int dev_cntl_by_pid(int pid, int cmd, proto_t* in, proto_t* out);
#endif
