#ifndef SHIM_VFS_H
#define SHIM_VFS_H
#include <ewoksys/fsinfo.h>
int vfs_get_mount_by_id(int id, mount_t* mount);
int vfs_get_by_name(const char* fname, fsinfo_t* info);
fsinfo_t* vfs_kids(fsinfo_t* info, uint32_t* num);
#endif
