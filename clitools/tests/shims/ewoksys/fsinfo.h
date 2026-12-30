#ifndef SHIM_FSINFO_H
#define SHIM_FSINFO_H
#include <stdint.h>
#include <sys/types.h>
#define FS_TYPE_FILE 1
#define FS_TYPE_DIR 2
#define FS_TYPE_LINK 4
#define FS_TYPE_PIPE 8
#define FS_IS_TYPE(t, ty) ((t) == (ty))
#define FS_MOUNT_ITER_END (-2)
typedef struct {
	int32_t pid;
	unsigned long long org_node;
	char org_name[128];
	char desc[128];
} mount_t;
typedef struct {
	uint32_t type;
	unsigned long long node;
	int32_t mount_pid;
	char name[64];
	struct { off_t size; } stat;
} fsinfo_t;
#endif
