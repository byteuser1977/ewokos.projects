#ifndef SHIM_IPC_H
#define SHIM_IPC_H
typedef struct { int dummy; } proto_t;
typedef struct {
	proto_t* (*init)(proto_t* p);
	void (*clear)(proto_t* p);
} ProtoFactory;
extern ProtoFactory* PF;
#endif
