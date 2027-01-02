/* Minimal Desk Protocol + libewoksys bridge for osjs-rs.
 * Kept deliberately small: only the calls used by `osjs-ewokos` are exposed. */
#include <fcntl.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include <ewoksys/klog.h>
#include <ewoksys/vfs.h>
#include <desk/client.h>
#include <desk/window.h>

#define OSJS_MAX_SURFACES 32

typedef struct {
    int32_t surface_id;
    desk_surface_t raw;
    int used;
} osjs_surface_slot_t;

static osjs_surface_slot_t g_surfaces[OSJS_MAX_SURFACES];

typedef struct {
    uint32_t width;
    uint32_t height;
    uint32_t scale;
    uint32_t refresh_hz;
} osjs_display_t;

typedef struct {
    int32_t id;
    uint32_t width;
    uint32_t height;
    uint32_t stride;
    uint32_t* pixels;
} osjs_surface_t;

typedef struct {
    int32_t surface_id;
    uint32_t win_type;
    uint32_t flags;
    int32_t x;
    int32_t y;
    uint32_t width;
    uint32_t height;
    const char* title;
    const char* app_id;
} osjs_win_create_t;

typedef struct {
    int32_t win_id;
    int32_t x;
    int32_t y;
    uint32_t width;
    uint32_t height;
    uint32_t state;
} osjs_win_conf_t;

typedef struct {
    int32_t win_id;
    uint32_t win_type;
    uint32_t state;
    uint32_t flags;
    int32_t x;
    int32_t y;
    int32_t width;
    int32_t height;
    uint32_t focused;
    uint32_t mapped;
    uint8_t title[64];
    uint8_t app_id[64];
} osjs_win_info_t;

typedef struct {
    uint32_t ev_type;
    int32_t win_id;
    int32_t x;
    int32_t y;
    int32_t width;
    int32_t height;
    int32_t i0;
    int32_t i1;
    int32_t i2;
    int32_t i3;
    uint32_t u0;
    uint32_t u1;
    uint32_t buttons;
    uint8_t text[64];
} osjs_event_t;

static osjs_surface_slot_t* surface_find(int32_t id) {
    for (int i = 0; i < OSJS_MAX_SURFACES; i++) {
        if (g_surfaces[i].used && g_surfaces[i].surface_id == id) return &g_surfaces[i];
    }
    return NULL;
}

void* osjs_desk_connect(const char* path, uint32_t flags) {
    return (void*)desk_connect_ex(path != NULL ? path : "/dev/desk", flags);
}

void osjs_desk_disconnect(void* conn) {
    if (conn != NULL) desk_disconnect((desk_conn_t*)conn);
}

int32_t osjs_desk_get_display(void* conn, osjs_display_t* out) {
    if (conn == NULL || out == NULL) return -1;
    desk_display_t d;
    memset(&d, 0, sizeof(d));
    int32_t rc = desk_get_display((desk_conn_t*)conn, 0, &d);
    if (rc != DESK_OK) return rc;
    out->width = d.width;
    out->height = d.height;
    out->scale = d.scale;
    out->refresh_hz = d.refresh_hz;
    return DESK_OK;
}

int32_t osjs_surface_create(void* conn, uint32_t width, uint32_t height,
                            uint32_t flags, osjs_surface_t* out) {
    if (conn == NULL || out == NULL) return -1;
    int slot = -1;
    for (int i = 0; i < OSJS_MAX_SURFACES; i++) {
        if (!g_surfaces[i].used) { slot = i; break; }
    }
    if (slot < 0) return -1;
    memset(&g_surfaces[slot], 0, sizeof(g_surfaces[slot]));
    int32_t rc = desk_surface_create((desk_conn_t*)conn, width, height, flags,
                                     &g_surfaces[slot].raw);
    if (rc != DESK_OK) return rc;
    g_surfaces[slot].used = 1;
    g_surfaces[slot].surface_id = g_surfaces[slot].raw.id;
    out->id = g_surfaces[slot].raw.id;
    out->width = g_surfaces[slot].raw.width;
    out->height = g_surfaces[slot].raw.height;
    out->stride = g_surfaces[slot].raw.stride / 4u;
    out->pixels = (uint32_t*)g_surfaces[slot].raw.pixels;
    return DESK_OK;
}

int32_t osjs_surface_commit(void* conn, int32_t surface_id, int32_t x, int32_t y,
                            int32_t w, int32_t h) {
    if (conn == NULL) return -1;
    osjs_surface_slot_t* slot = surface_find(surface_id);
    if (slot == NULL) return -1;
    desk_rect_t r;
    r.x = x; r.y = y; r.w = w; r.h = h;
    return desk_surface_commit((desk_conn_t*)conn, &slot->raw, &r, 1);
}

uint32_t* osjs_surface_pixels(int32_t surface_id) {
    osjs_surface_slot_t* slot = surface_find(surface_id);
    return slot != NULL ? (uint32_t*)slot->raw.pixels : NULL;
}

int32_t osjs_surface_destroy(void* conn, int32_t surface_id) {
    if (conn == NULL) return -1;
    osjs_surface_slot_t* slot = surface_find(surface_id);
    if (slot == NULL) return -1;
    int32_t rc = desk_surface_destroy((desk_conn_t*)conn, &slot->raw);
    slot->used = 0;
    return rc;
}

int32_t osjs_win_create(void* conn, const osjs_win_create_t* req, osjs_win_conf_t* out) {
    if (conn == NULL || req == NULL || out == NULL) return -1;
    osjs_surface_slot_t* slot = surface_find(req->surface_id);
    if (slot == NULL) return -1;
    desk_win_configure_t conf;
    memset(&conf, 0, sizeof(conf));
    int32_t rc = desk_win_create((desk_conn_t*)conn, &slot->raw, req->win_type,
                                 req->flags, req->x, req->y,
                                 req->title != NULL ? req->title : "",
                                 req->app_id != NULL ? req->app_id : "osjs",
                                 &conf);
    if (rc != DESK_OK) return rc;
    out->win_id = conf.win_id;
    out->x = conf.x;
    out->y = conf.y;
    out->width = conf.width;
    out->height = conf.height;
    out->state = conf.state;
    return DESK_OK;
}

int32_t osjs_win_destroy(void* conn, int32_t win_id) {
    return conn ? desk_win_destroy((desk_conn_t*)conn, win_id) : -1;
}

int32_t osjs_win_show(void* conn, int32_t win_id, int32_t show) {
    return conn ? desk_win_show_ex((desk_conn_t*)conn, win_id, show ? 1u : 0u) : -1;
}

int32_t osjs_win_set_title(void* conn, int32_t win_id, const char* title) {
    return conn ? desk_win_set_title((desk_conn_t*)conn, win_id, title != NULL ? title : "") : -1;
}

int32_t osjs_win_set_surface(void* conn, int32_t win_id, int32_t surface_id) {
    if (conn == NULL) return -1;
    osjs_surface_slot_t* slot = surface_find(surface_id);
    if (slot == NULL) return -1;
    return desk_win_set_surface((desk_conn_t*)conn, win_id, slot->surface_id);
}

int32_t osjs_win_set_state(void* conn, int32_t win_id, uint32_t state) {
    return conn ? desk_win_set_state((desk_conn_t*)conn, win_id, state) : -1;
}

int32_t osjs_win_set_geometry(void* conn, int32_t win_id, int32_t x, int32_t y,
                              uint32_t w, uint32_t h) {
    return conn ? desk_win_set_geometry((desk_conn_t*)conn, win_id, x, y, (int32_t)w, (int32_t)h) : -1;
}

int32_t osjs_win_activate(void* conn, int32_t win_id) {
    return conn ? desk_win_activate((desk_conn_t*)conn, win_id) : -1;
}

int32_t osjs_win_set_strut(void* conn, int32_t win_id, uint32_t top) {
    return conn ? desk_win_set_strut((desk_conn_t*)conn, win_id, DESK_EDGE_TOP, (int32_t)top) : -1;
}

int32_t osjs_win_request_close(void* conn, int32_t win_id) {
    return conn ? desk_win_request_close((desk_conn_t*)conn, win_id) : -1;
}

int32_t osjs_win_subscribe(void* conn, int32_t enable) {
    return conn ? desk_win_subscribe((desk_conn_t*)conn, enable != 0, 0u) : -1;
}

int32_t osjs_win_list(void* conn, osjs_win_info_t* out, uint32_t cap, uint32_t* total) {
    if (conn == NULL || out == NULL || cap == 0) return -1;
    desk_win_info_t tmp[64];
    uint32_t n = cap > 64 ? 64 : cap;
    uint32_t got_total = 0;
    int32_t rc = desk_win_list((desk_conn_t*)conn, 0, n, DESK_WIN_LIST_INCLUDE_ALL,
                               tmp, n, &got_total);
    if (rc != DESK_OK) return rc;
    uint32_t got = got_total < n ? got_total : n;
    for (uint32_t i = 0; i < got; i++) {
        memset(&out[i], 0, sizeof(out[i]));
        out[i].win_id = tmp[i].win_id;
        out[i].win_type = tmp[i].type;
        out[i].state = tmp[i].state;
        out[i].flags = tmp[i].flags;
        out[i].x = tmp[i].x;
        out[i].y = tmp[i].y;
        out[i].width = tmp[i].w;
        out[i].height = tmp[i].h;
        out[i].focused = tmp[i].focused ? 1u : 0u;
        out[i].mapped = tmp[i].mapped ? 1u : 0u;
        uint32_t len = 0;
        (void)desk_win_get_text((desk_conn_t*)conn, tmp[i].win_id, 0,
                                (char*)out[i].title, sizeof(out[i].title), &len);
        (void)desk_win_get_text((desk_conn_t*)conn, tmp[i].win_id, 1,
                                (char*)out[i].app_id, sizeof(out[i].app_id), &len);
    }
    if (total != NULL) *total = got_total;
    return DESK_OK;
}

int32_t osjs_set_wm_policy(void* conn, uint32_t mode, uint32_t flags) {
    return conn ? desk_set_wm_policy((desk_conn_t*)conn, mode, flags, NULL) : -1;
}

int32_t osjs_set_theme(void* conn, const char* name, uint32_t scheme, uint32_t accent) {
    if (conn == NULL) return -1;
    uint32_t flags = DESK_THEME_FLAG_NAME | DESK_THEME_FLAG_COLOR_SCHEME | DESK_THEME_FLAG_ACCENT;
    return desk_set_theme((desk_conn_t*)conn, flags, name != NULL ? name : "",
                          scheme, accent);
}

int32_t osjs_notify(void* conn, const char* title, const char* body) {
    if (conn == NULL) return -1;
    return desk_notify((desk_conn_t*)conn, 0u,
                       title != NULL ? title : "",
                       body != NULL ? body : "", NULL);
}

int32_t osjs_pointer_grab(void* conn, int32_t win_id, int32_t enable) {
    return conn ? desk_pointer_grab((desk_conn_t*)conn, win_id, enable != 0) : -1;
}

int32_t osjs_clipboard_set(void* conn, const char* text) {
    if (conn == NULL || text == NULL) return -1;
    return desk_clipboard_set((desk_conn_t*)conn, "text/plain", text, (uint32_t)strlen(text));
}

int32_t osjs_clipboard_get(void* conn, char* out, uint32_t cap) {
    if (conn == NULL || out == NULL || cap == 0) return -1;
    uint32_t len = 0;
    int32_t rc = desk_clipboard_get((desk_conn_t*)conn, "text/plain", out, cap, &len);
    if (rc != DESK_OK) return -1;
    if (len >= cap) len = cap - 1;
    out[len] = '\0';
    return (int32_t)len;
}

int32_t osjs_wait_event(void* conn, osjs_event_t* out, int32_t timeout_ms) {
    if (conn == NULL || out == NULL) return -1;
    desk_event_t ev;
    memset(&ev, 0, sizeof(ev));
    int rc = desk_wait_event((desk_conn_t*)conn, &ev, (int)timeout_ms);
    if (rc != 1) return (int32_t)rc;
    memset(out, 0, sizeof(*out));
    out->ev_type = ev.hdr.type;
    switch (ev.hdr.type) {
    case DESK_EVT_WIN_CONFIGURE:
        out->win_id = ev.u.win_configure.conf.win_id;
        out->x = ev.u.win_configure.conf.x;
        out->y = ev.u.win_configure.conf.y;
        out->width = ev.u.win_configure.conf.width;
        out->height = ev.u.win_configure.conf.height;
        out->u0 = ev.u.win_configure.conf.state;
        break;
    case DESK_EVT_WIN_CLOSE:
        out->win_id = ev.u.win_simple.win_id;
        break;
    case DESK_EVT_WIN_FOCUS_IN:
    case DESK_EVT_WIN_FOCUS_OUT:
        out->win_id = ev.u.win_simple.win_id;
        break;
    case DESK_EVT_WIN_STATE:
        out->win_id = ev.u.win_state.win_id;
        out->u0 = ev.u.win_state.state;
        break;
    case DESK_EVT_FRAME_DONE:
        out->win_id = ev.u.frame_done.win_id;
        break;
    case DESK_EVT_POINTER_ENTER:
        out->win_id = ev.u.pointer_enter.win_id;
        out->x = ev.u.pointer_enter.x;
        out->y = ev.u.pointer_enter.y;
        break;
    case DESK_EVT_POINTER_LEAVE:
        out->win_id = ev.u.win_simple.win_id;
        break;
    case DESK_EVT_POINTER_MOTION:
        out->win_id = ev.u.pointer_motion.win_id;
        out->x = ev.u.pointer_motion.x;
        out->y = ev.u.pointer_motion.y;
        out->i0 = ev.u.pointer_motion.dx;
        out->i1 = ev.u.pointer_motion.dy;
        out->u1 = ev.u.pointer_motion.modifiers;
        break;
    case DESK_EVT_POINTER_BUTTON:
        out->win_id = ev.u.pointer_button.win_id;
        out->x = ev.u.pointer_button.x;
        out->y = ev.u.pointer_button.y;
        out->u0 = ev.u.pointer_button.button;
        out->buttons = ev.u.pointer_button.buttons;
        out->u1 = ev.u.pointer_button.modifiers;
        break;
    case DESK_EVT_POINTER_AXIS:
        out->win_id = ev.u.pointer_axis.win_id;
        out->x = ev.u.pointer_axis.x;
        out->y = ev.u.pointer_axis.y;
        out->i0 = ev.u.pointer_axis.value;
        break;
    case DESK_EVT_KEY_PRESS:
    case DESK_EVT_KEY_RELEASE:
        out->win_id = ev.u.key.win_id;
        out->u0 = ev.u.key.keycode;
        out->u1 = ev.u.key.modifiers;
        out->i0 = (int32_t)ev.u.key.repeat;
        break;
    case DESK_EVT_TEXT_INPUT: {
        out->win_id = ev.u.text_input.win_id;
        uint32_t len = ev.u.text_input.len;
        if (len >= sizeof(out->text)) len = sizeof(out->text) - 1;
        memcpy(out->text, ev.u.text_input.text, len);
        out->text[len] = '\0';
        break;
    }
    default:
        break;
    }
    return 1;
}

uint64_t osjs_time_us(void) {
    return (uint64_t)desk_time_us();
}

void osjs_sleep_ms(uint32_t ms) {
    if (ms > 0) usleep(ms * 1000u);
}

void osjs_klog(const char* text) {
    if (text != NULL) klog("%s", text);
}

/* ---- Native VFS helpers (mirrors nshdesk's ewok_vfs_list / atomic write) --- */
typedef struct {
    char name[128];
    uint32_t kind;   /* 1=dir, 2=file, 3=link, ... */
    uint32_t mode;
    int64_t size;
} osjs_vfs_entry_t;

static uint32_t map_vfs_kind(uint32_t type) {
    switch (FS_BASE_TYPE(type)) {
    case FS_TYPE_DIR:   return 1;
    case FS_TYPE_FILE:  return 2;
    case FS_TYPE_LINK:  return 3;
    case FS_TYPE_PIPE:  return 4;
    case FS_TYPE_CHAR:  return 5;
    case FS_TYPE_BLOCK: return 6;
    default:            return 0;
    }
}

int32_t osjs_vfs_list(const char* path, osjs_vfs_entry_t* out, uint32_t cap) {
    if (path == NULL || out == NULL || cap == 0) return -1;
    fsinfo_t info;
    memset(&info, 0, sizeof(info));
    if (vfs_get_by_name(path, &info) != 0) return -1;
    if (FS_BASE_TYPE(info.type) != FS_TYPE_DIR) return -2;
    uint32_t num = 0;
    fsinfo_t* kids = vfs_kids(&info, &num);
    uint32_t added = 0;
    for (uint32_t i = 0; kids != NULL && i < num && added < cap; i++) {
        const char* name = kids[i].name;
        if (name[0] == 0 || strcmp(name, ".") == 0 || strcmp(name, "..") == 0) continue;
        memset(&out[added], 0, sizeof(out[added]));
        strncpy(out[added].name, name, sizeof(out[added].name) - 1);
        out[added].kind = map_vfs_kind(kids[i].type);
        out[added].mode = kids[i].stat.mode;
        out[added].size = (int64_t)kids[i].stat.size;
        added++;
    }
    free(kids);
    return (int32_t)added;
}

int32_t osjs_write_ready_file(const char* path, const uint8_t* data, size_t len) {
    if (path == NULL || (data == NULL && len > 0)) return -1;
    int fd = open(path, O_CREAT | O_WRONLY | O_TRUNC, 0600);
    if (fd < 0) return -1;
    size_t off = 0;
    while (off < len) {
        ssize_t w = write(fd, data + off, len - off);
        if (w <= 0) {
            close(fd);
            (void)unlink(path);
            return -1;
        }
        off += (size_t)w;
    }
    if (close(fd) != 0) {
        (void)unlink(path);
        return -1;
    }
    return chmod(path, 0644) == 0 ? 0 : -1;
}
