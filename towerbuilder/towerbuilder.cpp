/*
 * towerbuilder.cpp - a Townscaper-style island-town building toy rendered
 * through the EwokOS Vulkan software device.
 *
 * Pick a colour from the palette, click the water to plop down coloured
 * blocks on an irregular quad grid, and the mesh builder automatically turns
 * the block configuration into little houses: gabled/pyramid roofs on exposed
 * tops, windows and doors on exposed walls, stone foundations at the waterline,
 * wooden stilts under floating blocks, arch openings under bridges and lush
 * backyard gardens between houses.  No goal, no gameplay -- just building.
 *
 * Interaction mirrors the toy it is modelled on:
 *   left click          place a block (ground, on a top face, or against a
 *                       side face at that floor -- floating blocks allowed)
 *   left drag           orbit the camera
 *   right click         remove the clicked block (blocks above fall down)
 *   mouse wheel         zoom
 *   palette / 1-0 keys  pick the block colour
 *   Z / Ctrl+Z          undo, H help, ESC quit
 *
 * Rendering: the whole scene (sea backdrop, birds, town) lives in one big
 * pos+colour vertex buffer pair.  Lighting is baked per-face on the CPU
 * (flat-shaded low-poly look: directional sun + sky/bounce tint + a touch of
 * per-face hash jitter), so the embedded VS is a pure uMVP transform+copy
 * passthrough and the FS forwards colour -- the same GPU-eligible pipeline
 * shape as vkteapot.  The town mesh is kept on the CPU and re-streamed into
 * the vertex buffers for the current view (culled, with large triangles
 * subdivided, see stream_town).  Draws are chunked to stay under the GPU
 * back-end's per-dispatch vertex cap; anything outside the subset declines to
 * the CPU rasteriser with identical pixels.  Presentation rides the EwokOS
 * WSI path (vkCreateEwokOSSurfaceVK + present callback blit into the window
 * graph).
 */
#include <vulkan/vulkan.h>
#include <x/x.h>
#include <x/xwin.h>
#include <x/xcntl.h>
#include <graph/graph.h>
#include <ewoksys/kernel_tic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <unistd.h>
#include <sched.h>

#include "imgui/imgui.h"
#include "imgui/backends/imgui_impl_vulkan.h"

#include "towerbuilder_spirv.h"

/* the EwokOS surface entry (a WSI extension: resolve via proc addr) */
typedef VkResult (VKAPI_PTR *PFN_vkCreateEwokOSSurfaceVK_t)(
    VkInstance instance, uint32_t width, uint32_t height, VkFormat format,
    void *present_fn, void *user, VkSurfaceKHR *pSurface);

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define TOWER_W 960
#define TOWER_H 600

/* ---- world layout -------------------------------------------------------- */
#define GRID_N   20                 /* cells per side of the buildable grid   */
#define NN       (GRID_N * GRID_N)
#define MAX_H    8                  /* max floors per cell                    */
#define FLOOR_H  0.72f              /* world height of one block              */
#define ROOF_H   0.42f              /* roof ridge rise above the top floor    */
#define WATER_Y  -0.42f             /* mean water level; the quay top is y=0  */

#define MAX_VERTS   900000          /* pos+col buffer capacity (vertices)     */
#define DRAW_CHUNK  20400           /* per-draw cap (multiple of 3, < 20480)  */

/* vertex buffer layout: birds | backdrop | large town triangles ->
 *                                          ... <- small town triangles
 * (the birds come first so a town without birds simply starts its first draw
 * behind them) */
#define BACK_NX 64                  /* sea backdrop cells across / down       */
#define BACK_NY 40
#define BACK_VERTS (BACK_NX * BACK_NY * 6)
#define FISH_N 3
#define FISH_SLOT 192              /* per-fish vertices: body + 24-seg ring + drops */
#define FISH_VERTS (FISH_N * FISH_SLOT)
#define BIRD_N 3
#define BIRD_VERTS (BIRD_N * 12)    /* body 2 tris + 2 wings, 4 tris per bird  */
#define BIRD_OFF FISH_VERTS
#define BACK_OFF (FISH_VERTS + BIRD_VERTS)
#define DYN_OFF (BACK_OFF + BACK_VERTS)

/* the palette: 16 block colours, warm to cool to neutral */
static const float g_palette[16][3] = {
    { 0.85f, 0.30f, 0.28f },  /* red     */
    { 0.93f, 0.45f, 0.32f },  /* coral   */
    { 0.95f, 0.62f, 0.30f },  /* orange  */
    { 0.96f, 0.80f, 0.35f },  /* yellow  */
    { 0.97f, 0.93f, 0.82f },  /* cream   */
    { 0.62f, 0.78f, 0.36f },  /* lime    */
    { 0.36f, 0.66f, 0.38f },  /* green   */
    { 0.30f, 0.62f, 0.55f },  /* teal    */
    { 0.35f, 0.72f, 0.78f },  /* cyan    */
    { 0.42f, 0.62f, 0.85f },  /* sky     */
    { 0.32f, 0.45f, 0.75f },  /* blue    */
    { 0.40f, 0.36f, 0.68f },  /* indigo  */
    { 0.60f, 0.42f, 0.75f },  /* purple  */
    { 0.82f, 0.48f, 0.72f },  /* orchid  */
    { 0.92f, 0.68f, 0.72f },  /* pink    */
    { 0.90f, 0.90f, 0.88f },  /* white   */
};
static int g_color = 0;             /* selected palette index                 */

/* ---- deterministic hash (all procedural decoration is stable) ------------ */
static uint32_t hash3(uint32_t a, uint32_t b, uint32_t c)
{
    uint32_t h = a * 374761393u + b * 668265263u + c * 2246822519u;
    h = (h ^ (h >> 13)) * 1274126177u;
    return h ^ (h >> 16);
}

static float hash01(uint32_t a, uint32_t b, uint32_t c)
{
    return (float)(hash3(a, b, c) & 0xffffffu) / 16777216.0f;
}

/* ---- irregular grid ------------------------------------------------------ *
 * Corner points shared between cells are jittered once, so the quad grid is
 * irregular but seamless -- the source of the crooked-street charm. */
static float g_cx[GRID_N + 1][GRID_N + 1];
static float g_cz[GRID_N + 1][GRID_N + 1];

static void build_grid(void)
{
    int i, j;
    for (i = 0; i <= GRID_N; i++) {
        for (j = 0; j <= GRID_N; j++) {
            float jx = (hash01(i, j, 11) - 0.5f) * 0.36f;
            float jz = (hash01(i, j, 23) - 0.5f) * 0.36f;
            g_cx[i][j] = (float)i - GRID_N * 0.5f + jx;
            g_cz[i][j] = (float)j - GRID_N * 0.5f + jz;
        }
    }
}

/* cell corner k (0..3): 0=(i,j) 1=(i+1,j) 2=(i+1,j+1) 3=(i,j+1) */
static void cell_corner(int cell, int k, float *x, float *z)
{
    int i = cell % GRID_N, j = cell / GRID_N;
    static const int di[4] = { 0, 1, 1, 0 };
    static const int dj[4] = { 0, 0, 1, 1 };
    *x = g_cx[i + di[k]][j + dj[k]];
    *z = g_cz[i + di[k]][j + dj[k]];
}

static void cell_center(int cell, float *x, float *z)
{
    float cx = 0, cz = 0, px, pz;
    int k;
    for (k = 0; k < 4; k++) {
        cell_corner(cell, k, &px, &pz);
        cx += px; cz += pz;
    }
    *x = cx * 0.25f; *z = cz * 0.25f;
}

/* directions: 0=S(-z) 1=E(+x) 2=N(+z) 3=W(-x); edge k -> k+1 */
static const int g_di[4] = { 0, 1, 0, -1 };
static const int g_dj[4] = { -1, 0, 1, 0 };
static const float g_hint[4][3] = {
    { 0, 0, -1 }, { 1, 0, 0 }, { 0, 0, 1 }, { -1, 0, 0 }
};

static int neighbor(int cell, int dir)
{
    int i = cell % GRID_N + g_di[dir];
    int j = cell / GRID_N + g_dj[dir];
    if (i < 0 || i >= GRID_N || j < 0 || j >= GRID_N) return -1;
    return j * GRID_N + i;
}

/* ---- town model ---------------------------------------------------------- *
 * Per-level occupancy: 0 = empty, else palette index + 1.  Floating blocks
 * (sky cities on stilts) are legal, so a cell is a sparse column, not a
 * height. */
static uint8_t g_blk[NN][MAX_H];

static int cell_top(int cell)       /* highest occupied level, -1 if empty */
{
    int l;
    for (l = MAX_H - 1; l >= 0; l--)
        if (g_blk[cell][l]) return l;
    return -1;
}

static int cell_lowest(int cell)
{
    int l;
    for (l = 0; l < MAX_H; l++)
        if (g_blk[cell][l]) return l;
    return -1;
}

static int block_count(void)
{
    int c, l, n = 0;
    for (c = 0; c < NN; c++)
        for (l = 0; l < MAX_H; l++)
            if (g_blk[c][l]) n++;
    return n;
}

static int occupied_at(int cell, int l)
{
    if (cell < 0 || l < 0 || l >= MAX_H) return 0;
    return g_blk[cell][l] != 0;
}

/* ---- demo town (--demo): a varied starter settlement for previews -------- */
static int g_tower_cell = -1;    /* demo cell forced to be a round tower */
static void seed_demo_town(void)
{
    static const int warm[6] = { 1, 2, 3, 4, 5, 15 };
    int i, j, l, h;
    for (i = 6; i <= 11; i++) {
        for (j = 8; j <= 11; j++) {
            int cell = j * GRID_N + i;
            if (hash01(cell, 9, 4) < 0.18f) continue;   /* gaps -> gardens */
            h = 1 + (int)(hash01(cell, 9, 5) * 3.0f);
            for (l = 0; l < h; l++)
                g_blk[cell][l] = (uint8_t)warm[(int)(hash01(cell, l, 6) * 6.0f) % 6];
        }
    }
    for (i = 6; i <= 10; i++) {                       /* curtain wall row */
        int cell = 13 * GRID_N + i;
        g_blk[cell][0] = 5;                           /* one cream stretch */
        g_blk[cell][1] = g_blk[cell][0];
    }
    for (l = 0; l < 5; l++)                           /* tall towers */
        g_blk[7 * GRID_N + 14][l] = 10;
    for (l = 0; l < 4; l++)
        g_blk[13 * GRID_N + 4][l] = 12;
    for (l = 0; l < 2; l++) {                         /* bridge anchors */
        g_blk[9 * GRID_N + 12][l] = 5;
        g_blk[9 * GRID_N + 15][l] = 3;
    }
    g_blk[9 * GRID_N + 13][1] = 5;                    /* floating spans */
    g_blk[9 * GRID_N + 14][1] = 5;
    g_tower_cell = 11 * GRID_N + 15;                  /* standalone tower */
    for (l = 0; l < 4; l++)
        g_blk[g_tower_cell][l] = 8;
}

/* ---- undo (full snapshots: the whole town is only a few KB) -------------- */
#define UNDO_MAX 48
static uint8_t g_undo[UNDO_MAX][NN][MAX_H];
static int g_undo_n = 0;

static void undo_push(void)
{
    if (g_undo_n == UNDO_MAX) {
        memmove(g_undo[0], g_undo[1], sizeof(g_undo) - sizeof(g_undo[0]));
        g_undo_n--;
    }
    memcpy(g_undo[g_undo_n], g_blk, sizeof(g_blk));
    g_undo_n++;
}

static int undo_pop(void)
{
    if (g_undo_n == 0) return 0;
    g_undo_n--;
    memcpy(g_blk, g_undo[g_undo_n], sizeof(g_blk));
    return 1;
}

/* ---- camera -------------------------------------------------------------- */
static float g_yaw = 40.0f, g_pitch = 33.0f, g_dist = 17.0f;
static float g_aspect = 1.7778f;   /* last rendered w/h, for the auto-fit */
static const float g_target[3] = { 0.0f, 1.2f, 0.0f };
static float g_time = 0.0f;

/* ---- mesh builder -------------------------------------------------------- *
 * Writes the town mesh into CPU-side arrays (stream_town copies what the
 * current view needs into the vertex buffers).  Every triangle is flat
 * shaded: one normal, one lit colour for its three vertices. */
typedef struct {
    float *pos;     /* vec4 (x,y,z,1) */
    float *col;     /* vec4 RGBA      */
    int    n;
    int    cap;
    float  ao;      /* per-face ambient-occlusion multiplier (1 = open) */
    /* water reflection stream: mirrored, water-tinted copies written downwards
     * from the end of the same arrays (rn vertices so far) */
    float *rpos, *rcol;
    int    rn;
    int    mode;    /* MESH_BOTH / MESH_MAIN (fine detail) / MESH_REFL (proxy) */
    int    hint_on; /* shade with the normal flipped towards hint[] */
    float  hint[3];
} meshb_t;

enum { MESH_BOTH = 0, MESH_MAIN, MESH_REFL };

/* the sea colour in the middle of the backdrop gradient */
static const float g_water_col[3] = { 0.34f, 0.60f, 0.62f };

/* the mesh arrays: MAX_VERTS vertices each, plus one facing flag per triangle
 * slot (vertex index / 3): +1 the outward side is the winding side, -1 the
 * opposite side, 0 two-sided (never culled).  A mesh colour is (r, g, b, sea):
 * the sea fraction is filled in with the backdrop colour behind the vertex
 * when the mesh is streamed, so foam and reflections melt into the sea
 * wherever they are on screen. */
static float *g_mesh_pos = NULL, *g_mesh_col = NULL;
static signed char *g_mesh_face = NULL;

/* sun + hemisphere lighting with a cheap ambient-occlusion term.  ao in [0,1]
 * darkens recessed / sheltered faces; the diffuse is wrapped so shadowed sides
 * stay soft pastel rather than going black. */
static void shade(float *out, const float *base, const float *n, uint32_t seed, float ao)
{
    const float L[3] = { 0.42f, 0.86f, 0.28f };
    float d = n[0] * L[0] + n[1] * L[1] + n[2] * L[2];
    float j, k;
    int c;
    if (d < 0) d = 0;
    d = d * 0.80f + 0.20f;                 /* wrap: lift the terminator */
    j = 1.0f + (hash01(seed, 5, 7) - 0.5f) * 0.045f;
    k = (0.44f + 0.62f * d) * ao;
    for (c = 0; c < 3; c++) {
        float v = base[c] * k * j;
        if (n[1] > 0) v += (c == 2 ? 0.05f : 0.02f) * n[1];   /* sky tint   */
        if (n[1] < 0) v += 0.03f * -n[1];                     /* water bounce */
        if (v < 0) v = 0;
        if (v > 1) v = 1;
        out[c] = v;
    }
    out[3] = 1.0f;
}

/* store one triangle with final per-vertex colours; unless it is fine detail
 * also store its reflection: mirrored in the water plane and faded towards
 * the sea with height, so it reads as a soft mirror image.  side is the
 * facing flag (see g_mesh_face); mirroring swaps the winding, so the
 * reflection carries the opposite flag.  sea holds the three sea fractions
 * (NULL = none). */
static void put_tri(meshb_t *m, const float *a, const float *b, const float *c,
                    const float *ca, const float *cb, const float *cc, int side,
                    const float *sea)
{
    const float *p[3] = { a, b, c };
    const float *q[3] = { ca, cb, cc };
    int i, k;
    if (m->n + m->rn + 6 > m->cap) return;
    if (m->mode != MESH_REFL) {
        for (i = 0; i < 3; i++) {
            float *P = m->pos + (size_t)(m->n + i) * 4;
            float *C = m->col + (size_t)(m->n + i) * 4;
            P[0] = p[i][0]; P[1] = p[i][1]; P[2] = p[i][2]; P[3] = 1.0f;
            C[0] = q[i][0]; C[1] = q[i][1]; C[2] = q[i][2];
            C[3] = sea ? sea[i] : 0.0f;
        }
        g_mesh_face[m->n / 3] = (signed char)side;
        m->n += 3;
    }
    if (m->mode != MESH_MAIN && m->rpos) {
        m->rn += 3;
        g_mesh_face[(MAX_VERTS - m->rn) / 3] = (signed char)-side;
        for (i = 0; i < 3; i++) {
            float *P = m->rpos - (size_t)(m->rn - i) * 4;
            float *C = m->rcol - (size_t)(m->rn - i) * 4;
            float h = (p[i][1] - WATER_Y) / 3.2f, f;
            if (h < 0) h = 0;
            if (h > 1) h = 1;
            f = 0.46f + 0.44f * h;
            P[0] = p[i][0]; P[1] = 2.0f * WATER_Y - p[i][1]; P[2] = p[i][2]; P[3] = 1.0f;
            for (k = 0; k < 3; k++)
                C[k] = q[i][k] * 0.92f * (1.0f - f);
            C[3] = (sea ? sea[i] : 0.0f) * 0.92f * (1.0f - f) + f;
        }
    }
}

static int tri_normal(const float *a, const float *b, const float *c, float *n)
{
    float u[3], v[3], len;
    int i;
    for (i = 0; i < 3; i++) { u[i] = b[i] - a[i]; v[i] = c[i] - a[i]; }
    n[0] = u[1] * v[2] - u[2] * v[1];
    n[1] = u[2] * v[0] - u[0] * v[2];
    n[2] = u[0] * v[1] - u[1] * v[0];
    len = sqrtf(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
    if (len < 1e-10f) return 0;
    n[0] /= len; n[1] /= len; n[2] /= len;
    return 1;
}

/* flat-shaded triangle with per-vertex brightness factors (ka,kb,kc): 1,1,1
 * is plain flat shading, a gradient gives tile / course relief for free */
static void emit_tri_k(meshb_t *m, const float *a, const float *b, const float *c,
                       const float *base, uint32_t seed,
                       float ka, float kb, float kc)
{
    float n[3], col[4], ca[3], cb[3], cc[3];
    int i, side = 1;
    if (!tri_normal(a, b, c, n)) return;
    if (m->hint_on &&
        n[0] * m->hint[0] + n[1] * m->hint[1] + n[2] * m->hint[2] < 0) {
        n[0] = -n[0]; n[1] = -n[1]; n[2] = -n[2];
        side = -1;
    }
    shade(col, base, n, seed, m->ao);
    for (i = 0; i < 3; i++) {
        ca[i] = col[i] * ka; if (ca[i] > 1) ca[i] = 1;
        cb[i] = col[i] * kb; if (cb[i] > 1) cb[i] = 1;
        cc[i] = col[i] * kc; if (cc[i] > 1) cc[i] = 1;
    }
    put_tri(m, a, b, c, ca, cb, cc, side, NULL);
}

static void emit_tri(meshb_t *m, const float *a, const float *b, const float *c,
                     const float *base, uint32_t seed)
{
    emit_tri_k(m, a, b, c, base, seed, 1.0f, 1.0f, 1.0f);
}

static void emit_quad(meshb_t *m, const float *a, const float *b,
                      const float *c, const float *d,
                      const float *base, uint32_t seed)
{
    emit_tri(m, a, b, c, base, seed);
    emit_tri(m, a, c, d, base, seed + 1);
}

/* quad a,b,c,d with one flat colour scaled kab along edge a-b and kcd along
 * edge c-d (both triangles share the seed so the quad stays seamless) */
static void emit_quad_k(meshb_t *m, const float *a, const float *b,
                        const float *c, const float *d,
                        const float *base, uint32_t seed, float kab, float kcd)
{
    emit_tri_k(m, a, b, c, base, seed, kab, kab, kcd);
    emit_tri_k(m, a, c, d, base, seed, kab, kcd, kcd);
}

/* facing flag of a smooth-shaded triangle: its vertex normals point outwards */
static int smooth_side(const float *a, const float *b, const float *c,
                       const float *na, const float *nb, const float *nc)
{
    float n[3], d;
    if (!tri_normal(a, b, c, n)) return 0;
    d = n[0] * (na[0] + nb[0] + nc[0]) + n[1] * (na[1] + nb[1] + nc[1]) +
        n[2] * (na[2] + nb[2] + nc[2]);
    return d > 0 ? 1 : (d < 0 ? -1 : 0);
}

/* smooth-shaded quad: each vertex is lit with its own normal, so a fan of
 * these reads as one continuous rounded surface instead of facets */
static void emit_quad_n(meshb_t *m, const float *a, const float *b,
                        const float *c, const float *d,
                        const float *na, const float *nb,
                        const float *nc, const float *nd,
                        const float *base, uint32_t seed)
{
    float ca[4], cb[4], cc[4], cd[4];
    shade(ca, base, na, seed, m->ao);
    shade(cb, base, nb, seed, m->ao);
    shade(cc, base, nc, seed, m->ao);
    shade(cd, base, nd, seed, m->ao);
    put_tri(m, a, b, c, ca, cb, cc, smooth_side(a, b, c, na, nb, nc), NULL);
    put_tri(m, a, c, d, ca, cc, cd, smooth_side(a, c, d, na, nc, nd), NULL);
}

/* unlit triangle with explicit vertex colours and sea fractions (foam,
 * water-level effects) */
static void emit_tri_raw(meshb_t *m, const float *a, const float *b, const float *c,
                         const float *ca, const float *cb, const float *cc,
                         float sa, float sb, float sc)
{
    float sea[3];
    sea[0] = sa; sea[1] = sb; sea[2] = sc;
    put_tri(m, a, b, c, ca, cb, cc, 0, sea);
}

static void set_hint(meshb_t *m, float x, float y, float z)
{
    m->hint_on = 1;
    m->hint[0] = x; m->hint[1] = y; m->hint[2] = z;
}

/* axis-aligned box from min/max corners, every face lit from its own side */
static void emit_box(meshb_t *m, float x0, float y0, float z0,
                     float x1, float y1, float z1,
                     const float *base, uint32_t seed)
{
    float p[8][3] = {
        { x0, y0, z0 }, { x1, y0, z0 }, { x1, y0, z1 }, { x0, y0, z1 },
        { x0, y1, z0 }, { x1, y1, z0 }, { x1, y1, z1 }, { x0, y1, z1 }
    };
    int on = m->hint_on;
    float h[3] = { m->hint[0], m->hint[1], m->hint[2] };
    set_hint(m, 0, 1, 0);
    emit_quad(m, p[4], p[5], p[6], p[7], base, seed);      /* top    */
    set_hint(m, 0, -1, 0);
    emit_quad(m, p[0], p[3], p[2], p[1], base, seed + 2);  /* bottom */
    set_hint(m, 0, 0, -1);
    emit_quad(m, p[0], p[1], p[5], p[4], base, seed + 4);  /* -z     */
    set_hint(m, 0, 0, 1);
    emit_quad(m, p[2], p[3], p[7], p[6], base, seed + 6);  /* +z     */
    set_hint(m, 1, 0, 0);
    emit_quad(m, p[1], p[2], p[6], p[5], base, seed + 8);  /* +x     */
    set_hint(m, -1, 0, 0);
    emit_quad(m, p[3], p[0], p[4], p[7], base, seed + 10); /* -x     */
    m->hint_on = on;
    m->hint[0] = h[0]; m->hint[1] = h[1]; m->hint[2] = h[2];
}

/* low-poly organic blob (faceted sphere with per-vertex jitter): reads as a
 * rounded tree crown / bush rather than a stack of boxes */
static void emit_blob(meshb_t *m, float cx, float cy, float cz, float r,
                      const float *base, uint32_t seed)
{
    const int LON = 7, LAT = 5;
    float ring[6][8][3];
    int i, j;
    for (j = 0; j <= LAT; j++) {
        float ph = 3.14159265f * (float)j / LAT;
        float y = cosf(ph), rr = sinf(ph);
        for (i = 0; i <= LON; i++) {
            float th = 2.0f * 3.14159265f * (float)i / LON;
            float jr = 1.0f + (hash01(seed, j * 16 + i, 3) - 0.5f) * 0.18f;
            ring[j][i][0] = cx + cosf(th) * rr * r * jr;
            ring[j][i][1] = cy + y * r * jr * 0.92f;
            ring[j][i][2] = cz + sinf(th) * rr * r * jr;
        }
    }
    for (j = 0; j < LAT; j++)
        for (i = 0; i < LON; i++)
            emit_quad(m, ring[j][i], ring[j][i + 1], ring[j + 1][i + 1],
                      ring[j + 1][i], base, seed + j * 8 + i);
}

/* bilinear point inside a wall quad: A,B ground edge, y0..y1 vertical span */
static void wall_point(const float *A, const float *B, float y0, float y1,
                       float u, float v, const float *n, float off, float *out)
{
    out[0] = A[0] + (B[0] - A[0]) * u + n[0] * off;
    out[1] = y0 + (y1 - y0) * v + n[1] * off;
    out[2] = A[2] + (B[2] - A[2]) * u + n[2] * off;
}

/* rectangular patch on a wall (frame / glass / sill / shutter) */
static void wall_rect(meshb_t *m, const float *A, const float *B,
                      float y0, float y1, const float *n,
                      float uc, float hw, float v0, float v1,
                      float off, const float *base, uint32_t seed)
{
    float p0[3], p1[3], p2[3], p3[3];
    wall_point(A, B, y0, y1, uc - hw, v0, n, off, p0);
    wall_point(A, B, y0, y1, uc + hw, v0, n, off, p1);
    wall_point(A, B, y0, y1, uc + hw, v1, n, off, p2);
    wall_point(A, B, y0, y1, uc - hw, v1, n, off, p3);
    emit_quad(m, p0, p1, p2, p3, base, seed);
}

/* ---- rounded outlines ---------------------------------------------------- *
 * For one occupancy layer (a building floor, or the quay footprint) every
 * boundary edge runs corner dir -> dir+1 of its cell, so the boundary forms
 * directed chains.  A grid vertex with exactly one incoming and one outgoing
 * boundary edge can take a smooth fillet (a quadratic Bezier with the vertex
 * as the control point) instead of a hard corner. */
#define VN          ((GRID_N + 1) * (GRID_N + 1))
#define LAYERS      (MAX_H + 1)     /* building floors + the quay footprint   */
#define QUAY_LAYER  MAX_H
#define FILLET_SEG  6
#define WALL_T      0.10f           /* fillet tangent length on house corners */
#define QUAY_W      0.19f           /* quay apron width beyond the footprint  */
#define QUAY_T      0.16f           /* fillet tangent length on quay corners  */
#define QUAY_BATTER 0.05f           /* seawall foot flare                     */

typedef struct {
    uint8_t nin, nout;
    float in[2], out[2];            /* unit (x,z) directions of the two edges */
    float lin, lout;                /* their lengths                          */
} vring_t;
static vring_t g_ring[LAYERS][VN];
static uint8_t g_quay[NN];

static const float g_stone[3] = { 0.62f, 0.61f, 0.59f };   /* seawall masonry */
static const float g_pave[3]  = { 0.76f, 0.74f, 0.70f };   /* quay paving     */
static const float g_cope[3]  = { 0.83f, 0.81f, 0.77f };   /* coping stones   */

static int corner_vid(int cell, int k)
{
    int i = cell % GRID_N, j = cell / GRID_N;
    static const int di[4] = { 0, 1, 1, 0 };
    static const int dj[4] = { 0, 0, 1, 1 };
    return (j + dj[k]) * (GRID_N + 1) + (i + di[k]);
}

static int layer_occ(int layer, int cell)
{
    if (cell < 0) return 0;
    if (layer == QUAY_LAYER) return g_quay[cell];
    return g_blk[cell][layer] != 0;
}

static void build_rings(void)
{
    int layer, cell, d;
    /* quay footprint: ground-floor houses plus the gardens between them */
    for (cell = 0; cell < NN; cell++) {
        int nb = 0;
        g_quay[cell] = g_blk[cell][0] != 0;
        if (!g_quay[cell] && cell_top(cell) < 0) {
            for (d = 0; d < 4; d++)
                if (occupied_at(neighbor(cell, d), 0)) nb++;
            if (nb >= 2) g_quay[cell] = 1;
        }
    }
    memset(g_ring, 0, sizeof(g_ring));
    for (layer = 0; layer < LAYERS; layer++) {
        for (cell = 0; cell < NN; cell++) {
            if (!layer_occ(layer, cell)) continue;
            for (d = 0; d < 4; d++) {
                float ax, az, bx, bz, ex, ez, len;
                vring_t *va, *vb;
                if (layer_occ(layer, neighbor(cell, d))) continue;
                cell_corner(cell, d, &ax, &az);
                cell_corner(cell, (d + 1) & 3, &bx, &bz);
                ex = bx - ax; ez = bz - az;
                len = sqrtf(ex * ex + ez * ez);
                if (len < 1e-8f) continue;
                ex /= len; ez /= len;
                va = &g_ring[layer][corner_vid(cell, d)];
                vb = &g_ring[layer][corner_vid(cell, (d + 1) & 3)];
                va->nout++; va->out[0] = ex; va->out[1] = ez; va->lout = len;
                vb->nin++;  vb->in[0] = ex;  vb->in[1] = ez;  vb->lin = len;
            }
        }
    }
}

static int ring_round(int layer, int vid)
{
    const vring_t *r = &g_ring[layer][vid];
    return r->nin == 1 && r->nout == 1;
}

/* fillet tangent length at a vertex: the wanted length, limited so the two
 * fillets at the ends of a short edge can never overlap.  It only depends on
 * the vertex, so both edges meeting there agree on it. */
static float ring_tangent(int layer, int vid, float want)
{
    const vring_t *r = &g_ring[layer][vid];
    float lim = ((r->lin < r->lout) ? r->lin : r->lout) * 0.46f;
    return (want < lim) ? want : lim;
}

/* point s in [0,1] on the fillet around (vx,vz), pushed out by off along the
 * local outward normal n (the outward side of a directed edge e is (ez,-ex)) */
static void fillet_point(const vring_t *r, float vx, float vz, float t, float s,
                         float off, float y, float *p, float *n)
{
    float a = (1 - s) * (1 - s), b = 2 * s * (1 - s), c = s * s;
    float tx = (1 - s) * r->in[0] + s * r->out[0];
    float tz = (1 - s) * r->in[1] + s * r->out[1];
    float len = sqrtf(tx * tx + tz * tz);
    if (len < 1e-6f) { tx = r->out[0]; tz = r->out[1]; len = 1; }
    tx /= len; tz /= len;
    n[0] = tz; n[1] = 0; n[2] = -tx;
    p[0] = a * (vx - t * r->in[0]) + b * vx + c * (vx + t * r->out[0]) + n[0] * off;
    p[1] = y;
    p[2] = a * (vz - t * r->in[1]) + b * vz + c * (vz + t * r->out[1]) + n[2] * off;
}

/* smooth vertical band around a fillet: off0 at the foot, off1 at the head */
static void fillet_strip(meshb_t *m, const vring_t *r, float vx, float vz, float t,
                         float y0, float y1, float off0, float off1,
                         const float *col, uint32_t seed)
{
    float b0[3], t0[3], n0[3], b1[3], t1[3], n1[3];
    /* a battered face leans back: tilt the normals to match the flat runs */
    float tilt = (y1 > y0) ? (off0 - off1) / (y1 - y0) : 0.0f;
    float k = 1.0f / sqrtf(1.0f + tilt * tilt);
    int i;
    fillet_point(r, vx, vz, t, 0, off0, y0, b0, n0);
    fillet_point(r, vx, vz, t, 0, off1, y1, t0, n0);
    n0[0] *= k; n0[1] = tilt * k; n0[2] *= k;
    for (i = 1; i <= FILLET_SEG; i++) {
        float s = (float)i / FILLET_SEG;
        fillet_point(r, vx, vz, t, s, off0, y0, b1, n1);
        fillet_point(r, vx, vz, t, s, off1, y1, t1, n1);
        n1[0] *= k; n1[1] = tilt * k; n1[2] *= k;
        emit_quad_n(m, b0, b1, t1, t0, n0, n1, n1, n0, col, seed);
        memcpy(b0, b1, sizeof(b0)); memcpy(t0, t1, sizeof(t0)); memcpy(n0, n1, sizeof(n0));
    }
}

/* horizontal fan closing a fillet at height y (lid over a rounded corner) */
static void fillet_cap(meshb_t *m, const vring_t *r, float vx, float vz, float t,
                       float y, float off, const float *col, uint32_t seed)
{
    float c[3] = { vx, y, vz }, p0[3], p1[3], n[3];
    int i;
    fillet_point(r, vx, vz, t, 0, off, y, p0, n);
    for (i = 1; i <= FILLET_SEG; i++) {
        fillet_point(r, vx, vz, t, (float)i / FILLET_SEG, off, y, p1, n);
        emit_tri(m, c, p0, p1, col, seed);
        memcpy(p0, p1, sizeof(p0));
    }
}

/* ---- wall frame: world-unit coordinates on one wall plane ---------------- */
typedef struct {
    float A[3];     /* start of the wall at floor level              */
    float e[3];     /* unit direction along the wall                 */
    float n[3];     /* unit outward normal                           */
    float y0;       /* floor height                                  */
    float len, h;   /* extent along the wall / upwards               */
} wf_t;

/* x along the wall from A, y above the floor, pushed out by off */
static void wf_pt(const wf_t *w, float x, float y, float off, float *out)
{
    out[0] = w->A[0] + w->e[0] * x + w->n[0] * off;
    out[1] = w->y0 + y;
    out[2] = w->A[2] + w->e[2] * x + w->n[2] * off;
}

static void wf_rect(meshb_t *m, const wf_t *w, float x0, float x1, float ya, float yb,
                    float off, const float *col, uint32_t seed)
{
    float p0[3], p1[3], p2[3], p3[3];
    wf_pt(w, x0, ya, off, p0); wf_pt(w, x1, ya, off, p1);
    wf_pt(w, x1, yb, off, p2); wf_pt(w, x0, yb, off, p3);
    emit_quad(m, p0, p1, p2, p3, col, seed);
}

/* a block standing proud of the wall from off0 to off1: front + four sides,
 * each side lit by its own direction so the relief really reads as depth */
static void wf_box(meshb_t *m, const wf_t *w, float x0, float x1, float ya, float yb,
                   float off0, float off1, const float *col, uint32_t seed)
{
    float f[4][3], b[4][3];
    float ao = m->ao;
    wf_pt(w, x0, ya, off1, f[0]); wf_pt(w, x1, ya, off1, f[1]);
    wf_pt(w, x1, yb, off1, f[2]); wf_pt(w, x0, yb, off1, f[3]);
    wf_pt(w, x0, ya, off0, b[0]); wf_pt(w, x1, ya, off0, b[1]);
    wf_pt(w, x1, yb, off0, b[2]); wf_pt(w, x0, yb, off0, b[3]);
    set_hint(m, w->n[0], 0, w->n[2]);
    emit_quad(m, f[0], f[1], f[2], f[3], col, seed);
    set_hint(m, 0, 1, 0);
    emit_quad(m, b[3], b[2], f[2], f[3], col, seed);
    set_hint(m, -w->e[0], 0, -w->e[2]);
    emit_quad(m, b[0], f[0], f[3], b[3], col, seed);
    set_hint(m, w->e[0], 0, w->e[2]);
    emit_quad(m, b[1], f[1], f[2], b[2], col, seed);
    m->ao = ao * 0.78f;
    set_hint(m, 0, -1, 0);
    emit_quad(m, b[0], b[1], f[1], f[0], col, seed);
    m->ao = ao;
    set_hint(m, w->n[0], 0, w->n[2]);
}

/* running-bond masonry between x0..x1, ya..yb: every block is its own quad
 * with a little shade jitter and alternate courses are offset by half a
 * block, so the surface reads as laid brick / stone at any zoom without thin
 * lines that would alias.  off_bot/off_top give the face a batter. */
static void wf_masonry(meshb_t *m, const wf_t *w, float x0, float x1,
                       float ya, float yb, float off_bot, float off_top,
                       float course, float blen, const float *base,
                       uint32_t seed, float contrast, int bricks)
{
    int nc = (int)((yb - ya) / course + 0.5f), r, i, c;
    if (nc < 1) nc = 1;
    for (r = 0; r < nc; r++) {
        float c0 = ya + (yb - ya) * (float)r / nc;
        float c1 = ya + (yb - ya) * (float)(r + 1) / nc;
        float o0 = off_bot + (off_top - off_bot) * (float)r / nc;
        float o1 = off_bot + (off_top - off_bot) * (float)(r + 1) / nc;
        float x = x0 - ((r & 1) ? blen * 0.5f : 0.0f)
                     - blen * 0.3f * hash01(seed, r, 31);
        for (i = 0; x < x1 - 1e-4f; i++, x += blen) {
            float xa = (x < x0) ? x0 : x;
            float xb = (x + blen > x1) ? x1 : x + blen;
            float k, col[3], p0[3], p1[3], p2[3], p3[3];
            if (xb - xa < 0.004f) continue;
            k = 1.0f + ((r & 1) ? 0.012f : -0.012f)
                     + (hash01(seed, r * 64 + i, 37) - 0.5f) * contrast;
            for (c = 0; c < 3; c++) col[c] = base[c] * k;
            if (bricks && hash01(seed, r * 64 + i, 41) < 0.06f) {
                /* a patch of bare brick showing through the render */
                col[0] = base[0] * 0.80f + 0.10f;
                col[1] = base[1] * 0.74f + 0.03f;
                col[2] = base[2] * 0.72f + 0.01f;
            }
            wf_pt(w, xa, c0, o0, p0); wf_pt(w, xb, c0, o0, p1);
            wf_pt(w, xb, c1, o1, p2); wf_pt(w, xa, c1, o1, p3);
            emit_quad_k(m, p0, p1, p2, p3, col, seed, 1.0f, 1.0f);
        }
    }
}

/* outline of an opening centred at xc: half-width hw from sill ya to spring
 * yb, plus an optional round head of the given rise.  Bottom-left first. */
#define OPN_MAX 16
static int opening_outline(float xc, float hw, float ya, float yb, float rise,
                           float (*o)[2])
{
    int n = 0, s, seg = 8;
    o[n][0] = xc - hw; o[n][1] = ya; n++;
    o[n][0] = xc + hw; o[n][1] = ya; n++;
    if (rise <= 0) {
        o[n][0] = xc + hw; o[n][1] = yb; n++;
        o[n][0] = xc - hw; o[n][1] = yb; n++;
    } else {
        for (s = 0; s <= seg; s++) {
            float a = 3.14159265f * (float)s / seg;
            o[n][0] = xc + hw * cosf(a);
            o[n][1] = yb + rise * sinf(a);
            n++;
        }
    }
    return n;
}

/* a framed opening with real depth: a surround standing `proud` of the wall
 * (face + outer returns), deep shadowed inner reveals, and the glass / door
 * leaf set back at `depth`.  fw = surround width, fb = its bottom bar. */
static void wf_opening(meshb_t *m, const wf_t *w, float xc, float hw,
                       float ya, float yb, float rise, float fw, float fb,
                       float proud, float depth,
                       const float *frame, const float *fill, uint32_t seed)
{
    float I[OPN_MAX][2], O[OPN_MAX][2];
    float cen[3], ao = m->ao;
    int n, i, mode = m->mode;

    n = opening_outline(xc, hw, ya, yb, rise, I);
    opening_outline(xc, hw + fw, ya - fb, (rise > 0) ? yb : yb + fw,
                    (rise > 0) ? rise + fw : 0, O);
    wf_pt(w, xc, (ya + yb) * 0.5f, proud * 0.5f, cen);

    for (i = 0; i < n; i++) {
        int j = (i + 1) % n;
        float a[3], b[3], c[3], d[3], a0[3], b0[3], mid[3];
        /* surround face */
        wf_pt(w, I[i][0], I[i][1], proud, a); wf_pt(w, I[j][0], I[j][1], proud, b);
        wf_pt(w, O[j][0], O[j][1], proud, c); wf_pt(w, O[i][0], O[i][1], proud, d);
        m->mode = mode;
        set_hint(m, w->n[0], 0, w->n[2]);
        emit_quad(m, a, b, c, d, frame, seed);
        m->mode = MESH_MAIN;
        /* outer return: surround face back to the wall */
        wf_pt(w, O[i][0], O[i][1], 0, a0); wf_pt(w, O[j][0], O[j][1], 0, b0);
        mid[0] = (c[0] + d[0]) * 0.5f; mid[1] = (c[1] + d[1]) * 0.5f; mid[2] = (c[2] + d[2]) * 0.5f;
        set_hint(m, mid[0] - cen[0], mid[1] - cen[1], mid[2] - cen[2]);
        emit_quad(m, d, c, b0, a0, frame, seed);
        /* inner reveal: surround face back to the recessed leaf */
        wf_pt(w, I[i][0], I[i][1], depth, a0); wf_pt(w, I[j][0], I[j][1], depth, b0);
        mid[0] = (a[0] + b[0]) * 0.5f; mid[1] = (a[1] + b[1]) * 0.5f; mid[2] = (a[2] + b[2]) * 0.5f;
        set_hint(m, cen[0] - mid[0], cen[1] - mid[1], cen[2] - mid[2]);
        m->ao = ao * 0.74f;
        emit_quad(m, a, b, b0, a0, frame, seed);
        m->ao = ao;
    }

    /* the recessed leaf, sitting in the shade of its own surround; a NULL
     * fill leaves the opening empty (a true through-hole) */
    if (fill) {
        m->mode = mode;
        set_hint(m, w->n[0], 0, w->n[2]);
        m->ao = ao * 0.82f;
        {
            float c0[3], p0[3], p1[3];
            wf_pt(w, xc, (ya + yb) * 0.5f, depth, c0);
            for (i = 0; i < n; i++) {
                int j = (i + 1) % n;
                wf_pt(w, I[i][0], I[i][1], depth, p0);
                wf_pt(w, I[j][0], I[j][1], depth, p1);
                emit_tri(m, c0, p0, p1, fill, seed + 3);
            }
        }
        m->ao = ao;
    }
}

/* a true through-opening in a wall face: masonry laid around the arch (side
 * strips, head strip and curved spandrels), a proud stone rim whose inner
 * reveals run deep into the wall, and a passage floor.  No leaf: the hole
 * reads straight through to whatever stands behind the wall. */
static void cut_gate(meshb_t *m, const wf_t *w, float ta, float tb,
                     float xc, float hw, float yb, float rise,
                     float course, float blen, float contrast,
                     const float *base, uint32_t seed, float depth)
{
    float top = yb + rise, x0 = xc - hw, x1 = xc + hw;
    float stone[3] = { 0.80f, 0.76f, 0.68f };
    int s, mode = m->mode;
    m->mode = MESH_REFL;
    wf_rect(m, w, ta, x0, 0, FLOOR_H, 0, base, seed);
    wf_rect(m, w, x1, w->len - tb, 0, FLOOR_H, 0, base, seed);
    wf_rect(m, w, x0, x1, top, FLOOR_H, 0, base, seed);
    m->mode = MESH_MAIN;
    wf_masonry(m, w, ta, x0, 0, FLOOR_H, 0, 0, course, blen, base, seed,
               contrast, 1);
    wf_masonry(m, w, x1, w->len - tb, 0, FLOOR_H, 0, 0, course, blen, base,
               seed + 1, contrast, 1);
    wf_masonry(m, w, x0, x1, top, FLOOR_H, 0, 0, course, blen, base,
               seed + 2, contrast, 1);
    m->mode = MESH_BOTH;
    set_hint(m, w->n[0], 0, w->n[2]);
    for (s = 0; s < 8; s++) {
        float a0 = 3.14159265f * (float)s / 8, a1 = 3.14159265f * (float)(s + 1) / 8;
        float p0[3], p1[3], p2[3], p3[3];
        wf_pt(w, xc + hw * cosf(a0), yb + rise * sinf(a0), 0, p0);
        wf_pt(w, xc + hw * cosf(a1), yb + rise * sinf(a1), 0, p1);
        wf_pt(w, xc + hw * cosf(a1), top, 0, p2);
        wf_pt(w, xc + hw * cosf(a0), top, 0, p3);
        emit_quad(m, p0, p1, p2, p3, base, seed + 10 + s);
    }
    /* rim + deep inner reveals, empty inside */
    wf_opening(m, w, xc, hw, 0.0f, yb, rise, 0.05f, 0.0f, 0.020f, -depth,
               stone, NULL, seed + 40);
    /* passage floor running into the tunnel */
    m->mode = MESH_MAIN;
    set_hint(m, 0, 1, 0);
    {
        float p0[3], p1[3], p2[3], p3[3], fl[3];
        for (s = 0; s < 3; s++) fl[s] = base[s] * 0.62f;
        wf_pt(w, x0, 0, 0, p0); wf_pt(w, x1, 0, 0, p1);
        wf_pt(w, x1, 0, -depth, p2); wf_pt(w, x0, 0, -depth, p3);
        emit_quad(m, p0, p1, p2, p3, fl, seed + 60);
    }
    m->mode = mode;
    set_hint(m, w->n[0], 0, w->n[2]);
}

/* louvred shutter: a thin proud board whose face is a stack of slats */
static void wf_shutter(meshb_t *m, const wf_t *w, float x0, float x1,
                       float ya, float yb, const float *col, uint32_t seed)
{
    int s, ns = 6;
    wf_box(m, w, x0, x1, ya, yb, 0.0f, 0.020f, col, seed);
    for (s = 0; s < ns; s++) {
        float s0 = ya + 0.012f + (yb - ya - 0.024f) * (float)s / ns;
        float s1 = ya + 0.012f + (yb - ya - 0.024f) * (float)(s + 1) / ns;
        float p0[3], p1[3], p2[3], p3[3];
        wf_pt(w, x0 + 0.010f, s0, 0.023f, p0); wf_pt(w, x1 - 0.010f, s0, 0.023f, p1);
        wf_pt(w, x1 - 0.010f, s1, 0.023f, p2); wf_pt(w, x0 + 0.010f, s1, 0.023f, p3);
        emit_quad_k(m, p0, p1, p2, p3, col, seed, 0.80f, 1.10f);
    }
}

/* one window: surround, recessed glass with glazing bars, sill, and maybe
 * shutters or a little iron balcony */
static void wf_window(meshb_t *m, const wf_t *w, int cell, int key, int l,
                      float xc, float hw, const float *base, uint32_t seed)
{
    const float frame[3] = { 0.95f, 0.93f, 0.88f };
    const float glass[3] = { 0.20f, 0.27f, 0.36f };
    const float sill[3]  = { 0.88f, 0.86f, 0.81f };
    const float iron[3]  = { 0.27f, 0.26f, 0.25f };
    int arched  = hash01(cell, key, 80) < 0.38f;
    int shutter = hash01(cell, key, 84) < 0.30f;
    int balcony = (l > 0) && hash01(cell, key, 88) < 0.24f;
    float ya = 0.22f, yb = arched ? 0.44f : 0.52f;
    float rise = arched ? hw : 0.0f;
    float fw = 0.032f, top = yb + rise;
    int mode = m->mode;

    if (xc - hw - fw - 0.085f < 0.03f || xc + hw + fw + 0.085f > w->len - 0.03f)
        shutter = 0;

    wf_opening(m, w, xc, hw, ya, yb, rise, fw, fw, 0.046f, 0.006f, frame, glass, seed);

    m->mode = MESH_MAIN;
    /* glazing bars */
    wf_rect(m, w, xc - 0.009f, xc + 0.009f, ya, top, 0.011f, frame, seed + 20);
    wf_rect(m, w, xc - hw, xc + hw, ya + (yb - ya) * 0.56f - 0.008f,
            ya + (yb - ya) * 0.56f + 0.008f, 0.011f, frame, seed + 21);
    if (!arched)                                       /* lintel */
        wf_box(m, w, xc - hw - fw - 0.018f, xc + hw + fw + 0.018f,
               yb + fw, yb + fw + 0.026f, 0.0f, 0.060f, sill, seed + 22);
    if (shutter) {
        float sh[3] = { base[0] * 0.55f + 0.04f, base[1] * 0.55f + 0.08f, base[2] * 0.55f + 0.07f };
        wf_shutter(m, w, xc - hw - fw - 0.080f, xc - hw - fw - 0.004f, ya, yb, sh, seed + 24);
        wf_shutter(m, w, xc + hw + fw + 0.004f, xc + hw + fw + 0.080f, ya, yb, sh, seed + 25);
    }
    if (balcony) {
        float bw = hw + fw + 0.055f, by = ya - fw - 0.03f;
        int k;
        m->mode = mode;
        wf_box(m, w, xc - bw, xc + bw, by - 0.035f, by, 0.0f, 0.17f, sill, seed + 30);
        m->mode = MESH_MAIN;
        wf_box(m, w, xc - bw, xc + bw, by + 0.150f, by + 0.172f, 0.148f, 0.172f, iron, seed + 31);
        for (k = 0; k < 7; k++) {
            float bx = xc - bw + 0.012f + (2.0f * bw - 0.024f) * (float)k / 6.0f;
            wf_rect(m, w, bx - 0.008f, bx + 0.008f, by, by + 0.150f, 0.166f, iron, seed + 32 + k);
        }
        /* side returns of the railing */
        {
            float a[3], b[3], c[3], d[3];
            int s;
            for (s = 0; s < 2; s++) {
                float sx = (s == 0) ? xc - bw : xc + bw;
                wf_pt(w, sx, by + 0.150f, 0.0f, a); wf_pt(w, sx, by + 0.150f, 0.172f, b);
                wf_pt(w, sx, by + 0.172f, 0.172f, c); wf_pt(w, sx, by + 0.172f, 0.0f, d);
                set_hint(m, (s == 0) ? -w->e[0] : w->e[0], 0, (s == 0) ? -w->e[2] : w->e[2]);
                emit_quad(m, a, b, c, d, iron, seed + 40 + s);
            }
            set_hint(m, w->n[0], 0, w->n[2]);
        }
    } else {
        m->mode = mode;
        wf_box(m, w, xc - hw - fw - 0.028f, xc + hw + fw + 0.028f,
               ya - fw - 0.036f, ya - fw, 0.0f, 0.078f, sill, seed + 23);
    }
    m->mode = mode;
}

/* ground-floor door: deep round-arched stone surround with a keystone, a
 * planked leaf with a knob, and a threshold step */
static void wf_door(meshb_t *m, const wf_t *w, float xc, uint32_t seed)
{
    const float frame[3] = { 0.93f, 0.91f, 0.85f };
    const float sill[3]  = { 0.84f, 0.82f, 0.77f };
    const float brass[3] = { 0.86f, 0.70f, 0.30f };
    float wood[3];
    float hw = 0.112f, yb = 0.33f, fw = 0.042f;
    float pick = hash01(seed, 3, 91);
    int mode = m->mode, k;

    if (pick < 0.34f)      { wood[0] = 0.40f; wood[1] = 0.27f; wood[2] = 0.18f; }
    else if (pick < 0.67f) { wood[0] = 0.24f; wood[1] = 0.40f; wood[2] = 0.38f; }
    else                   { wood[0] = 0.52f; wood[1] = 0.22f; wood[2] = 0.18f; }

    wf_opening(m, w, xc, hw, 0.0f, yb, hw, fw, 0.0f, 0.056f, 0.006f, frame, wood, seed);

    m->mode = MESH_MAIN;
    for (k = 0; k < 4; k++) {                          /* planks */
        float x0 = xc - hw + 2.0f * hw * (float)k / 4.0f;
        float x1 = xc - hw + 2.0f * hw * (float)(k + 1) / 4.0f;
        float p0[3], p1[3], p2[3], p3[3];
        float ao = m->ao;
        m->ao = ao * 0.82f;
        wf_pt(w, x0 + 0.004f, 0.0f, 0.010f, p0); wf_pt(w, x1 - 0.004f, 0.0f, 0.010f, p1);
        wf_pt(w, x1 - 0.004f, yb, 0.010f, p2);   wf_pt(w, x0 + 0.004f, yb, 0.010f, p3);
        emit_quad_k(m, p0, p1, p2, p3, wood, seed + 50 + k,
                    (k & 1) ? 1.10f : 0.96f, (k & 1) ? 1.16f : 1.02f);
        m->ao = ao;
    }
    wf_box(m, w, xc + hw * 0.50f, xc + hw * 0.50f + 0.022f, yb * 0.50f, yb * 0.50f + 0.022f,
           0.010f, 0.030f, brass, seed + 60);
    wf_box(m, w, xc - 0.026f, xc + 0.026f, yb + hw - 0.004f, yb + hw + fw + 0.016f,
           0.0f, 0.072f, sill, seed + 61);                     /* keystone */
    m->mode = mode;
    wf_box(m, w, xc - hw - fw - 0.03f, xc + hw + fw + 0.03f, 0.0f, 0.036f,
           0.0f, 0.10f, sill, seed + 62);                      /* step */
}

/* one exposed wall face plus its procedural decoration; plain = bridge face
 * (bare masonry, the arch opening is added separately) */
static void build_wall(meshb_t *m, int cell, int l, int dir, const float *base,
                       int plain, int curtain, int gate)
{
    wf_t w;
    float ax, az, bx, bz, len, ta = 0, tb = 0, r;
    float ao_save = m->ao;
    uint32_t seed = hash3(cell, l * 4 + dir, 101);
    int k0 = dir, k1 = (dir + 1) & 3, c;
    int va = corner_vid(cell, k0), vb = corner_vid(cell, k1);
    int round_a, round_b;

    cell_corner(cell, k0, &ax, &az);
    cell_corner(cell, k1, &bx, &bz);
    w.e[0] = bx - ax; w.e[1] = 0; w.e[2] = bz - az;
    len = sqrtf(w.e[0] * w.e[0] + w.e[2] * w.e[2]);
    if (len < 1e-8f) return;
    w.e[0] /= len; w.e[2] /= len;
    w.n[0] = w.e[2]; w.n[1] = 0; w.n[2] = -w.e[0];
    w.A[0] = ax; w.A[1] = l * FLOOR_H; w.A[2] = az;
    w.y0 = l * FLOOR_H; w.len = len; w.h = FLOOR_H;

    /* a convex corner between two exposed faces of this block is rounded;
     * the fillet belongs to the face that starts at the corner */
    round_a = ring_round(l, va) && !occupied_at(neighbor(cell, (dir + 3) & 3), l);
    round_b = ring_round(l, vb) && !occupied_at(neighbor(cell, (dir + 1) & 3), l);
    if (round_a) ta = ring_tangent(l, va, WALL_T);
    if (round_b) tb = ring_tangent(l, vb, WALL_T);

    set_hint(m, w.n[0], 0, w.n[2]);

    /* the wall itself: ground floors sit in a touch more shadow.  The mirror
     * image gets one plain quad, the real wall is laid in courses. */
    m->ao = ao_save * (l == 0 ? 0.94f : 1.0f);
    if (gate) {
        /* a through arch: masonry around the hole, deep reveals, no leaf */
        cut_gate(m, &w, ta, len - tb, len * 0.5f,
                 len * (curtain ? 0.33f : 0.29f),
                 FLOOR_H * 0.50f, FLOOR_H * (curtain ? 0.30f : 0.25f),
                 curtain ? FLOOR_H / 3.0f : FLOOR_H / 8.0f,
                 curtain ? 0.45f : 0.25f, curtain ? 0.035f : 0.055f,
                 base, seed, 0.6f);
    } else {
        m->mode = MESH_REFL;
        wf_rect(m, &w, ta, len - tb, 0, FLOOR_H, 0, base, seed);
        m->mode = MESH_MAIN;
        if (curtain)
            wf_masonry(m, &w, ta, len - tb, 0, FLOOR_H, 0, 0, FLOOR_H / 3.0f, 0.45f,
                       base, seed, 0.035f, 1);   /* big smooth ashlar blocks */
        else
            wf_masonry(m, &w, ta, len - tb, 0, FLOOR_H, 0, 0, FLOOR_H / 8.0f, 0.25f,
                       base, seed, 0.055f, 1);
        m->mode = MESH_BOTH;
    }
    if (round_a) {
        const vring_t *rg = &g_ring[l][va];
        float t = ta;
        float band[3];
        for (c = 0; c < 3; c++) band[c] = base[c] * 0.84f;
        fillet_strip(m, rg, ax, az, t, w.y0, w.y0 + FLOOR_H, 0, 0, base, seed);
        m->mode = MESH_MAIN;
        if (!plain)
            fillet_strip(m, rg, ax, az, t, w.y0 + FLOOR_H - 0.05f, w.y0 + FLOOR_H,
                         0.016f, 0.016f, band, seed + 2);
        /* lids over the cut-off corner wedge, above and below */
        set_hint(m, 0, 1, 0);
        fillet_cap(m, rg, ax, az, t, w.y0 + FLOOR_H, 0, base, seed + 1);
        fillet_cap(m, rg, ax, az, t, w.y0, 0, (l == 0) ? g_pave : base, seed + 1);
        set_hint(m, w.n[0], 0, w.n[2]);
        m->mode = MESH_BOTH;
    }
    m->ao = ao_save;

    if (plain) { m->hint_on = 0; return; }

    /* floor band: a proud moulding at the top of each floor */
    {
        float band[3];
        for (c = 0; c < 3; c++) band[c] = base[c] * 0.84f;
        m->mode = MESH_MAIN;
        wf_box(m, &w, ta, len - tb, FLOOR_H - 0.05f, FLOOR_H, 0.0f, 0.016f, band, seed + 3);
        m->mode = MESH_BOTH;
    }

    /* curtain wall: sparse tiny square windows in two rows; the gate storey
     * of the gate cell carries lanterns flanking the arch instead */
    if (curtain) {
        int low = (l == cell_lowest(cell)), i;
        if (curtain && low && gate) {
            float warm[3] = { 1.0f, 0.82f, 0.45f };
            float B[3] = { w.A[0] + w.e[0] * len, w.A[1], w.A[2] + w.e[2] * len };
            wall_rect(m, w.A, B, w.y0, w.y0 + FLOOR_H, w.n,
                      0.10f, 0.018f, 0.30f, 0.44f, 0.03f, warm, seed + 400);
            wall_rect(m, w.A, B, w.y0, w.y0 + FLOOR_H, w.n,
                      0.90f, 0.018f, 0.30f, 0.44f, 0.03f, warm, seed + 401);
        } else {
            float hw = low ? 0.045f : 0.055f;
            for (i = 0; i < 2; i++) {
                float xc = len * (i ? 0.70f : 0.30f);
                wf_window(m, &w, cell, l * 4 + dir + i * 128, l, xc, hw, base,
                          seed + 300 + i * 100);
            }
        }
        m->hint_on = 0;
        m->mode = MESH_BOTH;
        return;
    }

    r = hash01(cell, l * 4 + dir, 55);
    if (l == 0 && r < 0.42f && len > 0.62f) {
        float xc = len * (0.32f + 0.36f * hash01(cell, dir, 71));
        wf_door(m, &w, xc, seed + 5);
        if (len > 0.9f && hash01(cell, dir, 72) < 0.6f) {
            float wc = (xc < len * 0.5f) ? len - 0.24f : 0.24f;
            wf_window(m, &w, cell, l * 4 + dir + 64, l, wc, 0.078f, base, seed + 100);
        }
    } else {
        int nw = (r > 0.50f && len > 0.86f) ? 2 : 1;
        int i;
        if (len < 0.5f) nw = 0;
        for (i = 0; i < nw; i++) {
            float xc = (nw == 1) ? len * 0.5f : (i == 0 ? len * 0.27f : len * 0.73f);
            float hw = (nw == 1) ? 0.125f : 0.092f;
            wf_window(m, &w, cell, l * 4 + dir + i * 128, l, xc, hw, base,
                      seed + 200 + i * 100);
        }
    }
    m->hint_on = 0;
    m->mode = MESH_BOTH;
}

/* ---- quay / seawall ------------------------------------------------------ *
 * The town stands on a stone quay: the footprint of all ground-floor houses
 * and gardens, widened by an apron, with a battered coursed-stone seawall
 * dropping to the waterline, a light coping along its top edge and a line of
 * foam where it meets the water.  Its outline is rounded at every corner. */
#define QUAY_TC      0.44f          /* tangent length on concave quay corners */
#define QUAY_LIP     0.028f         /* coping overhang                        */
#define QUAY_COPE    0.065f         /* coping height                          */
#define QUAY_FOAM    0.06f          /* foam width at the waterline            */
#define QUAY_COURSES 3

static float quay_tangent(int vid)
{
    const vring_t *r = &g_ring[QUAY_LAYER][vid];
    float cross = r->in[0] * r->out[1] - r->in[1] * r->out[0];
    return ring_tangent(QUAY_LAYER, vid, (cross < -0.3f) ? QUAY_TC : QUAY_T);
}

/* flat horizontal band around a fillet between two offsets */
static void fillet_band(meshb_t *m, const vring_t *r, float vx, float vz, float t,
                        float y, float off0, float off1,
                        const float *col, uint32_t seed)
{
    float a0[3], a1[3], b0[3], b1[3], n[3];
    int i;
    fillet_point(r, vx, vz, t, 0, off0, y, a0, n);
    fillet_point(r, vx, vz, t, 0, off1, y, a1, n);
    for (i = 1; i <= FILLET_SEG; i++) {
        float s = (float)i / FILLET_SEG;
        fillet_point(r, vx, vz, t, s, off0, y, b0, n);
        fillet_point(r, vx, vz, t, s, off1, y, b1, n);
        emit_quad(m, a0, b0, b1, a1, col, seed);
        memcpy(a0, b0, sizeof(a0)); memcpy(a1, b1, sizeof(a1));
    }
}

/* foam: white against the wall (a0-b0), fading into the water (a1-b1) */
static void foam_quad(meshb_t *m, const float *a0, const float *b0,
                      const float *b1, const float *a1)
{
    static const float white[3] = { 0.94f, 0.97f, 0.97f };
    static const float none[3] = { 0.0f, 0.0f, 0.0f };
    emit_tri_raw(m, a0, b0, b1, white, white, none, 0.0f, 0.0f, 1.0f);
    emit_tri_raw(m, a0, b1, a1, white, none, none, 0.0f, 1.0f, 1.0f);
}

static void build_quay(meshb_t *m)
{
    const float H = -WATER_Y;                   /* wall height above the water */
    const float foot = QUAY_W + QUAY_BATTER;    /* wall offset at the waterline */
    const float hc = (H - QUAY_COPE) / QUAY_COURSES;
    float wet[3];
    int cell, d, c;

    for (c = 0; c < 3; c++) wet[c] = g_stone[c] * 0.80f;

    for (cell = 0; cell < NN; cell++) {
        float cx[4], cz[4];
        if (!g_quay[cell]) continue;
        for (d = 0; d < 4; d++) cell_corner(cell, d, &cx[d], &cz[d]);

        /* paved top where no house covers it */
        if (!g_blk[cell][0]) {
            float p[4][3];
            for (d = 0; d < 4; d++) { p[d][0] = cx[d]; p[d][1] = 0; p[d][2] = cz[d]; }
            m->mode = MESH_MAIN;
            set_hint(m, 0, 1, 0);
            emit_quad(m, p[0], p[3], p[2], p[1], g_pave, hash3(cell, 3, 707));
        }

        for (d = 0; d < 4; d++) {
            int d1 = (d + 1) & 3, i;
            int va = corner_vid(cell, d), vb = corner_vid(cell, d1);
            const vring_t *ra = &g_ring[QUAY_LAYER][va];
            wf_t w;
            float len, ta = 0, tb = 0, x0, x1, x;
            float p0[3], p1[3], p2[3], p3[3];
            uint32_t seed = hash3(cell, d, 717);

            if (layer_occ(QUAY_LAYER, neighbor(cell, d))) continue;
            w.e[0] = cx[d1] - cx[d]; w.e[1] = 0; w.e[2] = cz[d1] - cz[d];
            len = sqrtf(w.e[0] * w.e[0] + w.e[2] * w.e[2]);
            if (len < 1e-6f) continue;
            w.e[0] /= len; w.e[2] /= len;
            w.n[0] = w.e[2]; w.n[1] = 0; w.n[2] = -w.e[0];
            w.A[0] = cx[d]; w.A[1] = WATER_Y; w.A[2] = cz[d];
            w.y0 = WATER_Y; w.len = len; w.h = H;
            if (ring_round(QUAY_LAYER, va)) ta = quay_tangent(va);
            if (ring_round(QUAY_LAYER, vb)) tb = quay_tangent(vb);
            x0 = ta; x1 = len - tb;
            m->ao = 1.0f;

            /* ---- straight run ------------------------------------------ */
            /* the mirror image gets one plain battered face */
            set_hint(m, w.n[0], 0, w.n[2]);
            m->mode = MESH_REFL;
            wf_pt(&w, x0, 0, foot, p0);   wf_pt(&w, x1, 0, foot, p1);
            wf_pt(&w, x1, H, QUAY_W, p2); wf_pt(&w, x0, H, QUAY_W, p3);
            emit_quad(m, p0, p1, p2, p3, g_stone, seed);
            m->mode = MESH_MAIN;
            /* coursed stone, the lowest course dark and wet */
            wf_masonry(m, &w, x0, x1, 0, hc, foot,
                       foot + (QUAY_W - foot) / QUAY_COURSES,
                       hc, 0.34f, wet, seed, 0.12f, 0);
            wf_masonry(m, &w, x0, x1, hc, H - QUAY_COPE,
                       foot + (QUAY_W - foot) / QUAY_COURSES, QUAY_W,
                       hc, 0.34f, g_stone, seed + 7, 0.13f, 0);
            /* coping: front, shadowed underside, top */
            wf_rect(m, &w, x0, x1, H - QUAY_COPE, H, QUAY_W + QUAY_LIP, g_cope, seed + 1);
            set_hint(m, 0, -1, 0);
            m->ao = 0.7f;
            wf_pt(&w, x0, H - QUAY_COPE, QUAY_W, p0);
            wf_pt(&w, x1, H - QUAY_COPE, QUAY_W, p1);
            wf_pt(&w, x1, H - QUAY_COPE, QUAY_W + QUAY_LIP, p2);
            wf_pt(&w, x0, H - QUAY_COPE, QUAY_W + QUAY_LIP, p3);
            emit_quad(m, p0, p1, p2, p3, g_cope, seed + 2);
            m->ao = 1.0f;
            set_hint(m, 0, 1, 0);
            wf_pt(&w, x0, H, QUAY_W, p0);            wf_pt(&w, x1, H, QUAY_W, p1);
            wf_pt(&w, x1, H, QUAY_W + QUAY_LIP, p2); wf_pt(&w, x0, H, QUAY_W + QUAY_LIP, p3);
            emit_quad(m, p0, p1, p2, p3, g_cope, seed + 1);
            /* apron paving: a row of flagstones of uneven length */
            for (i = 0, x = x0; x < x1 - 1e-4f; i++) {
                float xb = x + 0.22f + 0.14f * hash01(seed, i, 51);
                float k = 1.0f + (hash01(seed, i, 53) - 0.5f) * 0.09f;
                float col[3];
                if (xb > x1 - 0.08f) xb = x1;
                for (c = 0; c < 3; c++) col[c] = g_pave[c] * k;
                wf_pt(&w, x, H, 0, p0);       wf_pt(&w, xb, H, 0, p1);
                wf_pt(&w, xb, H, QUAY_W, p2); wf_pt(&w, x, H, QUAY_W, p3);
                emit_quad_k(m, p0, p1, p2, p3, col, seed, 1.0f, 1.0f);
                x = xb;
            }
            /* foam along the foot */
            wf_pt(&w, x0, 0.006f, foot - 0.004f, p0);
            wf_pt(&w, x1, 0.006f, foot - 0.004f, p1);
            wf_pt(&w, x1, 0.006f, foot + QUAY_FOAM, p2);
            wf_pt(&w, x0, 0.006f, foot + QUAY_FOAM, p3);
            foam_quad(m, p0, p1, p2, p3);

            /* ---- rounded corner at the start of this edge ---------------- */
            if (ta > 0) {
                float vx = cx[d], vz = cz[d], n[3];
                m->mode = MESH_REFL;
                fillet_strip(m, ra, vx, vz, ta, WATER_Y, 0, foot, QUAY_W, g_stone, seed);
                m->mode = MESH_MAIN;
                for (c = 0; c < QUAY_COURSES; c++) {
                    float k = 1.0f + (hash01(seed, c, 57) - 0.5f) * 0.08f;
                    float col[3];
                    int j;
                    for (j = 0; j < 3; j++) col[j] = ((c == 0) ? wet[j] : g_stone[j]) * k;
                    fillet_strip(m, ra, vx, vz, ta,
                                 WATER_Y + hc * c, WATER_Y + hc * (c + 1),
                                 foot + (QUAY_W - foot) * (float)c / QUAY_COURSES,
                                 foot + (QUAY_W - foot) * (float)(c + 1) / QUAY_COURSES,
                                 col, seed);
                }
                fillet_strip(m, ra, vx, vz, ta, -QUAY_COPE, 0,
                             QUAY_W + QUAY_LIP, QUAY_W + QUAY_LIP, g_cope, seed + 1);
                set_hint(m, 0, -1, 0);
                m->ao = 0.7f;
                fillet_band(m, ra, vx, vz, ta, -QUAY_COPE, QUAY_W, QUAY_W + QUAY_LIP,
                            g_cope, seed + 2);
                m->ao = 1.0f;
                set_hint(m, 0, 1, 0);
                fillet_band(m, ra, vx, vz, ta, 0, QUAY_W, QUAY_W + QUAY_LIP, g_cope, seed + 1);
                fillet_band(m, ra, vx, vz, ta, 0, 0, QUAY_W, g_pave, seed + 3);
                fillet_cap(m, ra, vx, vz, ta, 0, 0, g_pave, seed + 3);
                fillet_point(ra, vx, vz, ta, 0, foot - 0.004f, WATER_Y + 0.006f, p0, n);
                fillet_point(ra, vx, vz, ta, 0, foot + QUAY_FOAM, WATER_Y + 0.006f, p3, n);
                for (i = 1; i <= FILLET_SEG; i++) {
                    float s = (float)i / FILLET_SEG;
                    fillet_point(ra, vx, vz, ta, s, foot - 0.004f, WATER_Y + 0.006f, p1, n);
                    fillet_point(ra, vx, vz, ta, s, foot + QUAY_FOAM, WATER_Y + 0.006f, p2, n);
                    foam_quad(m, p0, p1, p2, p3);
                    memcpy(p0, p1, sizeof(p0)); memcpy(p3, p2, sizeof(p3));
                }
            }
        }
    }
    m->hint_on = 0;
    m->mode = MESH_BOTH;
    m->ao = 1.0f;
}

/* direction of a neighbour whose roof is exactly one floor above ours: a
 * stairway climbs from our roof deck up to it (Townscaper's rooftop stairs) */
static int stair_dir(int cell)
{
    int t = cell_top(cell), d;
    if (t < 0) return -1;
    for (d = 0; d < 4; d++) {
        int nb = neighbor(cell, d);
        if (nb >= 0 && cell_top(nb) == t + 1) return d;
    }
    return -1;
}

/* a short stone handrail wall along a deck edge a->b */
static void deck_rail(meshb_t *m, const float *a, const float *b, float y,
                      const float *col, uint32_t seed)
{
    float dx = b[0] - a[0], dz = b[2] - a[2];
    float len = sqrtf(dx * dx + dz * dz);
    float nx, nz, t = 0.045f, h = 0.13f;
    float p[4][3], q[4][3];
    int k, on = m->hint_on;
    if (len < 1e-8f) return;
    dx /= len; dz /= len;
    nx = -dz; nz = dx;
    p[0][0] = a[0] + nx * t; p[0][1] = y; p[0][2] = a[2] + nz * t;
    p[1][0] = b[0] + nx * t; p[1][1] = y; p[1][2] = b[2] + nz * t;
    p[2][0] = b[0] - nx * t; p[2][1] = y; p[2][2] = b[2] - nz * t;
    p[3][0] = a[0] - nx * t; p[3][1] = y; p[3][2] = a[2] - nz * t;
    for (k = 0; k < 4; k++) {
        q[k][0] = p[k][0]; q[k][1] = y + h; q[k][2] = p[k][2];
    }
    set_hint(m, 0, 1, 0);
    emit_quad(m, q[0], q[1], q[2], q[3], col, seed);          /* top  */
    set_hint(m, nx, 0, nz);
    emit_quad(m, p[0], p[1], q[1], q[0], col, seed + 1);      /* face */
    set_hint(m, -nx, 0, -nz);
    emit_quad(m, p[3], p[2], q[2], q[3], col, seed + 3);      /* face */
    set_hint(m, -dx, 0, -dz);
    emit_quad(m, p[0], p[3], q[3], q[0], col, seed + 5);      /* ends */
    set_hint(m, dx, 0, dz);
    emit_quad(m, p[1], p[2], q[2], q[1], col, seed + 6);
    m->hint_on = on;
}

/* open balustrade along a deck edge a->b: baluster posts + top rail + curb,
 * like the railed walkway on top of the reference curtain wall */
static void balustrade(meshb_t *m, const float *a, const float *b, float y,
                       const float *col, uint32_t seed)
{
    float dx = b[0] - a[0], dz = b[2] - a[2];
    float len = sqrtf(dx * dx + dz * dz);
    float x0, x1, z0, z1;
    int n, i;
    if (len < 1e-8f) return;
    dx /= len; dz /= len;
    n = (int)(len / 0.14f);
    if (n < 2) n = 2;
    for (i = 0; i <= n; i++) {
        float t = len * i / n, px = a[0] + dx * t, pz = a[2] + dz * t;
        emit_box(m, px - 0.016f, y, pz - 0.016f,
                 px + 0.016f, y + 0.15f, pz + 0.016f, col, seed + i * 3);
    }
    x0 = (a[0] < b[0] ? a[0] : b[0]) - 0.03f;
    x1 = (a[0] > b[0] ? a[0] : b[0]) + 0.03f;
    z0 = (a[2] < b[2] ? a[2] : b[2]) - 0.03f;
    z1 = (a[2] > b[2] ? a[2] : b[2]) + 0.03f;
    emit_box(m, x0, y + 0.15f, z0, x1, y + 0.19f, z1, col, seed + 90);
    emit_box(m, x0, y, z0, x1, y + 0.03f, z1, col, seed + 91);
}

/* roof colour derived from the wall colour: mostly the bright terracotta of
 * the reference, cool walls sometimes get slate -- stable per cell, with a
 * little jitter so a street of roofs is not monotonous */
static void roof_color(int cell, const float *wall, float *out)
{
    float base[3];
    float pick = hash01(cell, 77, 1);
    int c;
    if (wall[2] > wall[0] + 0.05f && pick < 0.45f) {
        base[0] = 0.42f; base[1] = 0.50f; base[2] = 0.58f;
    } else if (pick < 0.72f) {
        base[0] = 0.93f; base[1] = 0.47f; base[2] = 0.23f;
    } else {
        base[0] = 0.84f; base[1] = 0.38f; base[2] = 0.22f;
    }
    for (c = 0; c < 3; c++)
        out[c] = base[c] + (hash01(cell, 78, c) - 0.5f) * 0.06f;
}

/* lighter trim colour for ridges / eaves */
static void roof_trim(const float *rc, float *out)
{
    int c;
    for (c = 0; c < 3; c++) out[c] = rc[c] * 0.42f + 0.52f;
}

/* a little brick chimney with a stone cap, sitting on the roof surface */
static void build_chimney(meshb_t *m, float x, float z, float ybase, uint32_t seed)
{
    float body[3] = { 0.70f, 0.42f, 0.32f };
    float cap[3]  = { 0.88f, 0.86f, 0.80f };
    int on = m->hint_on;
    m->hint_on = 0;
    emit_box(m, x - 0.06f, ybase, z - 0.06f, x + 0.06f, ybase + 0.30f, z + 0.06f,
             body, seed);
    emit_box(m, x - 0.085f, ybase + 0.30f, z - 0.085f,
             x + 0.085f, ybase + 0.36f, z + 0.085f, cap, seed + 1);
    m->hint_on = on;
}

/* eave board hanging under an eave edge a->b; (ox,oz) is the roof centre so
 * the board is lit from its outer side */
static void roof_fascia(meshb_t *m, const float *a, const float *b,
                        const float *rc, float ox, float oz, uint32_t seed)
{
    float fa[3], fb[3], trim[3];
    roof_trim(rc, trim);
    fa[0] = a[0]; fa[1] = a[1] - 0.065f; fa[2] = a[2];
    fb[0] = b[0]; fb[1] = b[1] - 0.065f; fb[2] = b[2];
    set_hint(m, (a[0] + b[0]) * 0.5f - ox, 0, (a[2] + b[2]) * 0.5f - oz);
    emit_quad(m, a, b, fb, fa, trim, seed);
    set_hint(m, 0, 1, 0);
}

/* one tiled roof slope from the eave edge e0-e1 up to the ridge edge r0-r1
 * (pass the apex twice for a triangular hip face).  It is laid in courses:
 * each course is brightest at its exposed lower lip and darkest where it
 * slips under the course above, and the tiles along a course vary a little,
 * which is what makes it read as overlapping clay tiles. */
static void roof_slope(meshb_t *m, const float *e0, const float *e1,
                       const float *r1, const float *r0,
                       const float *rc, uint32_t seed, int courses)
{
    int r, s, c, mode = m->mode;
    const int NS = 4;

    m->mode = MESH_REFL;
    emit_quad(m, e0, e1, r1, r0, rc, seed);
    m->mode = MESH_MAIN;
    for (r = 0; r < courses; r++) {
        float v0 = (float)r / courses, v1 = (float)(r + 1) / courses;
        float a[3], b[3], cc[3], d[3];
        for (c = 0; c < 3; c++) {
            a[c]  = e0[c] + (r0[c] - e0[c]) * v0;
            b[c]  = e1[c] + (r1[c] - e1[c]) * v0;
            cc[c] = e1[c] + (r1[c] - e1[c]) * v1;
            d[c]  = e0[c] + (r0[c] - e0[c]) * v1;
        }
        for (s = 0; s < NS; s++) {
            float u0 = (float)s / NS, u1 = (float)(s + 1) / NS;
            float p0[3], p1[3], p2[3], p3[3], col[3], k;
            if (s > 0)      u0 += (hash01(seed, r * 8 + s, 63) - 0.5f) * 0.12f;
            if (s < NS - 1) u1 += (hash01(seed, r * 8 + s + 1, 63) - 0.5f) * 0.12f;
            for (c = 0; c < 3; c++) {
                p0[c] = a[c] + (b[c] - a[c]) * u0;
                p1[c] = a[c] + (b[c] - a[c]) * u1;
                p2[c] = d[c] + (cc[c] - d[c]) * u1;
                p3[c] = d[c] + (cc[c] - d[c]) * u0;
            }
            k = 1.0f + (hash01(seed, r * 8 + s, 61) - 0.5f) * 0.11f;
            for (c = 0; c < 3; c++) col[c] = rc[c] * k;
            emit_quad_k(m, p0, p1, p2, p3, col, seed, 1.09f, 0.80f);
        }
    }
    m->mode = mode;
}

/* rounded ridge capping along r0-r1: a small smooth-shaded half-round */
static void roof_ridge(meshb_t *m, const float *r0, const float *r1,
                       const float *rc, uint32_t seed)
{
    float trim[3], dx = r1[0] - r0[0], dz = r1[2] - r0[2];
    float len = sqrtf(dx * dx + dz * dz), sx, sz;
    float pa[3], pb[3], na[3], qa[3], qb[3], nb[3];
    const int SEG = 4;
    const float R = 0.045f;
    int i, mode = m->mode;
    if (len < 1e-6f) return;
    sx = -dz / len; sz = dx / len;
    roof_trim(rc, trim);
    m->mode = MESH_MAIN;
    for (i = 0; i <= SEG; i++) {
        float a = 3.14159265f * (float)i / SEG;
        float cs = cosf(a), sn = sinf(a);
        nb[0] = sx * cs; nb[1] = sn; nb[2] = sz * cs;
        qa[0] = r0[0] + sx * cs * R; qa[1] = r0[1] - 0.012f + sn * R; qa[2] = r0[2] + sz * cs * R;
        qb[0] = r1[0] + sx * cs * R; qb[1] = r1[1] - 0.012f + sn * R; qb[2] = r1[2] + sz * cs * R;
        if (i > 0)
            emit_quad_n(m, pa, pb, qb, qa, na, na, nb, nb, trim, seed);
        memcpy(pa, qa, sizeof(pa)); memcpy(pb, qb, sizeof(pb)); memcpy(na, nb, sizeof(na));
    }
    m->mode = mode;
}

/* smooth dome (onion-ish cap for towers): per-vertex normals, so it is a
 * properly round form rather than a faceted blob */
static void roof_dome(meshb_t *m, float cx, float cy, float cz, float r,
                      const float *rc, uint32_t seed)
{
    const int LON = 12, LAT = 6;
    float p[7][13][3], nn[7][13][3];
    int i, j, on = m->hint_on;
    for (j = 0; j <= LAT; j++) {
        float ph = 1.5707963f * (float)j / LAT;
        float y = sinf(ph), rr = cosf(ph);
        for (i = 0; i <= LON; i++) {
            float th = 2.0f * 3.14159265f * (float)i / LON;
            nn[j][i][0] = cosf(th) * rr; nn[j][i][1] = y; nn[j][i][2] = sinf(th) * rr;
            p[j][i][0] = cx + nn[j][i][0] * r;
            p[j][i][1] = cy + y * r * 1.12f;
            p[j][i][2] = cz + nn[j][i][2] * r;
        }
    }
    m->hint_on = 0;
    for (j = 0; j < LAT; j++)
        for (i = 0; i < LON; i++)
            emit_quad_n(m, p[j][i], p[j][i + 1], p[j + 1][i + 1], p[j + 1][i],
                        nn[j][i], nn[j][i + 1], nn[j + 1][i + 1], nn[j + 1][i],
                        rc, seed);
    m->hint_on = on;
}

/* roof on an exposed top.  The eaves overhang the walls; the form depends on
 * the neighbourhood: a gable along a run of same-level neighbours, a hip on an
 * isolated block, occasionally a flat parapet roof, and a spire / dome on tall
 * standalone towers -- the variety that gives a Townscaper skyline its charm. */
/* a standalone bell tower as its own building: a round shaft in the block's
 * colour rising from the ground through every storey of its cell, slit
 * windows per floor, a cornice ring, a steep tiled cone and a finial.  Rare:
 * only ground-rooted isolated tall columns qualify, never a roof ornament. */
static void build_tower(meshb_t *m, int cell, const float *base,
                        const float *rc, uint32_t seed)
{
    float dark[3] = { 0.20f, 0.27f, 0.36f };
    float corn[3];
    const int SEG = 12;
    int lo = cell_lowest(cell), hi = cell_top(cell), l, k, f;
    float mx, mz, r = 0.30f, rcorn = r + 0.035f;
    float y0 = lo * FLOOR_H - 0.06f;
    float ys = (hi + 1) * FLOOR_H + 0.9f * FLOOR_H, cap = 0.62f * FLOOR_H;
    float b0[12][3], b1[12][3], c0[12][3], c1[12][3], nrm[12][3];
    float apex[3];
    cell_center(cell, &mx, &mz);
    for (k = 0; k < 3; k++) corn[k] = base[k] * 0.88f;
    for (k = 0; k < SEG; k++) {
        float a = k * 6.2831853f / SEG;
        float sx = sinf(a), cz = cosf(a);
        nrm[k][0] = sx; nrm[k][1] = 0; nrm[k][2] = cz;
        b0[k][0] = mx + sx * r; b0[k][1] = y0; b0[k][2] = mz + cz * r;
        b1[k][0] = mx + sx * r; b1[k][1] = ys; b1[k][2] = mz + cz * r;
        c0[k][0] = mx + sx * rcorn; c0[k][1] = ys; c0[k][2] = mz + cz * rcorn;
        c1[k][0] = c0[k][0]; c1[k][1] = ys + 0.05f; c1[k][2] = c0[k][2];
    }
    /* smooth-shaded round shaft */
    for (k = 0; k < SEG; k++) {
        int k2 = (k + 1) % SEG;
        emit_quad_n(m, b0[k], b0[k2], b1[k2], b1[k],
                    nrm[k], nrm[k2], nrm[k2], nrm[k], base, seed + k);
    }
    /* cornice ring + its top lid */
    for (k = 0; k < SEG; k++) {
        int k2 = (k + 1) % SEG;
        float nx = sinf((k + 0.5f) * 6.2831853f / SEG);
        float nz = cosf((k + 0.5f) * 6.2831853f / SEG);
        set_hint(m, nx, 0, nz);
        emit_quad(m, c0[k], c0[k2], c1[k2], c1[k], corn, seed + 20 + k);
    }
    set_hint(m, 0, 1, 0);
    for (k = 1; k < SEG - 1; k++)
        emit_tri(m, c1[0], c1[k], c1[k + 1], corn, seed + 40 + k);
    /* slit windows on two tangent planes, one pair per storey */
    for (l = lo; l <= hi; l++)
        for (f = 0; f < 2; f++) {
            float a = f ? 1.5707963f : 3.1415926f;
            float nx = sinf(a), nz = cosf(a);
            float tx = cosf(a), tz = -sinf(a);
            float px = mx + nx * (r + 0.006f), pz = mz + nz * (r + 0.006f);
            float ya = l * FLOOR_H + 0.26f, yb = ya + 0.20f, hw = 0.05f;
            float p[4][3] = {
                { px - tx * hw, ya, pz - tz * hw }, { px + tx * hw, ya, pz + tz * hw },
                { px + tx * hw, yb, pz + tz * hw }, { px - tx * hw, yb, pz - tz * hw }
            };
            set_hint(m, nx, 0, nz);
            emit_quad(m, p[0], p[1], p[2], p[3], dark, seed + 2 + f + l * 8);
        }
    /* steep tiled cone + finial; reset the hint so no cone wedge is culled */
    set_hint(m, 0, 1, 0);
    apex[0] = mx; apex[1] = ys + 0.05f + cap; apex[2] = mz;
    for (k = 0; k < SEG; k++) {
        int k2 = (k + 1) % SEG;
        roof_slope(m, c1[k], c1[k2], apex, apex, rc, seed + 80 + k * 64, 1);
    }
    emit_box(m, mx - 0.015f, apex[1], mz - 0.015f,
             mx + 0.015f, apex[1] + 0.12f, mz + 0.015f, rc, seed + 40);
    m->hint_on = 0;
}

static void build_roof(meshb_t *m, int cell, int l, const float *wall)
{
    float cx[4], cz[4], mx, mz, y1, rc[3];
    float ev[4][3], r0[3], r1[3], apex[3];
    int k, ew, ns;
    float pf, rh, pick;
    uint32_t seed = hash3(cell, l, 202);

    y1 = (l + 1) * FLOOR_H;
    cell_center(cell, &mx, &mz);
    for (k = 0; k < 4; k++) {
        cell_corner(cell, k, &cx[k], &cz[k]);
        ev[k][0] = mx + (cx[k] - mx) * 1.10f;
        ev[k][1] = y1 - 0.02f;
        ev[k][2] = mz + (cz[k] - mz) * 1.10f;
    }
    roof_color(cell, wall, rc);
    pf = 0.85f + 0.55f * hash01(cell, l, 210);
    rh = ROOF_H * pf;
    ew = occupied_at(neighbor(cell, 1), l) + occupied_at(neighbor(cell, 3), l);
    ns = occupied_at(neighbor(cell, 0), l) + occupied_at(neighbor(cell, 2), l);
    pick = hash01(cell, l, 211);
    set_hint(m, 0, 1, 0);

    /* a roof that carries a stairway stays a flat walkable terrace */
    if (l == cell_top(cell) && stair_dir(cell) >= 0) {
        float deck[3] = { 0.80f, 0.77f, 0.70f };
        emit_quad(m, ev[0], ev[3], ev[2], ev[1], deck, seed);
        for (k = 0; k < 4; k++)
            roof_fascia(m, ev[k], ev[(k + 1) & 3], deck, mx, mz, seed + 8 + k);
        m->hint_on = 0;
        return;
    }

    /* tall standalone tower: a dome on a flat deck */
    if (l >= 3 && ew + ns == 0 && pick < 0.5f) {
        float deck[3];
        int c;
        for (c = 0; c < 3; c++) deck[c] = rc[c] * 0.85f;
        emit_quad(m, ev[0], ev[3], ev[2], ev[1], deck, seed);
        roof_dome(m, mx, y1 - 0.02f, mz, 0.44f, rc, seed);
        for (k = 0; k < 4; k++)
            roof_fascia(m, ev[k], ev[(k + 1) & 3], rc, mx, mz, seed + 8 + k);
        m->hint_on = 0;
        return;
    }

    /* occasional flat roof with a parapet (and maybe a rooftop plant) */
    if (pick > 0.86f && l < 4) {
        float deck[3] = { 0.80f, 0.77f, 0.70f }, par[3];
        int c;
        for (c = 0; c < 3; c++) par[c] = wall[c] * 0.92f;
        emit_quad(m, ev[0], ev[3], ev[2], ev[1], deck, seed);
        m->hint_on = 0;
        for (k = 0; k < 4; k++)
            deck_rail(m, ev[k], ev[(k + 1) & 3], y1 - 0.02f, par, seed + 16 + k * 8);
        if (hash01(cell, l, 212) < 0.4f) {
            float leaf[3] = { 0.30f, 0.55f, 0.32f };
            emit_blob(m, mx + 0.15f, y1 + 0.16f, mz - 0.1f, 0.16f, leaf, seed + 6);
        }
        return;
    }

    if (ew != ns) {
        /* gable: the ridge runs along the row of neighbours.  a,b = the two
         * eave edges, g0/g1 = the directions of the two gable ends */
        int ea, eb, g0, g1, c;
        if (ew > ns) { ea = 0; eb = 2; g0 = 3; g1 = 1; }   /* ridge runs E-W */
        else         { ea = 1; eb = 3; g0 = 0; g1 = 2; }   /* ridge runs N-S */
        /* ridge ends sit over the middles of the two gable edges */
        for (c = 0; c < 3; c++) {
            r0[c] = (ev[g0][c] + ev[(g0 + 1) & 3][c]) * 0.5f;
            r1[c] = (ev[g1][c] + ev[(g1 + 1) & 3][c]) * 0.5f;
        }
        r0[1] = r1[1] = y1 + rh;
        /* eave edge ea runs ev[ea] -> ev[ea+1]; match each end to its ridge end */
        if (ew > ns) {
            roof_slope(m, ev[0], ev[1], r1, r0, rc, seed, 6);          /* S slope */
            roof_slope(m, ev[2], ev[3], r0, r1, rc, seed + 64, 6);     /* N slope */
        } else {
            roof_slope(m, ev[1], ev[2], r1, r0, rc, seed, 6);          /* E slope */
            roof_slope(m, ev[3], ev[0], r0, r1, rc, seed + 64, 6);     /* W slope */
        }
        roof_fascia(m, ev[ea], ev[(ea + 1) & 3], rc, mx, mz, seed + 6);
        roof_fascia(m, ev[eb], ev[(eb + 1) & 3], rc, mx, mz, seed + 7);
        roof_ridge(m, r0, r1, rc, seed + 9);
        /* gable ends are wall, not roof */
        if (!occupied_at(neighbor(cell, g0), l)) {
            set_hint(m, g_hint[g0][0], 0, g_hint[g0][2]);
            emit_tri(m, ev[g0], ev[(g0 + 1) & 3], r0, wall, seed + 4);
        }
        if (!occupied_at(neighbor(cell, g1), l)) {
            set_hint(m, g_hint[g1][0], 0, g_hint[g1][2]);
            emit_tri(m, ev[g1], ev[(g1 + 1) & 3], r1, wall, seed + 5);
        }
        set_hint(m, 0, 1, 0);
        if (hash01(cell, l, 213) < 0.55f) {
            float f = 0.3f + 0.4f * hash01(cell, l, 214);
            build_chimney(m, r0[0] + (r1[0] - r0[0]) * f, r0[2] + (r1[2] - r0[2]) * f,
                          y1 + rh * 0.72f, seed + 20);
        }
    }
    else {
        /* hip roof: four tiled slopes to a raised apex */
        apex[0] = mx; apex[1] = y1 + rh * 0.95f; apex[2] = mz;
        for (k = 0; k < 4; k++) {
            roof_slope(m, ev[k], ev[(k + 1) & 3], apex, apex, rc, seed + k * 64, 6);
            roof_fascia(m, ev[k], ev[(k + 1) & 3], rc, mx, mz, seed + 8 + k);
        }
        if (hash01(cell, l, 213) < 0.5f)
            build_chimney(m, mx + 0.16f, mz + 0.12f, y1 + rh * 0.5f, seed + 20);
    }
    m->hint_on = 0;
}

/* a stone stairway climbing from our flat roof deck up to the neighbour one
 * floor higher: five steps against the shared wall + a sloped handrail */
static void build_stairs(meshb_t *m, int cell, int l, int dir)
{
    float ax, az, bx, bz, mx, mz, ex, ez, ux, uz, len;
    float stone[3] = { 0.82f, 0.80f, 0.74f };
    float rail[3]  = { 0.60f, 0.57f, 0.52f };
    float y1 = (l + 1) * FLOOR_H;
    float rise = FLOOR_H / 5.0f, run = 0.15f, hw = 0.17f;
    float emx, emz;
    uint32_t seed = hash3(cell, l, 909);
    int i;
    int k0 = dir, k1 = (dir + 1) & 3;

    cell_corner(cell, k0, &ax, &az);
    cell_corner(cell, k1, &bx, &bz);
    cell_center(cell, &mx, &mz);
    emx = (ax + bx) * 0.5f; emz = (az + bz) * 0.5f;
    ex = bx - ax; ez = bz - az;
    len = sqrtf(ex * ex + ez * ez);
    if (len < 1e-8f) return;
    ex /= len; ez /= len;
    ux = mx - emx; uz = mz - emz;
    len = sqrtf(ux * ux + uz * uz);
    if (len < 1e-8f) return;
    ux /= len; uz /= len;

    for (i = 0; i < 5; i++) {
        float s0 = (4 - i) * run + 0.02f, s1 = (5 - i) * run + 0.02f;
        float h = y1 + (i + 1) * rise;
        float p[4][3], q[4][3];
        float o[4][2] = { { -hw, s0 }, { hw, s0 }, { hw, s1 }, { -hw, s1 } };
        int k;
        for (k = 0; k < 4; k++) {
            p[k][0] = emx + ex * o[k][0] + ux * o[k][1];
            p[k][1] = y1;
            p[k][2] = emz + ez * o[k][0] + uz * o[k][1];
            q[k][0] = p[k][0]; q[k][1] = h; q[k][2] = p[k][2];
        }
        set_hint(m, 0, 1, 0);
        emit_quad(m, q[0], q[3], q[2], q[1], stone, seed + i * 6);      /* tread */
        set_hint(m, ux, 0, uz);
        emit_quad(m, p[3], p[2], q[2], q[3], stone, seed + i * 6 + 1);  /* riser */
        set_hint(m, ex, 0, ez);
        emit_quad(m, p[2], p[1], q[1], q[2], stone, seed + i * 6 + 2);  /* side */
        set_hint(m, -ex, 0, -ez);
        emit_quad(m, p[0], p[3], q[3], q[0], stone, seed + i * 6 + 3);  /* side */
    }

    /* sloped handrail on the left side */
    {
        float r0[3], r1[3], r2[3], r3[3];
        float off = -hw - 0.03f;
        r0[0] = emx + ex * off + ux * (5 * run + 0.02f);
        r0[1] = y1 + 0.10f;
        r0[2] = emz + ez * off + uz * (5 * run + 0.02f);
        r1[0] = emx + ex * off + ux * 0.02f;
        r1[1] = y1 + FLOOR_H + 0.10f;
        r1[2] = emz + ez * off + uz * 0.02f;
        r2[0] = r1[0]; r2[1] = r1[1] + 0.05f; r2[2] = r1[2];
        r3[0] = r0[0]; r3[1] = r0[1] + 0.05f; r3[2] = r0[2];
        set_hint(m, -ex, 0, -ez);
        emit_quad(m, r0, r1, r2, r3, rail, seed + 40);
        m->hint_on = 0;
        emit_box(m, r0[0] - 0.02f, y1, r0[2] - 0.02f,
                 r0[0] + 0.02f, r0[1] + 0.05f, r0[2] + 0.02f, rail, seed + 42);
        emit_box(m, r1[0] - 0.02f, y1 + FLOOR_H - 0.10f, r1[2] - 0.02f,
                 r1[0] + 0.02f, r1[1] + 0.05f, r1[2] + 0.02f, rail, seed + 43);
    }
}

/* a bridge block's top is an open walkway, not a roof: a stone deck with a
 * low handrail wall along each open side */
static void build_walkway(meshb_t *m, int cell, int l, const float *wall)
{
    float cx[4], cz[4], p[4][3];
    float deck[3] = { 0.84f, 0.82f, 0.76f };
    float par[3];
    float y1 = (l + 1) * FLOOR_H + 0.01f;
    uint32_t seed = hash3(cell, l, 808);
    int k, d, c;

    for (k = 0; k < 4; k++)
        cell_corner(cell, k, &cx[k], &cz[k]);
    for (k = 0; k < 4; k++) {
        p[k][0] = cx[k]; p[k][1] = y1; p[k][2] = cz[k];
    }
    emit_quad(m, p[0], p[3], p[2], p[1], deck, seed);
    for (c = 0; c < 3; c++) par[c] = wall[c] * 0.85f + 0.08f;
    for (d = 0; d < 4; d++) {
        int k2 = (d + 1) & 3;
        if (occupied_at(neighbor(cell, d), l)) continue;
        balustrade(m, p[d], p[k2], y1, par, seed + 4 + d * 8);
    }
    /* a potted tree on the walkway, like the reference terrace */
    if (hash01(cell, l, 810) < 0.55f) {
        float mx, mz, px, pz;
        float leaf[3] = { 0.30f, 0.55f, 0.32f }, pot[3] = { 0.72f, 0.45f, 0.32f };
        cell_center(cell, &mx, &mz);
        px = cx[0] + (mx - cx[0]) * 0.30f;
        pz = cz[0] + (mz - cz[0]) * 0.30f;
        emit_box(m, px - 0.06f, y1, pz - 0.06f, px + 0.06f, y1 + 0.09f, pz + 0.06f,
                 pot, seed + 50);
        emit_blob(m, px, y1 + 0.20f, pz, 0.11f, leaf, seed + 51);
    }
}

/* backyard garden on an empty cell embraced by houses: a lawn with rounded
 * trees / bushes and the odd flower bed -- soft sage greens, not box stacks */
static void build_garden(meshb_t *m, int cell)
{
    float cx[4], cz[4], mx, mz, y = 0.03f;
    float p[4][3], green[3], trunk[3], leaf[3];
    float r;
    int k;
    uint32_t seed = hash3(cell, 9, 404);

    /* the lawn is inset, so the quay paving shows as a path around it */
    cell_center(cell, &mx, &mz);
    for (k = 0; k < 4; k++) {
        cell_corner(cell, k, &cx[k], &cz[k]);
        p[k][0] = mx + (cx[k] - mx) * 0.88f; p[k][1] = y;
        p[k][2] = mz + (cz[k] - mz) * 0.88f;
    }
    m->hint_on = 0;
    green[0] = 0.40f + (hash01(cell, 1, 9) - 0.5f) * 0.06f;
    green[1] = 0.62f + (hash01(cell, 2, 9) - 0.5f) * 0.08f;
    green[2] = 0.36f;
    emit_quad(m, p[0], p[3], p[2], p[1], green, seed);

    cell_center(cell, &mx, &mz);
    r = hash01(cell, 3, 9);
    trunk[0] = 0.45f; trunk[1] = 0.33f; trunk[2] = 0.22f;
    if (r < 0.50f) {
        /* a tree: slender trunk + a rounded faceted crown */
        float tx = mx + (hash01(cell, 5, 9) - 0.5f) * 0.3f;
        float tz = mz + (hash01(cell, 6, 9) - 0.5f) * 0.3f;
        float cr = 0.24f + 0.10f * hash01(cell, 7, 9);
        leaf[0] = 0.26f; leaf[1] = 0.52f + (hash01(cell, 4, 9) - 0.5f) * 0.1f;
        leaf[2] = 0.28f;
        emit_box(m, tx - 0.045f, y, tz - 0.045f, tx + 0.045f, y + 0.30f, tz + 0.045f,
                 trunk, seed + 1);
        emit_blob(m, tx, y + 0.30f + cr * 0.7f, tz, cr, leaf, seed + 2);
    }
    else if (r < 0.80f) {
        /* a cluster of bushes */
        int b;
        leaf[0] = 0.30f; leaf[1] = 0.56f; leaf[2] = 0.32f;
        for (b = 0; b < 3; b++) {
            float bx = mx + (hash01(cell, 10 + b, 9) - 0.5f) * 0.5f;
            float bz = mz + (hash01(cell, 20 + b, 9) - 0.5f) * 0.5f;
            float br = 0.12f + 0.06f * hash01(cell, 30 + b, 9);
            emit_blob(m, bx, y + br * 0.7f, bz, br, leaf, seed + 5 + b);
        }
    }
    else if (r < 0.92f) {
        /* a flower bed: tiny bright dots over the lawn */
        int f;
        for (f = 0; f < 6; f++) {
            float fx = mx + (hash01(cell, 40 + f, 9) - 0.5f) * 0.6f;
            float fz = mz + (hash01(cell, 50 + f, 9) - 0.5f) * 0.6f;
            float fc[3];
            int sel = (int)(hash01(cell, 60 + f, 9) * 3.0f) % 3;
            if (sel == 0) { fc[0] = 0.90f; fc[1] = 0.45f; fc[2] = 0.55f; }
            else if (sel == 1) { fc[0] = 0.95f; fc[1] = 0.80f; fc[2] = 0.35f; }
            else { fc[0] = 0.92f; fc[1] = 0.92f; fc[2] = 0.90f; }
            emit_box(m, fx - 0.025f, y, fz - 0.025f, fx + 0.025f, y + 0.06f, fz + 0.025f,
                     fc, seed + 40 + f);
        }
    }
    /* else: plain lawn */
}

/* ---- hover / pick state -------------------------------------------------- */
enum { PICK_NONE = 0, PICK_GROUND, PICK_TOP, PICK_SIDE };
typedef struct {
    int kind, cell, level, dir;
    float t;
} pick_t;
/* latched button state: declared here because the ghost block is only drawn
 * while a button is held */
static bool mouse_buttons[3] = { false, false, false };
static pick_t g_hover;              /* refreshed on mouse motion */

/* placement target implied by a pick; returns 1 if a block can be placed */
static int place_target(const pick_t *p, int *cell, int *level)
{
    int nb;
    if (p->kind == PICK_GROUND) {
        *cell = p->cell; *level = 0;
        return !g_blk[p->cell][0];
    }
    if (p->kind == PICK_TOP) {
        *cell = p->cell; *level = p->level + 1;
        return *level < MAX_H;
    }
    if (p->kind == PICK_SIDE) {
        nb = neighbor(p->cell, p->dir);
        if (nb < 0) return 0;
        *cell = nb; *level = p->level;
        return !g_blk[nb][p->level];
    }
    return 0;
}

/* ---- whole-town mesh rebuild (on edits and hover changes) ---------------- */
static int g_town_verts = 0;
static int g_birds_on = 0;

/* ---- birds (appear once the town is big enough) -------------------------- *
 * Small white gulls circling high over the roofs. */
static void update_birds(float *pos, float *col, float t)
{
    const float body[3] = { 0.97f, 0.97f, 0.95f };
    const float wing[3] = { 0.88f, 0.90f, 0.92f };
    const float S = 0.36f;                       /* overall size */
    int b, n = 0;
    for (b = 0; b < BIRD_N; b++) {
        float speed = 0.30f + 0.06f * b;
        float ang = t * speed + b * 2.1f;
        float rad = 4.2f + 1.5f * b;
        float h = 6.4f + 0.7f * b + 0.3f * sinf(t * 0.9f + b);
        float cx = rad * sinf(ang), cz = rad * cosf(ang);
        /* tangent direction (direction of travel) */
        float fx = cosf(ang), fz = -sinf(ang);
        float sx = -fz, sz = fx;                 /* side vector */
        float flap = 0.28f * S * sinf(t * 9.0f + b * 1.7f);
        float nose[3]  = { cx + fx * 0.22f * S, h, cz + fz * 0.22f * S };
        float tail[3]  = { cx - fx * 0.18f * S, h + 0.02f * S, cz - fz * 0.18f * S };
        float wl[3]    = { cx + sx * 0.42f * S, h + flap, cz + sz * 0.42f * S };
        float wr[3]    = { cx - sx * 0.42f * S, h + flap, cz - sz * 0.42f * S };
        float mid[3]   = { cx, h, cz };
        float tris[4][3][3] = {
            { { nose[0], nose[1], nose[2] }, { tail[0], tail[1], tail[2] }, { mid[0], mid[1] + 0.05f * S, mid[2] } },
            { { nose[0], nose[1], nose[2] }, { mid[0], mid[1], mid[2] }, { tail[0], tail[1], tail[2] } },
            { { mid[0], mid[1], mid[2] }, { wl[0], wl[1], wl[2] }, { nose[0], nose[1], nose[2] } },
            { { mid[0], mid[1], mid[2] }, { nose[0], nose[1], nose[2] }, { wr[0], wr[1], wr[2] } }
        };
        int k, v, c;
        for (k = 0; k < 4; k++) {
            for (v = 0; v < 3; v++) {
                pos[n * 4 + 0] = tris[k][v][0];
                pos[n * 4 + 1] = tris[k][v][1];
                pos[n * 4 + 2] = tris[k][v][2];
                pos[n * 4 + 3] = 1.0f;
                for (c = 0; c < 3; c++) col[n * 4 + c] = (k < 2) ? body[c] : wing[c];
                col[n * 4 + 3] = 1.0f;
                n++;
            }
        }
    }
}

/* ---- town assembly -------------------------------------------------------- *
 * Builds the mesh arrays from the start; the mirror image for the water
 * reflection grows downwards from the end of the same arrays. */
static float *g_pos_map = NULL, *g_col_map = NULL;   /* mapped vertex buffers */
static int g_static_verts = 0;      /* town mesh without the hover feedback   */
static int g_refl_verts = 0;        /* reflection stream length (array tail)  */
static int g_stream_dirty = 1;      /* mesh changed: re-stream it             */

static int mesh_alloc(void)
{
    if (g_mesh_pos) return 0;
    g_mesh_pos = (float *)malloc((size_t)MAX_VERTS * 4 * sizeof(float));
    g_mesh_col = (float *)malloc((size_t)MAX_VERTS * 4 * sizeof(float));
    g_mesh_face = (signed char *)malloc((size_t)MAX_VERTS / 3);
    if (!g_mesh_pos || !g_mesh_col || !g_mesh_face) {
        free(g_mesh_pos); free(g_mesh_col); free(g_mesh_face);
        g_mesh_pos = g_mesh_col = NULL;
        g_mesh_face = NULL;
        return -1;
    }
    return 0;
}

static void mesh_open(meshb_t *m)
{
    m->pos = g_mesh_pos;
    m->col = g_mesh_col;
    m->n = 0;
    m->ao = 1.0f;
    m->cap = MAX_VERTS - 64;
    m->rpos = g_mesh_pos + (size_t)MAX_VERTS * 4;
    m->rcol = g_mesh_col + (size_t)MAX_VERTS * 4;
    m->rn = 0;
    m->mode = MESH_BOTH;
    m->hint_on = 0;
    m->hint[0] = m->hint[1] = m->hint[2] = 0;
}

/* hover feedback: cell outline on the water / quay + a bright ghost block at
 * the placement target.  Never mirrored. */
static void build_hover(meshb_t *m)
{
    int tc, tl;

    if (g_hover.kind == PICK_NONE) return;
    m->mode = MESH_MAIN;
    if (g_hover.kind == PICK_GROUND) {
        float cx[4], cz[4], w = 0.045f;
        float y = g_quay[g_hover.cell] ? 0.045f : WATER_Y + 0.012f;
        float line[3] = { 0.92f, 0.95f, 0.97f };
        int k;
        for (k = 0; k < 4; k++)
            cell_corner(g_hover.cell, k, &cx[k], &cz[k]);
        set_hint(m, 0, 1, 0);
        for (k = 0; k < 4; k++) {
            int k2 = (k + 1) & 3;
            float dx = cx[k2] - cx[k], dz = cz[k2] - cz[k];
            float len = sqrtf(dx * dx + dz * dz);
            float nx, nz, p[4][3];
            if (len < 1e-8f) continue;
            nx = -dz / len * w; nz = dx / len * w;
            p[0][0] = cx[k] + nx;  p[0][1] = y; p[0][2] = cz[k] + nz;
            p[1][0] = cx[k2] + nx; p[1][1] = y; p[1][2] = cz[k2] + nz;
            p[2][0] = cx[k2] - nx; p[2][1] = y; p[2][2] = cz[k2] - nz;
            p[3][0] = cx[k] - nx;  p[3][1] = y; p[3][2] = cz[k] - nz;
            emit_quad(m, p[0], p[1], p[2], p[3], line, 808 + k);
        }
    }
    if (place_target(&g_hover, &tc, &tl) &&
        (mouse_buttons[0] || mouse_buttons[1] || mouse_buttons[2])) {
        float cx[4], cz[4], mx, mz, y0, y1, ghost[3];
        int k;
        for (k = 0; k < 3; k++) {
            ghost[k] = g_palette[g_color][k] * 1.12f + 0.06f;
            if (ghost[k] > 1) ghost[k] = 1;
        }
        cell_center(tc, &mx, &mz);
        y0 = tl * FLOOR_H + 0.02f;
        y1 = (tl + 1) * FLOOR_H - 0.02f;
        if (tl == 0 && !g_quay[tc]) y0 = WATER_Y;     /* stands in the water */
        for (k = 0; k < 4; k++) {
            cell_corner(tc, k, &cx[k], &cz[k]);
            cx[k] = mx + (cx[k] - mx) * 0.92f;
            cz[k] = mz + (cz[k] - mz) * 0.92f;
        }
        /* wireframe only, and only while a button is held: thin two-sided
         * bands along the eight horizontal edges + posts at the four
         * vertical ones, in the colour the block would be placed with */
        {
            float o = 0.022f, q[4][3];
            int e;
            for (e = 0; e < 2; e++) {
                float y = e ? y1 : y0;
                for (k = 0; k < 4; k++) {
                    int k2 = (k + 1) & 3;
                    float dx = cx[k2] - cx[k], dz = cz[k2] - cz[k];
                    float len = sqrtf(dx * dx + dz * dz), nx, nz;
                    if (len < 1e-8f) continue;
                    nx = -dz / len * o; nz = dx / len * o;
                    q[0][0] = cx[k] + nx;  q[0][1] = y; q[0][2] = cz[k] + nz;
                    q[1][0] = cx[k2] + nx; q[1][1] = y; q[1][2] = cz[k2] + nz;
                    q[2][0] = cx[k2] - nx; q[2][1] = y; q[2][2] = cz[k2] - nz;
                    q[3][0] = cx[k] - nx;  q[3][1] = y; q[3][2] = cz[k] - nz;
                    emit_tri_raw(m, q[0], q[1], q[2], ghost, ghost, ghost, 0, 0, 0);
                    emit_tri_raw(m, q[0], q[2], q[3], ghost, ghost, ghost, 0, 0, 0);
                }
            }
            for (k = 0; k < 4; k++) {
                q[0][0] = cx[k] + o; q[0][1] = y0; q[0][2] = cz[k] - o;
                q[1][0] = cx[k] - o; q[1][1] = y0; q[1][2] = cz[k] + o;
                q[2][0] = cx[k] - o; q[2][1] = y1; q[2][2] = cz[k] + o;
                q[3][0] = cx[k] + o; q[3][1] = y1; q[3][2] = cz[k] - o;
                emit_tri_raw(m, q[0], q[1], q[2], ghost, ghost, ghost, 0, 0, 0);
                emit_tri_raw(m, q[0], q[2], q[3], ghost, ghost, ghost, 0, 0, 0);
            }
        }
    }
    m->hint_on = 0;
    m->mode = MESH_BOTH;
}

/* a straight run of >=3 blocks at this level with both perpendicular sides
 * open reads as a curtain wall: gate arches at its lowest storey, sparse tiny
 * windows above, and a railed walkway instead of a roof on top.
 * returns the run axis (0 = along dirs 1/3, 1 = along dirs 0/2), -1 if none */
static int wall_run_axis(int cell, int l)
{
    int a;
    for (a = 0; a < 2; a++) {
        int d0 = a ? 0 : 1, d1 = a ? 2 : 3;
        int p0 = a ? 1 : 0, p1 = a ? 3 : 2;
        int n = 1, c;
        if (occupied_at(neighbor(cell, p0), l) ||
            occupied_at(neighbor(cell, p1), l)) continue;
        if (!occupied_at(neighbor(cell, d0), l) &&
            !occupied_at(neighbor(cell, d1), l)) continue;
        c = neighbor(cell, d0);
        while (occupied_at(c, l)) { n++; c = neighbor(c, d0); }
        c = neighbor(cell, d1);
        while (occupied_at(c, l)) { n++; c = neighbor(c, d1); }
        if (n >= 3) return a;
    }
    return -1;
}

/* one gate per curtain run: the middle cell of the straight run.  The
 * reference wall shows a single arched passage per stretch, not one per block */
static int curtain_gate_cell(int cell, int l, int axis)
{
    int d0 = axis ? 0 : 1, d1 = axis ? 2 : 3;
    int before = 0, after = 0, c;
    c = neighbor(cell, d1);
    while (occupied_at(c, l)) { before++; c = neighbor(c, d1); }
    c = neighbor(cell, d0);
    while (occupied_at(c, l)) { after++; c = neighbor(c, d0); }
    return before == (before + after + 1) / 2;
}

static void build_town_into(void)
{
    meshb_t m;
    int cell, l, dir;

    if (!g_mesh_pos) return;
    mesh_open(&m);
    build_rings();
    build_quay(&m);

    for (cell = 0; cell < NN; cell++) {
        int top = cell_top(cell);
        int low = cell_lowest(cell);

        if (top < 0) {
            /* empty cell on the quay: a garden between the houses */
            if (g_quay[cell]) build_garden(&m, cell);
            continue;
        }

        /* rare standalone round tower: a ground-rooted stack with no
         * neighbours becomes a building of its own, not a roof ornament */
        if (top >= 3 && low == 0 &&
            (cell == g_tower_cell || hash01(cell, top, 211) < 0.25f)) {
            int solo = 1, ll;
            for (ll = low; ll <= top && solo; ll++)
                if (occupied_at(neighbor(cell, 0), ll) ||
                    occupied_at(neighbor(cell, 1), ll) ||
                    occupied_at(neighbor(cell, 2), ll) ||
                    occupied_at(neighbor(cell, 3), ll)) solo = 0;
            if (solo) {
                float rc[3] = { 0.78f, 0.32f, 0.20f };
                build_tower(&m, cell, g_palette[g_blk[cell][top] - 1],
                            rc, hash3(cell, top, 217));
                continue;
            }
        }

        for (l = 0; l < MAX_H; l++) {
            const float *base;
            int is_bridge, wr, is_curtain;
            if (!g_blk[cell][l]) continue;
            base = g_palette[g_blk[cell][l] - 1];

            /* walls on exposed sides; bridge blocks get arch openings */
            is_bridge = (l > 0 && !g_blk[cell][l - 1] &&
                         ((occupied_at(neighbor(cell, 1), l) &&
                           occupied_at(neighbor(cell, 3), l)) ||
                          (occupied_at(neighbor(cell, 0), l) &&
                           occupied_at(neighbor(cell, 2), l))));
            wr = wall_run_axis(cell, l);
            is_curtain = (wr >= 0 && !is_bridge);
            for (dir = 0; dir < 4; dir++) {
                int perp, gate;
                if (occupied_at(neighbor(cell, dir), l)) continue;
                perp = is_curtain &&
                       (dir == (wr ? 1 : 0) || dir == (wr ? 3 : 2));
                gate = (perp && l == cell_lowest(cell) &&
                        curtain_gate_cell(cell, l, wr)) ||
                       (is_bridge &&
                        ((dir == 0 || dir == 2) ?
                         (occupied_at(neighbor(cell, 1), l) &&
                          occupied_at(neighbor(cell, 3), l)) :
                         (occupied_at(neighbor(cell, 0), l) &&
                          occupied_at(neighbor(cell, 2), l))));
                build_wall(&m, cell, l, dir, base, is_bridge, perp, gate);
            }

            /* roof on every exposed top; bridge tops become walkways */
            if (!occupied_at(cell, l + 1)) {
                if (is_bridge || is_curtain) build_walkway(&m, cell, l, base);
                else build_roof(&m, cell, l, base);
            }

            /* bottom face + stilts under a floating lowest block; the stilts
             * stand in the water, or on the quay if there is one below */
            if (l == low && l > 0) {
                float cx[4], cz[4], p[4][3], dark[3];
                float mx, mz, y0 = l * FLOOR_H;
                float foot = g_quay[cell] ? 0.0f : WATER_Y;
                int k;
                float wood[3] = { 0.45f, 0.33f, 0.22f };
                for (k = 0; k < 3; k++) dark[k] = base[k] * 0.6f;
                for (k = 0; k < 4; k++) {
                    cell_corner(cell, k, &cx[k], &cz[k]);
                    p[k][0] = cx[k]; p[k][1] = y0; p[k][2] = cz[k];
                }
                set_hint(&m, 0, -1, 0);
                emit_quad(&m, p[3], p[2], p[1], p[0], dark,
                          hash3(cell, l, 505));
                m.hint_on = 0;
                cell_center(cell, &mx, &mz);
                for (k = 0; k < 4; k++) {
                    float px = cx[k] + (mx - cx[k]) * 0.14f;
                    float pz = cz[k] + (mz - cz[k]) * 0.14f;
                    emit_box(&m, px - 0.05f, foot, pz - 0.05f,
                             px + 0.05f, y0, pz + 0.05f, wood,
                             hash3(cell, l, 606 + k));
                }
            }
        }

        /* rooftop stairway up to a neighbour exactly one floor higher */
        {
            int sd = stair_dir(cell);
            if (sd >= 0) build_stairs(&m, cell, top, sd);
        }
    }

    g_static_verts = m.n;
    g_refl_verts = m.rn;
    build_hover(&m);
    g_town_verts = m.n;
    g_birds_on = (block_count() >= 10);
    g_stream_dirty = 1;
}

/* the hover feedback changes on every mouse move: re-append just that part
 * behind the unchanged town mesh instead of rebuilding everything */
static void rebuild_hover(void)
{
    meshb_t m;
    if (!g_mesh_pos) return;
    mesh_open(&m);
    m.n = g_static_verts;
    m.rn = g_refl_verts;
    build_hover(&m);
    g_town_verts = m.n;
    g_stream_dirty = 1;
}

/* ---- picking -------------------------------------------------------------- *
 * CPU ray cast against the same faces the mesh builder extrudes: ground quads
 * (water level, or the quay top), exposed top faces and exposed side faces.  The ray is rebuilt from
 * the camera basis and the perspective parameters (no matrix inverse needed). */
static float g_eye[3], g_fwd[3], g_side[3], g_up[3];

static void camera_basis(void)
{
    float elev = g_pitch * (float)M_PI / 180.0f;
    float azim = g_yaw * (float)M_PI / 180.0f;
    float r = g_dist * cosf(elev);
    float ex = g_target[0] + r * sinf(azim);
    float ey = g_target[1] + g_dist * sinf(elev);
    float ez = g_target[2] + r * cosf(azim);
    float f[3], s[3], u[3], len;
    int i;
    g_eye[0] = ex; g_eye[1] = ey; g_eye[2] = ez;
    for (i = 0; i < 3; i++) f[i] = g_target[i] - (i == 0 ? ex : i == 1 ? ey : ez);
    len = sqrtf(f[0] * f[0] + f[1] * f[1] + f[2] * f[2]);
    for (i = 0; i < 3; i++) f[i] /= len;
    s[0] = f[1] * 0 - f[2] * 1;  /* cross(f, up=(0,1,0)) */
    s[1] = f[2] * 0 - f[0] * 0;
    s[2] = f[0] * 1 - f[1] * 0;
    len = sqrtf(s[0] * s[0] + s[1] * s[1] + s[2] * s[2]);
    if (len < 1e-8f) { s[0] = 1; s[1] = 0; s[2] = 0; len = 1; }
    for (i = 0; i < 3; i++) s[i] /= len;
    u[0] = s[1] * f[2] - s[2] * f[1];
    u[1] = s[2] * f[0] - s[0] * f[2];
    u[2] = s[0] * f[1] - s[1] * f[0];
    for (i = 0; i < 3; i++) { g_fwd[i] = f[i]; g_side[i] = s[i]; g_up[i] = u[i]; }
}

#define VIEW_TAN 0.41421356f        /* tan(fovy / 2), fovy = 45 degrees */

/* ---- sea backdrop --------------------------------------------------------- *
 * There is no sky and no horizon: the sea fills the whole picture, lighter
 * and hazier towards the top, deeper towards the bottom, with a soft vignette
 * into the corners.  It is a window-aligned grid placed far behind the town
 * and rebuilt from the camera basis every frame; its cells are small so that
 * no triangle has a large screen bounding box.  Where a view ray meets the
 * water close to the town a faint ripple, anchored in the world, is added. */
#define BACK_OVER 1.02f             /* overscan past the window edges */
static float g_back_dist = 900.0f;  /* backdrop distance (--backdist= tunes) */

/* colour at window position u in [-1,1] (left..right), v in [0,1] (top..bottom) */
static void backdrop_colour(float u, float v, float *c)
{
    static const float key_v[4] = { 0.0f, 0.25f, 0.5f, 1.0f };
    static const float key_c[4][3] = {
        { 0.477f, 0.636f, 0.663f },
        { 0.409f, 0.631f, 0.650f },
        { 0.337f, 0.596f, 0.620f },
        { 0.260f, 0.520f, 0.560f }
    };
    static const float vig[3] = { 0.28f, 0.25f, 0.22f };
    float f, dy, d;
    int i, k = 0;
    if (u < -1) u = -1;
    if (u > 1) u = 1;
    if (v < 0) v = 0;
    if (v > 1) v = 1;
    while (k < 2 && v > key_v[k + 1]) k++;
    f = (v - key_v[k]) / (key_v[k + 1] - key_v[k]);
    /* vignette: centred a little above the middle, stronger downwards */
    dy = (v - 0.45f) / 0.55f;
    d = powf(u * u + (dy < 0 ? 0.45f : 1.0f) * dy * dy, 1.1f);
    for (i = 0; i < 3; i++)
        c[i] = (key_c[k][i] + (key_c[k + 1][i] - key_c[k][i]) * f) *
               (1.0f - vig[i] * d);
}

static void update_backdrop(float *pos, float *col, float t, float aspect)
{
    static float vp[BACK_NY + 1][BACK_NX + 1][3];
    static float vc[BACK_NY + 1][BACK_NX + 1][3];
    /* the short ripple needs a few cells per wave: fade it out when zoomed out */
    float fine = (40.0f - g_dist) / 20.0f;
    int i, j, k, c, n = 0;

    if (fine < 0) fine = 0;
    if (fine > 1) fine = 1;
    for (j = 0; j <= BACK_NY; j++) {
        for (i = 0; i <= BACK_NX; i++) {
            float u = (2.0f * i / BACK_NX - 1.0f) * BACK_OVER;
            float w = (1.0f - 2.0f * j / BACK_NY) * BACK_OVER;   /* +1 = top */
            float d[3], shim = 0.0f;
            for (c = 0; c < 3; c++) {
                d[c] = g_fwd[c] + g_side[c] * (u * VIEW_TAN * aspect) +
                       g_up[c] * (w * VIEW_TAN);
                vp[j][i][c] = g_eye[c] + d[c] * g_back_dist;
            }
            backdrop_colour(u, 0.5f - 0.5f * w, vc[j][i]);
            if (d[1] < -1e-3f) {
                float s = (WATER_Y - g_eye[1]) / d[1];
                float x = g_eye[0] + d[0] * s, z = g_eye[2] + d[2] * s;
                float fade = 1.0f - sqrtf(x * x + z * z) / 40.0f;
                /* grazing rays squeeze the waves together: fade those too */
                float graze = -d[1] / sqrtf(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) * 3.0f;
                if (graze > 1) graze = 1;
                if (fade > 0)
                    shim = fade * graze *
                           (0.014f * fine * sinf(x * 1.3f + z * 1.7f + t * 2.2f) +
                            0.010f * sinf(x * 0.45f - z * 0.6f + t * 1.1f));
            }
            for (c = 0; c < 3; c++) vc[j][i][c] += shim;
        }
    }
    for (j = 0; j < BACK_NY; j++) {
        for (i = 0; i < BACK_NX; i++) {
            int jj[6] = { j, j, j + 1, j, j + 1, j + 1 };
            int ii[6] = { i, i + 1, i + 1, i, i + 1, i };
            for (k = 0; k < 6; k++) {
                const float *p = vp[jj[k]][ii[k]], *q = vc[jj[k]][ii[k]];
                pos[n * 4 + 0] = p[0]; pos[n * 4 + 1] = p[1];
                pos[n * 4 + 2] = p[2]; pos[n * 4 + 3] = 1.0f;
                col[n * 4 + 0] = q[0]; col[n * 4 + 1] = q[1];
                col[n * 4 + 2] = q[2]; col[n * 4 + 3] = 1.0f;
                n++;
            }
        }
    }
}

/* ---- fish ----------------------------------------------------------------- *
 * Like the gulls, but in the water: every so often a site blows a few
 * bubbles, then a fish leaps out along an arc and drops back with an
 * expanding splash ring and a few droplets.  Foam carries a sea fraction so
 * it melts into the local backdrop colour instead of sitting on the water as
 * a white decal.  Written straight into the head of the vertex buffers, so
 * no re-stream is needed. */
typedef struct { float *p, *c; int n; float aspect; } fishw_t;

/* blend a foam colour toward the backdrop behind this world position */
static void fish_sea(const float p[3], float frac, float *c, float aspect)
{
    float d[3], e[3], sea[3];
    int i;
    for (i = 0; i < 3; i++) d[i] = p[i] - g_eye[i];
    e[0] = d[0] * g_side[0] + d[1] * g_side[1] + d[2] * g_side[2];
    e[1] = d[0] * g_up[0] + d[1] * g_up[1] + d[2] * g_up[2];
    e[2] = d[0] * g_fwd[0] + d[1] * g_fwd[1] + d[2] * g_fwd[2];
    if (e[2] < 0.2f) { sea[0] = 0.337f; sea[1] = 0.596f; sea[2] = 0.620f; }
    else
        backdrop_colour(e[0] / e[2] / (VIEW_TAN * aspect),
                        0.5f - 0.5f * e[1] / e[2] / VIEW_TAN, sea);
    for (i = 0; i < 3; i++) c[i] = c[i] * (1.0f - frac) + sea[i] * frac;
}

static void fput(fishw_t *w, float x, float y, float z,
                 const float c[3], float fr)
{
    float p[3] = { x, y, z }, cc[3] = { c[0], c[1], c[2] };
    fish_sea(p, fr, cc, w->aspect);
    w->p[0] = x; w->p[1] = y; w->p[2] = z; w->p[3] = 1.0f;
    w->c[0] = cc[0]; w->c[1] = cc[1]; w->c[2] = cc[2]; w->c[3] = 1.0f;
    w->p += 4; w->c += 4; w->n++;
}

static void ftri(fishw_t *w, const float a[3], const float b[3],
                 const float c[3], const float col[3],
                 float fa, float fb, float fc)
{
    fput(w, a[0], a[1], a[2], col, fa);
    fput(w, b[0], b[1], b[2], col, fb);
    fput(w, c[0], c[1], c[2], col, fc);
}

static void fquad(fishw_t *w, const float a[3], const float b[3],
                  const float c[3], const float d[3], const float col[3],
                  float fa, float fb, float fc, float fd)
{
    ftri(w, a, b, c, col, fa, fb, fc);
    ftri(w, a, c, d, col, fa, fc, fd);
}

/* expanding ripple ring on the water: a thin crisp white circle stroke,
 * like the reference; 24 segments so it never reads as a polygon.
 * fade 1 = fresh, 0 = gone */
static void splash_ring(fishw_t *w, float cx, float cz, float r, float fade)
{
    const float foam[3] = { 0.95f, 0.97f, 0.98f };
    const int SEG = 24;
    float fi = 0.05f + 0.45f * (1.0f - fade);
    float fo = fi + 0.25f;
    int k;
    for (k = 0; k < SEG; k++) {
        float a0 = k * 6.2831853f / SEG, a1 = (k + 1) * 6.2831853f / SEG;
        float ri = r * 0.86f;
        float i0[3] = { cx + sinf(a0) * ri, WATER_Y + 0.012f, cz + cosf(a0) * ri };
        float o0[3] = { cx + sinf(a0) * r,  WATER_Y + 0.010f, cz + cosf(a0) * r };
        float o1[3] = { cx + sinf(a1) * r,  WATER_Y + 0.010f, cz + cosf(a1) * r };
        float i1[3] = { cx + sinf(a1) * ri, WATER_Y + 0.012f, cz + cosf(a1) * ri };
        fquad(w, i0, o0, o1, i1, foam, fi, fo, fo, fi);
    }
}

/* point on the leap parabola at parameter sa (0..1) */
static void leap_at(float sx, float sz, float dx, float dz, float sa, float p[3])
{
    if (sa < 0) sa = 0;
    if (sa > 1) sa = 1;
    p[0] = sx + dx * 1.6f * sa;
    p[1] = WATER_Y + 1.5f * 4.0f * sa * (1.0f - sa);
    p[2] = sz + dz * 1.6f * sa;
}

static void update_fish(float *pos, float *col, float t, float aspect)
{
    const float foam[3] = { 0.95f, 0.97f, 0.98f };
    const float body[3] = { 0.22f, 0.28f, 0.33f };   /* dark slate fish */
    int i, j, k;
    for (i = 0; i < FISH_N; i++) {
        float ang = 0.9f + 2.1f * i;
        float rad = 8.5f + 1.6f * i;
        float sx = rad * sinf(ang), sz = rad * cosf(ang);
        float dx = sinf(ang + 1.57f), dz = cosf(ang + 1.57f);
        float period = 9.0f + 3.0f * i;
        float u = fmodf(t + 3.7f * i, period);
        fishw_t w;
        w.p = pos + (size_t)i * FISH_SLOT * 4;
        w.c = col + (size_t)i * FISH_SLOT * 4;
        w.n = 0;
        w.aspect = aspect;
        if (u < 1.4f) {
            /* bubbles: tiny camera-facing beads rising to the surface */
            float bu = u / 1.4f;
            for (j = 0; j < 3; j++) {
                float y = WATER_Y - 0.10f + 0.16f * bu;
                float r = 0.045f + 0.035f * j + 0.045f * bu;
                float bp[3] = { sx + 0.10f * (j - 1), y, sz + 0.06f * (j - 1) };
                float p0[3], p1[3], p2[3], p3[3];
                for (k = 0; k < 3; k++) {
                    p0[k] = bp[k] - g_side[k] * r;
                    p1[k] = bp[k] + g_side[k] * r;
                    p2[k] = bp[k] + g_side[k] * r + g_up[k] * r * 1.1f;
                    p3[k] = bp[k] - g_side[k] * r + g_up[k] * r * 1.1f;
                }
                fquad(&w, p0, p1, p2, p3, foam, 0.25f, 0.25f, 0.25f, 0.25f);
            }
        }
        else if (u < 2.6f) {
            /* the leap: a curved tapered white fish billboarded in the camera
             * plane and bent along its parabola, tail fin trailing behind */
            float s = (u - 1.4f) / 1.2f;
            float vy = 1.5f * 4.0f * (1.0f - 2.0f * s) / 1.2f;
            float vx = dx * 1.6f / 1.2f, vz = dz * 1.6f / 1.2f;
            float svx = vx * g_side[0] + vy * g_side[1] + vz * g_side[2];
            float svy = vx * g_up[0] + vy * g_up[1] + vz * g_up[2];
            float sl = sqrtf(svx * svx + svy * svy);
            float ax[3], ay[3];
            float q0[3], q1[3], q2[3];
            if (sl < 1e-6f) { svx = 1.0f; svy = 0.0f; sl = 1.0f; }
            svx /= sl; svy /= sl;
            for (k = 0; k < 3; k++) {
                ax[k] = g_side[k] * svx + g_up[k] * svy;
                ay[k] = g_up[k] * svx - g_side[k] * svy;
            }
            leap_at(sx, sz, dx, dz, s - 0.09f, q0);
            leap_at(sx, sz, dx, dz, s, q1);
            leap_at(sx, sz, dx, dz, s + 0.09f, q2);
            {
                float w0 = 0.04f, w1 = 0.06f, w2 = 0.028f;
                float a0[3], b0[3], a1[3], b1[3], a2[3], b2[3];
                float t1[3], t2[3], tp[3], nose[3];
                for (k = 0; k < 3; k++) {
                    a0[k] = q0[k] - ay[k] * w0; b0[k] = q0[k] + ay[k] * w0;
                    a1[k] = q1[k] - ay[k] * w1; b1[k] = q1[k] + ay[k] * w1;
                    a2[k] = q2[k] - ay[k] * w2; b2[k] = q2[k] + ay[k] * w2;
                    tp[k] = q0[k] - ax[k] * 0.012f;
                    t1[k] = q0[k] - ax[k] * 0.10f + ay[k] * 0.075f;
                    t2[k] = q0[k] - ax[k] * 0.10f - ay[k] * 0.075f;
                    nose[k] = q2[k] + ax[k] * 0.06f;
                }
                fquad(&w, a0, b0, b1, a1, body, 0, 0, 0, 0);
                fquad(&w, a1, b1, b2, a2, body, 0, 0, 0, 0);
                ftri(&w, b2, a2, nose, body, 0, 0, 0);
                ftri(&w, tp, t1, t2, body, 0, 0, 0);
            }
            if (s < 0.22f || s > 0.78f) {
                float q = (s < 0.5f) ? s / 0.22f : (1.0f - s) / 0.22f;
                float cx = sx + dx * 1.6f * s, cz = sz + dz * 1.6f * s;
                splash_ring(&w, cx, cz, 0.18f + 0.5f * q, 1.0f - q * 0.5f);
            }
        }
        else if (u < 3.6f) {
            /* ripple spreading after the drop, plus a few tiny specks */
            float q = (u - 2.6f) / 1.0f;
            float ex = sx + dx * 1.6f, ez = sz + dz * 1.6f;
            splash_ring(&w, ex, ez, 0.3f + 1.1f * q, 1.0f - q);
            if (q < 0.55f) {
                for (j = 0; j < 4; j++) {
                    float a = j * 1.57f + 0.4f;
                    float rr = 0.30f + 0.7f * q;
                    float bp[3] = { ex + sinf(a) * rr,
                                    WATER_Y + 0.45f * 4.0f * q * (1.0f - q),
                                    ez + cosf(a) * rr };
                    float dw = 0.022f, dh = 0.05f, fr = 0.15f * (1.0f - q);
                    float p0[3], p1[3], p2[3], p3[3];
                    for (k = 0; k < 3; k++) {
                        p0[k] = bp[k] - g_side[k] * dw;
                        p1[k] = bp[k] + g_side[k] * dw;
                        p2[k] = bp[k] + g_side[k] * dw + g_up[k] * dh;
                        p3[k] = bp[k] - g_side[k] * dw + g_up[k] * dh;
                    }
                    fquad(&w, p0, p1, p2, p3, foam, fr, fr, fr, fr);
                }
            }
        }
        /* idle: collapse the unused slots onto the site so nothing draws */
        while (w.n < FISH_SLOT) fput(&w, sx, WATER_Y, sz, foam, 1.0f);
    }
}

/* ---- view-dependent vertex stream ----------------------------------------- *
 * The GPU back-end rasterises one triangle per compute lane, and a dispatch
 * costs roughly the total screen bounding-box area its triangles sweep.  So
 * the town is not drawn from the mesh arrays directly: whenever the camera,
 * the mesh or the window changes, the mesh is re-streamed into the vertex
 * buffers for that view:
 *   - triangles off screen, behind the eye or facing away are dropped;
 *   - every edge longer than the split length on screen is bisected.  The
 *     rule looks at the edge alone, so the two triangles sharing an edge cut
 *     it at the same point and no T-junction can open a crack;
 *   - what is left goes into two runs: triangles with a large bounding box
 *     upwards from DYN_OFF, small ones downwards from the buffer end, so only
 *     the first dispatches pay for large boxes. */
#define STREAM_EDGE   64.0f         /* default split length (pixels)          */
#define STREAM_SMALL  256.0f        /* bounding box (pixels) of a small one   */
#define STREAM_ZMIN   0.25f         /* nearer than this counts as behind      */
#define STREAM_DEPTH  24

/* world position, colour (r, g, b, sea fraction), eye-space position */
typedef struct { float p[3], c[4], e[3]; } svert_t;

typedef struct {
    float w, h, k;          /* window size; pixels per unit of x/z or y/z    */
    float aspect;
    float edge2;            /* squared split length                          */
    int   nbig, nsmall, cap;
} stream_t;

static int g_big_verts = 0, g_small_verts = 0;
static int g_cull = 1;                      /* drop triangles facing away    */
static float g_split_edge = STREAM_EDGE;    /* 0 = never subdivide           */

/* eye-space position: x right, y up, z = distance along the view direction */
static void stream_eye(svert_t *v)
{
    float d0 = v->p[0] - g_eye[0], d1 = v->p[1] - g_eye[1], d2 = v->p[2] - g_eye[2];
    v->e[0] = d0 * g_side[0] + d1 * g_side[1] + d2 * g_side[2];
    v->e[1] = d0 * g_up[0] + d1 * g_up[1] + d2 * g_up[2];
    v->e[2] = d0 * g_fwd[0] + d1 * g_fwd[1] + d2 * g_fwd[2];
}

/* edge midpoint; (a + b) / 2 is the same number whichever side asks for it */
static void stream_mid(svert_t *m, const svert_t *a, const svert_t *b)
{
    int i;
    for (i = 0; i < 3; i++)
        m->p[i] = (a->p[i] + b->p[i]) * 0.5f;
    for (i = 0; i < 4; i++)
        m->c[i] = (a->c[i] + b->c[i]) * 0.5f;
    stream_eye(m);
}

static void stream_put(stream_t *s, const svert_t *a, const svert_t *b,
                       const svert_t *c, int small)
{
    const svert_t *v[3] = { a, b, c };
    float *P, *C;
    int i, at;
    if (s->nbig + s->nsmall + 3 > s->cap) return;
    if (small) {
        s->nsmall += 3;
        at = MAX_VERTS - s->nsmall;
    } else {
        at = DYN_OFF + s->nbig;
        s->nbig += 3;
    }
    P = g_pos_map + (size_t)at * 4;
    C = g_col_map + (size_t)at * 4;
    for (i = 0; i < 3; i++, P += 4, C += 4) {
        P[0] = v[i]->p[0]; P[1] = v[i]->p[1]; P[2] = v[i]->p[2]; P[3] = 1.0f;
        C[0] = v[i]->c[0]; C[1] = v[i]->c[1]; C[2] = v[i]->c[2]; C[3] = 1.0f;
        if (v[i]->c[3] > 0) {
            /* fill the sea fraction with the backdrop behind this vertex */
            float sea[3];
            backdrop_colour(v[i]->e[0] / v[i]->e[2] / (VIEW_TAN * s->aspect),
                            0.5f - 0.5f * v[i]->e[1] / v[i]->e[2] / VIEW_TAN, sea);
            C[0] += sea[0] * v[i]->c[3];
            C[1] += sea[1] * v[i]->c[3];
            C[2] += sea[2] * v[i]->c[3];
        }
    }
}

static void stream_tri(stream_t *s, const svert_t *a, const svert_t *b,
                       const svert_t *c, int depth)
{
    const svert_t *v[3] = { a, b, c };
    float sx[3], sy[3], l[3], x0, x1, y0, y1;
    svert_t m;
    int i, e, behind = 0;

    for (i = 0; i < 3; i++)
        if (v[i]->e[2] < STREAM_ZMIN) behind++;
    if (behind == 3) return;
    if (behind) {
        /* straddles the eye plane: it cannot be projected, so cut it by its
         * longest edge in the world until the pieces lie on one side */
        for (i = 0; i < 3; i++) {
            const float *p = v[i]->p, *q = v[(i + 1) % 3]->p;
            l[i] = (p[0] - q[0]) * (p[0] - q[0]) + (p[1] - q[1]) * (p[1] - q[1]) +
                   (p[2] - q[2]) * (p[2] - q[2]);
        }
        if (depth >= STREAM_DEPTH ||
            (l[0] < 4e-4f && l[1] < 4e-4f && l[2] < 4e-4f))
            return;
    } else {
        for (i = 0; i < 3; i++) {
            sx[i] = s->w * 0.5f + v[i]->e[0] / v[i]->e[2] * s->k;
            sy[i] = s->h * 0.5f - v[i]->e[1] / v[i]->e[2] * s->k;
        }
        x0 = fminf(sx[0], fminf(sx[1], sx[2]));
        x1 = fmaxf(sx[0], fmaxf(sx[1], sx[2]));
        y0 = fminf(sy[0], fminf(sy[1], sy[2]));
        y1 = fmaxf(sy[0], fmaxf(sy[1], sy[2]));
        if (x1 <= 0 || y1 <= 0 || x0 >= s->w || y0 >= s->h) return;
        for (i = 0; i < 3; i++) {
            int j = (i + 1) % 3;
            l[i] = (sx[i] - sx[j]) * (sx[i] - sx[j]) + (sy[i] - sy[j]) * (sy[i] - sy[j]);
        }
        if (depth >= STREAM_DEPTH ||
            (l[0] <= s->edge2 && l[1] <= s->edge2 && l[2] <= s->edge2)) {
            if (x0 < 0) x0 = 0;
            if (y0 < 0) y0 = 0;
            if (x1 > s->w) x1 = s->w;
            if (y1 > s->h) y1 = s->h;
            stream_put(s, a, b, c,
                       (x1 - x0 + 1.0f) * (y1 - y0 + 1.0f) <= STREAM_SMALL);
            return;
        }
    }
    e = (l[0] >= l[1]) ? (l[0] >= l[2] ? 0 : 2) : (l[1] >= l[2] ? 1 : 2);
    if (e == 0) {
        stream_mid(&m, a, b);
        stream_tri(s, a, &m, c, depth + 1);
        stream_tri(s, &m, b, c, depth + 1);
    } else if (e == 1) {
        stream_mid(&m, b, c);
        stream_tri(s, a, b, &m, depth + 1);
        stream_tri(s, a, &m, c, depth + 1);
    } else {
        stream_mid(&m, c, a);
        stream_tri(s, a, b, &m, depth + 1);
        stream_tri(s, &m, b, c, depth + 1);
    }
}

/* stream count vertices of the mesh arrays starting at first */
static void stream_source(stream_t *s, int first, int count)
{
    int t, i, k;
    for (t = first; t < first + count; t += 3) {
        const float *p = g_mesh_pos + (size_t)t * 4;
        const float *q = g_mesh_col + (size_t)t * 4;
        int side = g_mesh_face[t / 3];
        svert_t v[3];
        if (side && g_cull) {
            float ux = p[4] - p[0], uy = p[5] - p[1], uz = p[6] - p[2];
            float vx = p[8] - p[0], vy = p[9] - p[1], vz = p[10] - p[2];
            float d = (uy * vz - uz * vy) * (g_eye[0] - p[0]) +
                      (uz * vx - ux * vz) * (g_eye[1] - p[1]) +
                      (ux * vy - uy * vx) * (g_eye[2] - p[2]);
            if (d * (float)side <= 0) continue;
        }
        for (i = 0; i < 3; i++) {
            for (k = 0; k < 4; k++)
                v[i].c[k] = q[i * 4 + k];
            for (k = 0; k < 3; k++)
                v[i].p[k] = p[i * 4 + k];
            stream_eye(&v[i]);
        }
        stream_tri(s, &v[0], &v[1], &v[2], 0);
    }
}

/* re-stream the town (with the hover feedback) and its reflection for a
 * w x h window; expects camera_basis() to be current */
static void stream_town(uint32_t w, uint32_t h)
{
    stream_t s;
    if (!g_mesh_pos || !g_pos_map || !g_col_map || w == 0 || h == 0) return;
    s.w = (float)w;
    s.h = (float)h;
    s.k = 0.5f * (float)h / VIEW_TAN;
    s.aspect = s.w / s.h;
    g_aspect = s.aspect;
    s.edge2 = (g_split_edge > 0) ? g_split_edge * g_split_edge : 1e30f;
    s.nbig = s.nsmall = 0;
    s.cap = MAX_VERTS - DYN_OFF;
    stream_source(&s, 0, g_town_verts);
    stream_source(&s, MAX_VERTS - g_refl_verts, g_refl_verts);
    g_big_verts = s.nbig;
    g_small_verts = s.nsmall;
    g_stream_dirty = 0;
}

/* ray vs horizontal convex quad at height y; returns t or -1 */
static float pick_hquad(const float *o, const float *d, int cell, float y)
{
    float cx[4], cz[4], t, px, pz;
    int k;
    if (fabsf(d[1]) < 1e-9f) return -1;
    t = (y - o[1]) / d[1];
    if (t <= 0) return -1;
    px = o[0] + d[0] * t;
    pz = o[2] + d[2] * t;
    for (k = 0; k < 4; k++)
        cell_corner(cell, k, &cx[k], &cz[k]);
    for (k = 0; k < 4; k++) {
        int k2 = (k + 1) & 3;
        float ex = cx[k2] - cx[k], ez = cz[k2] - cz[k];
        float cross = ex * (pz - cz[k]) - ez * (px - cx[k]);
        if (cross < 0) return -1;   /* corners wind CCW seen from +y */
    }
    return t;
}

/* ray vs an exposed side face of (cell, level, dir) */
static float pick_side(const float *o, const float *d, int cell, int l, int dir)
{
    float ax, az, bx, bz, e[3], n[3], len, y0, y1, denom, t;
    float p[3], u;
    int k0 = dir, k1 = (dir + 1) & 3;
    cell_corner(cell, k0, &ax, &az);
    cell_corner(cell, k1, &bx, &bz);
    y0 = l * FLOOR_H; y1 = (l + 1) * FLOOR_H;
    e[0] = bx - ax; e[2] = bz - az;
    n[0] = e[2]; n[1] = 0; n[2] = -e[0];
    len = sqrtf(n[0] * n[0] + n[2] * n[2]);
    if (len < 1e-8f) return -1;
    n[0] /= len; n[2] /= len;
    if (n[0] * g_hint[dir][0] + n[2] * g_hint[dir][2] < 0) {
        n[0] = -n[0]; n[2] = -n[2];
    }
    denom = n[0] * d[0] + n[2] * d[2];
    if (fabsf(denom) < 1e-9f) return -1;
    t = (n[0] * (ax - o[0]) + n[2] * (az - o[2])) / denom;
    if (t <= 0) return -1;
    p[0] = o[0] + d[0] * t;
    p[1] = o[1] + d[1] * t;
    p[2] = o[2] + d[2] * t;
    if (p[1] < y0 || p[1] > y1) return -1;
    u = ((p[0] - ax) * e[0] + (p[2] - az) * e[2]) / (e[0] * e[0] + e[2] * e[2]);
    if (u < 0 || u > 1) return -1;
    return t;
}

static pick_t pick_at(int mx, int my, uint32_t w, uint32_t h)
{
    pick_t best;
    float o[3], d[3], tanf_, aspect, dx, dy, len, t;
    int cell, l, dir, i;

    best.kind = PICK_NONE; best.t = 1e30f;
    best.cell = best.level = best.dir = 0;
    if (w == 0 || h == 0) return best;

    camera_basis();
    for (i = 0; i < 3; i++) o[i] = g_eye[i];
    tanf_ = tanf(22.5f * (float)M_PI / 180.0f);
    aspect = (float)w / (float)h;
    dx = (2.0f * mx / (float)w - 1.0f) * tanf_ * aspect;
    dy = -(2.0f * my / (float)h - 1.0f) * tanf_;
    for (i = 0; i < 3; i++)
        d[i] = g_side[i] * dx + g_up[i] * dy + g_fwd[i];
    len = sqrtf(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    for (i = 0; i < 3; i++) d[i] /= len;

    for (cell = 0; cell < NN; cell++) {
        int top = cell_top(cell);
        int low = cell_lowest(cell);
        if (top < 0 || low > 0) {
            /* open water (also under floating blocks) */
            t = pick_hquad(o, d, cell, g_quay[cell] ? 0.0f : WATER_Y);
            if (t > 0 && t < best.t) {
                best.kind = PICK_GROUND; best.cell = cell;
                best.level = 0; best.dir = 0; best.t = t;
            }
        }
        for (l = 0; l < MAX_H; l++) {
            if (!g_blk[cell][l]) continue;
            if (!occupied_at(cell, l + 1)) {
                t = pick_hquad(o, d, cell, (l + 1) * FLOOR_H);
                if (t > 0 && t < best.t) {
                    best.kind = PICK_TOP; best.cell = cell;
                    best.level = l; best.dir = 0; best.t = t;
                }
            }
            for (dir = 0; dir < 4; dir++) {
                if (occupied_at(neighbor(cell, dir), l)) continue;
                t = pick_side(o, d, cell, l, dir);
                if (t > 0 && t < best.t) {
                    best.kind = PICK_SIDE; best.cell = cell;
                    best.level = l; best.dir = dir; best.t = t;
                }
            }
        }
    }
    return best;
}

/* ---- town edits ----------------------------------------------------------- */
/* keep the whole town in frame: after an edit, pull the camera back until
 * every occupied corner (plus spire headroom) projects inside a safe margin.
 * Only ever zooms out -- zooming in stays a manual wheel gesture. */
static void town_fit_zoom(void)
{
    float minx = 1e9f, maxx = -1e9f, minz = 1e9f, maxz = -1e9f, maxy = 0;
    float pts[8][3], ylo = WATER_Y - 0.4f;
    int cell, l, k, i, it, any = 0;
    for (cell = 0; cell < GRID_N * GRID_N; cell++)
        for (l = 0; l < MAX_H; l++) {
            float top;
            if (!g_blk[cell][l]) continue;
            any = 1;
            for (k = 0; k < 4; k++) {
                float x, z;
                cell_corner(cell, k, &x, &z);
                if (x < minx) minx = x;
                if (x > maxx) maxx = x;
                if (z < minz) minz = z;
                if (z > maxz) maxz = z;
            }
            top = (l + 1) * FLOOR_H + 1.8f;   /* roofs / spires above the deck */
            if (top > maxy) maxy = top;
        }
    if (!any) return;
    minx -= 0.4f; maxx += 0.4f; minz -= 0.4f; maxz += 0.4f;  /* eaves overhang */
    for (i = 0; i < 8; i++) {
        pts[i][0] = (i & 1) ? maxx : minx;
        pts[i][1] = (i & 2) ? maxy : ylo;
        pts[i][2] = (i & 4) ? maxz : minz;
    }
    for (it = 0; it < 24; it++) {
        float worst = 0;
        camera_basis();
        for (i = 0; i < 8; i++) {
            float d[3], ex, ey, ez, r;
            for (k = 0; k < 3; k++) d[k] = pts[i][k] - g_eye[k];
            ex = d[0] * g_side[0] + d[1] * g_side[1] + d[2] * g_side[2];
            ey = d[0] * g_up[0] + d[1] * g_up[1] + d[2] * g_up[2];
            ez = d[0] * g_fwd[0] + d[1] * g_fwd[1] + d[2] * g_fwd[2];
            if (ez < 0.5f) { worst = 2.0f; break; }
            r = fabsf(ex / (ez * VIEW_TAN * g_aspect)) / 0.90f;
            if (r < fabsf(ey / (ez * VIEW_TAN)) / 0.84f)
                r = fabsf(ey / (ez * VIEW_TAN)) / 0.84f;
            if (r > worst) worst = r;
        }
        if (worst <= 1.0f) break;
        g_dist *= 1.0f + (worst - 1.0f) * 0.85f + 0.005f;
        if (g_dist > 80.0f) { g_dist = 80.0f; break; }
    }
}

static void town_changed(void)
{
    build_town_into();
    town_fit_zoom();
}

static void do_place(void)
{
    int cell, level;
    if (!place_target(&g_hover, &cell, &level)) return;
    undo_push();
    g_blk[cell][level] = (uint8_t)(g_color + 1);
    town_changed();
}

static void do_remove(void)
{
    int cell, l, k;
    if (g_hover.kind == PICK_TOP || g_hover.kind == PICK_SIDE) {
        cell = g_hover.cell; l = g_hover.level;
    }
    else return;
    if (!g_blk[cell][l]) return;
    undo_push();
    /* remove and compact: blocks above fall down */
    for (k = l; k < MAX_H - 1; k++)
        g_blk[cell][k] = g_blk[cell][k + 1];
    g_blk[cell][MAX_H - 1] = 0;
    town_changed();
}

static void do_undo(void)
{
    if (undo_pop()) town_changed();
}

static void do_clear(void)
{
    if (block_count() == 0) return;
    undo_push();
    memset(g_blk, 0, sizeof(g_blk));
    town_changed();
}

/* ------------------------------------------------------------------ *
 * Vulkan device / swapchain / pipeline (the vkteapot shape).
 * ------------------------------------------------------------------ */
static void multiply(float *m, const float *n)
{
    float tmp[16];
    const float *row, *column;
    div_t d;
    int i, j;
    for (i = 0; i < 16; i++) {
        tmp[i] = 0;
        d = div(i, 4);
        row = n + d.quot * 4;
        column = m + d.rem;
        for (j = 0; j < 4; j++)
            tmp[i] += row[j] * column[j * 4];
    }
    memcpy(m, tmp, sizeof(tmp));
}

static void identity(float *m)
{
    float t[16] = {
        1, 0, 0, 0,  0, 1, 0, 0,  0, 0, 1, 0,  0, 0, 0, 1
    };
    memcpy(m, t, sizeof(t));
}

static void perspective(float *m, float fovy, float aspect, float z_near, float z_far)
{
    float tmp[16];
    float radians, sine, cosine, delta_z, cotangent;
    identity(tmp);
    radians = fovy / 2.0f * (float)M_PI / 180.0f;
    sine = sinf(radians);
    cosine = cosf(radians);
    delta_z = z_far - z_near;
    if (delta_z == 0 || sine == 0 || aspect == 0) return;
    cotangent = cosine / sine;
    tmp[0] = cotangent / aspect;
    tmp[5] = -cotangent;   /* negate Y: Vulkan framebuffer origin is top-left */
    tmp[10] = -(z_far + z_near) / delta_z;
    tmp[11] = -1.0f;
    tmp[14] = -2.0f * z_near * z_far / delta_z;
    tmp[15] = 0.0f;
    memcpy(m, tmp, sizeof(tmp));
}

static void look_at(float *m, float ex, float ey, float ez,
                    float cx, float cy, float cz)
{
    float f[3], s[3], u[3], len;
    float r[16];
    int i;
    f[0] = cx - ex; f[1] = cy - ey; f[2] = cz - ez;
    len = sqrtf(f[0] * f[0] + f[1] * f[1] + f[2] * f[2]);
    if (len == 0) len = 1;
    for (i = 0; i < 3; i++) f[i] /= len;
    s[0] = f[1] * 0 - f[2] * 1;
    s[1] = f[2] * 0 - f[0] * 0;
    s[2] = f[0] * 1 - f[1] * 0;
    len = sqrtf(s[0] * s[0] + s[1] * s[1] + s[2] * s[2]);
    if (len == 0) len = 1;
    for (i = 0; i < 3; i++) s[i] /= len;
    u[0] = s[1] * f[2] - s[2] * f[1];
    u[1] = s[2] * f[0] - s[0] * f[2];
    u[2] = s[0] * f[1] - s[1] * f[0];
    r[0] = s[0]; r[1] = u[0]; r[2] = -f[0]; r[3] = 0;
    r[4] = s[1]; r[5] = u[1]; r[6] = -f[1]; r[7] = 0;
    r[8] = s[2]; r[9] = u[2]; r[10] = -f[2]; r[11] = 0;
    r[12] = -(s[0] * ex + s[1] * ey + s[2] * ez);
    r[13] = -(u[0] * ex + u[1] * ey + u[2] * ez);
    r[14] = (f[0] * ex + f[1] * ey + f[2] * ez);
    r[15] = 1;
    memcpy(m, r, sizeof(r));
}

#define MAX_SC_IMAGES 4

typedef struct {
    VkBuffer       buf;
    VkDeviceMemory mem;
    void          *map;
    VkDeviceSize   size;
} hbuf_t;

typedef struct {
    VkInstance       instance;
    VkSurfaceKHR     surface;
    VkPhysicalDevice phys;
    VkDevice         device;
    VkQueue          queue;
    uint32_t         qfi;
    VkSwapchainKHR   swapchain;
    VkFormat         format;
    uint32_t         width, height;
    VkImage          sc_images[MAX_SC_IMAGES];
    VkImageView      sc_views[MAX_SC_IMAGES];
    VkFramebuffer    sc_fbs[MAX_SC_IMAGES];
    uint32_t         sc_count;
    VkFormat         depth_format;
    VkImage          depth_img;
    VkDeviceMemory   depth_mem;
    VkImageView      depth_view;
    VkRenderPass     rp;
    VkDescriptorSetLayout dsl;
    VkPipelineLayout pl;
    VkPipeline       pipeline;
    VkDescriptorPool dpool;
    VkDescriptorSet  dset;
    hbuf_t           pos;
    hbuf_t           col;
    hbuf_t           ubo;
    VkCommandPool    cpool;
    VkCommandBuffer  cmd;
    VkFence          fence;
    VkSemaphore      acquired;
    int              ready;
} vk_tower;

static vk_tower T;
static graph_t *g_cur;
static xwin_t *g_xwin;
static int g_gpu = 0;
static int g_nohud = 0;
static const char *g_fpslog = NULL;

/* latched input state */
static int mouse_x = 0, mouse_y = 0;
static bool key_ctrl = false, key_shift = false, key_alt = false, key_super = false;
static bool g_show_help = false;
static bool g_quit = false;

/* UI scale: the overlay layout is designed for a 600 px tall window, so on a
 * big panel everything (font, swatches, padding) grows with the height */
static float g_ui = 1.0f;
/* half-size font for the Clear / Exit buttons on the bottom bar */
static ImFont *g_font_small = NULL;

/* rects of the ImGui windows, refreshed every frame.  io.WantCaptureMouse is
 * only valid after NewFrame, i.e. one frame late at event time; a press that
 * starts inside one of these rects belongs to the UI, not to the town */
static struct { float x, y, w, h; } g_ui_rect[3];
static int g_ui_nrect = 0;
static bool g_press_on_ui = false;
static bool g_ui_release = false;

static bool ui_hit(float x, float y)
{
    int i;
    for (i = 0; i < g_ui_nrect; i++)
        if (x >= g_ui_rect[i].x && x <= g_ui_rect[i].x + g_ui_rect[i].w &&
            y >= g_ui_rect[i].y && y <= g_ui_rect[i].y + g_ui_rect[i].h)
            return true;
    return false;
}

static void ui_rect_record(void)
{
    ImVec2 p, s;
    if (g_ui_nrect >= 3) return;
    p = ImGui::GetWindowPos();
    s = ImGui::GetWindowSize();
    g_ui_rect[g_ui_nrect].x = p.x;
    g_ui_rect[g_ui_nrect].y = p.y;
    g_ui_rect[g_ui_nrect].w = s.x;
    g_ui_rect[g_ui_nrect].h = s.y;
    g_ui_nrect++;
}
static ImGuiKey KeyCodeToImGuiKey(int keycode);

/* present callback: blit the rendered swapchain image into the window graph */
static void VKAPI_CALL tower_present(void *user, const void *pixels,
                                     uint32_t width, uint32_t height,
                                     uint32_t stride_bytes, VkFormat format,
                                     int shm_id)
{
    graph_t *g = g_cur;
    const uint8_t *src = (const uint8_t *)pixels;
    uint32_t cw, ch, y;
    (void)user;
    if (!src) return;
    if (format != VK_FORMAT_B8G8R8A8_UNORM) return;
    if (!g || !g->buffer) return;
    if (shm_id > 0 && (stride_bytes & 3u) == 0) {
        graph_t sg;
        graph_init(&sg, (const uint32_t *)src, stride_bytes / 4u, height);
        sg.shm_id = shm_id;
        if (g_xwin != NULL && xwin_present_direct(g_xwin, &sg))
            return;
        graph_blt(&sg, 0, 0, width, height, g, 0, 0, g->w, g->h);
        return;
    }
    cw = width  < (uint32_t)g->w ? width  : (uint32_t)g->w;
    ch = height < (uint32_t)g->h ? height : (uint32_t)g->h;
    for (y = 0; y < ch; y++) {
        uint32_t *dst = g->buffer + (size_t)y * g->w;
        memcpy(dst, src + (size_t)y * stride_bytes, (size_t)cw * 4);
    }
}

static uint32_t find_memory_type(const VkPhysicalDeviceMemoryProperties *mem,
                                 uint32_t typeFilter, VkMemoryPropertyFlags want)
{
    uint32_t i;
    for (i = 0; i < mem->memoryTypeCount; i++) {
        if ((typeFilter & (1u << i)) &&
            (mem->memoryTypes[i].propertyFlags & want) == want)
            return i;
    }
    for (i = 0; i < mem->memoryTypeCount; i++) {
        if ((typeFilter & (1u << i)) &&
            (mem->memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))
            return i;
    }
    return 0xffffffffu;
}

static int hbuf_create(VkDevice dev, VkPhysicalDevice pd, hbuf_t *hb,
                       VkDeviceSize size, VkBufferUsageFlags usage)
{
    VkBufferCreateInfo bci;
    VkMemoryRequirements req;
    VkMemoryAllocateInfo mai;
    VkPhysicalDeviceMemoryProperties mem;
    uint32_t mt;

    memset(hb, 0, sizeof(*hb));
    hb->size = size;
    memset(&bci, 0, sizeof(bci));
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = size;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(dev, &bci, NULL, &hb->buf) != VK_SUCCESS) return -1;
    vkGetBufferMemoryRequirements(dev, hb->buf, &req);
    vkGetPhysicalDeviceMemoryProperties(pd, &mem);
    mt = find_memory_type(&mem, req.memoryTypeBits,
                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (mt == 0xffffffffu) return -1;
    memset(&mai, 0, sizeof(mai));
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = mt;
    if (vkAllocateMemory(dev, &mai, NULL, &hb->mem) != VK_SUCCESS) return -1;
    if (vkBindBufferMemory(dev, hb->buf, hb->mem, 0) != VK_SUCCESS) return -1;
    if (vkMapMemory(dev, hb->mem, 0, size, 0, &hb->map) != VK_SUCCESS) return -1;
    return 0;
}

static void hbuf_destroy(VkDevice dev, hbuf_t *hb)
{
    if (!hb) return;
    if (hb->map) vkUnmapMemory(dev, hb->mem);
    if (hb->buf) vkDestroyBuffer(dev, hb->buf, NULL);
    if (hb->mem) vkFreeMemory(dev, hb->mem, NULL);
    memset(hb, 0, sizeof(*hb));
}

static int create_depth(uint32_t width, uint32_t height)
{
    VkImageCreateInfo ici;
    VkMemoryRequirements req;
    VkMemoryAllocateInfo mai;
    VkPhysicalDeviceMemoryProperties mem;
    VkImageViewCreateInfo ivci;
    uint32_t mt;

    T.depth_format = VK_FORMAT_D32_SFLOAT;
    memset(&ici, 0, sizeof(ici));
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = T.depth_format;
    ici.extent.width = width;
    ici.extent.height = height;
    ici.extent.depth = 1;
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (vkCreateImage(T.device, &ici, NULL, &T.depth_img) != VK_SUCCESS) return -1;
    vkGetImageMemoryRequirements(T.device, T.depth_img, &req);
    vkGetPhysicalDeviceMemoryProperties(T.phys, &mem);
    mt = find_memory_type(&mem, req.memoryTypeBits,
                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (mt == 0xffffffffu) return -1;
    memset(&mai, 0, sizeof(mai));
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = mt;
    if (vkAllocateMemory(T.device, &mai, NULL, &T.depth_mem) != VK_SUCCESS) return -1;
    if (vkBindImageMemory(T.device, T.depth_img, T.depth_mem, 0) != VK_SUCCESS) return -1;
    memset(&ivci, 0, sizeof(ivci));
    ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivci.image = T.depth_img;
    ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    ivci.format = T.depth_format;
    ivci.components.r = VK_COMPONENT_SWIZZLE_IDENTITY;
    ivci.components.g = VK_COMPONENT_SWIZZLE_IDENTITY;
    ivci.components.b = VK_COMPONENT_SWIZZLE_IDENTITY;
    ivci.components.a = VK_COMPONENT_SWIZZLE_IDENTITY;
    ivci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
    ivci.subresourceRange.levelCount = 1;
    ivci.subresourceRange.layerCount = 1;
    if (vkCreateImageView(T.device, &ivci, NULL, &T.depth_view) != VK_SUCCESS) return -1;
    return 0;
}

static int create_swapchain_views_fbs(void)
{
    uint32_t i;
    VkImageViewCreateInfo ivci;
    VkFramebufferCreateInfo fbci;
    VkImageView att[2];

    if (vkGetSwapchainImagesKHR(T.device, T.swapchain, &T.sc_count, NULL) != VK_SUCCESS)
        return -1;
    if (T.sc_count > MAX_SC_IMAGES) T.sc_count = MAX_SC_IMAGES;
    if (vkGetSwapchainImagesKHR(T.device, T.swapchain, &T.sc_count, T.sc_images) != VK_SUCCESS)
        return -1;
    for (i = 0; i < T.sc_count; i++) {
        memset(&ivci, 0, sizeof(ivci));
        ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        ivci.image = T.sc_images[i];
        ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        ivci.format = T.format;
        ivci.components.r = VK_COMPONENT_SWIZZLE_IDENTITY;
        ivci.components.g = VK_COMPONENT_SWIZZLE_IDENTITY;
        ivci.components.b = VK_COMPONENT_SWIZZLE_IDENTITY;
        ivci.components.a = VK_COMPONENT_SWIZZLE_IDENTITY;
        ivci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        ivci.subresourceRange.levelCount = 1;
        ivci.subresourceRange.layerCount = 1;
        if (vkCreateImageView(T.device, &ivci, NULL, &T.sc_views[i]) != VK_SUCCESS)
            return -1;
        att[0] = T.sc_views[i];
        att[1] = T.depth_view;
        memset(&fbci, 0, sizeof(fbci));
        fbci.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        fbci.renderPass = T.rp;
        fbci.attachmentCount = 2;
        fbci.pAttachments = att;
        fbci.width = T.width;
        fbci.height = T.height;
        fbci.layers = 1;
        if (vkCreateFramebuffer(T.device, &fbci, NULL, &T.sc_fbs[i]) != VK_SUCCESS)
            return -1;
    }
    return 0;
}

static int create_swapchain(void)
{
    VkSwapchainCreateInfoKHR sci;
    memset(&sci, 0, sizeof(sci));
    sci.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
    sci.surface = T.surface;
    sci.minImageCount = 1;
    sci.imageFormat = T.format;
    sci.imageColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    sci.imageExtent.width = T.width;
    sci.imageExtent.height = T.height;
    sci.imageArrayLayers = 1;
    sci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    sci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    sci.preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    sci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    sci.presentMode = VK_PRESENT_MODE_FIFO_KHR;
    sci.clipped = VK_TRUE;
    if (vkCreateSwapchainKHR(T.device, &sci, NULL, &T.swapchain) != VK_SUCCESS)
        return -1;
    return 0;
}

static void destroy_sc_objects(void)
{
    uint32_t i;
    for (i = 0; i < T.sc_count; i++) {
        if (T.sc_fbs[i])   { vkDestroyFramebuffer(T.device, T.sc_fbs[i], NULL); T.sc_fbs[i] = VK_NULL_HANDLE; }
        if (T.sc_views[i]) { vkDestroyImageView(T.device, T.sc_views[i], NULL); T.sc_views[i] = VK_NULL_HANDLE; }
    }
    T.sc_count = 0;
    if (T.depth_view) { vkDestroyImageView(T.device, T.depth_view, NULL); T.depth_view = VK_NULL_HANDLE; }
    if (T.depth_img)  { vkDestroyImage(T.device, T.depth_img, NULL); T.depth_img = VK_NULL_HANDLE; }
    if (T.depth_mem)  { vkFreeMemory(T.device, T.depth_mem, NULL); T.depth_mem = VK_NULL_HANDLE; }
    if (T.swapchain)  { vkDestroySwapchainKHR(T.device, T.swapchain, NULL); T.swapchain = VK_NULL_HANDLE; }
}

static void recreate_swapchain(uint32_t w, uint32_t h)
{
    if (!T.ready || w == 0 || h == 0) return;
    if (w == T.width && h == T.height) return;
    vkDeviceWaitIdle(T.device);
    destroy_sc_objects();
    T.width = w; T.height = h;
    if (create_swapchain() != 0 ||
        create_depth(w, h) != 0 ||
        create_swapchain_views_fbs() != 0) {
        T.ready = 0;
        printf("towerbuilder: swapchain recreate failed at %ux%u\n", w, h);
        return;
    }
}static int init_vulkan(uint32_t width, uint32_t height)
{
    PFN_vkCreateEwokOSSurfaceVK_t pfnCreateSurface;
    VkInstanceCreateInfo ici;
    VkApplicationInfo app;
    VkDeviceCreateInfo dci;
    VkDeviceQueueCreateInfo qci;
    VkQueueFamilyProperties qfam[16];
    uint32_t nphys = 0, nq = 16, i;
    float prio = 1.0f;
    VkSurfaceFormatKHR sfmt;
    VkAttachmentDescription att[2];
    VkAttachmentReference colorRef;
    VkAttachmentReference depthRef;
    VkSubpassDescription subpass;
    VkRenderPassCreateInfo rpci;
    VkShaderModule vs = VK_NULL_HANDLE, fs = VK_NULL_HANDLE;
    VkShaderModuleCreateInfo smci;
    VkPipelineShaderStageCreateInfo stages[2];
    VkPipelineVertexInputStateCreateInfo vi;
    VkVertexInputBindingDescription vbind[2];
    VkVertexInputAttributeDescription vattr[2];
    VkPipelineInputAssemblyStateCreateInfo ia;
    VkPipelineViewportStateCreateInfo vps;
    VkPipelineRasterizationStateCreateInfo rs;
    VkPipelineMultisampleStateCreateInfo ms;
    VkPipelineDepthStencilStateCreateInfo ds;
    VkPipelineColorBlendAttachmentState cba;
    VkPipelineColorBlendStateCreateInfo cb;
    VkDynamicState dyn[2] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
    VkPipelineDynamicStateCreateInfo dsci;
    VkGraphicsPipelineCreateInfo gpci;
    VkPipelineLayoutCreateInfo plci;
    VkDescriptorSetLayoutBinding ub;
    VkDescriptorSetLayoutCreateInfo dslci;
    VkDescriptorPoolSize psz;
    VkDescriptorPoolCreateInfo dpci;
    VkDescriptorSetAllocateInfo dsai;
    VkDescriptorBufferInfo ubo_info;
    VkWriteDescriptorSet wr;
    VkCommandPoolCreateInfo cpci;
    VkCommandBufferAllocateInfo cbai;
    VkFenceCreateInfo fci;
    VkSemaphoreCreateInfo semci;
    VkDeviceSize vbytes;

    memset(&T, 0, sizeof(T));
    T.width = width; T.height = height;

    memset(&app, 0, sizeof(app));
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "towerbuilder";
    app.apiVersion = VK_API_VERSION_1_3;
    memset(&ici, 0, sizeof(ici));
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    if (vkCreateInstance(&ici, NULL, &T.instance) != VK_SUCCESS) {
        printf("towerbuilder: vkCreateInstance failed\n"); return -1;
    }

    pfnCreateSurface = (PFN_vkCreateEwokOSSurfaceVK_t)(void *)
        vkGetInstanceProcAddr(T.instance, "vkCreateEwokOSSurfaceVK");
    if (!pfnCreateSurface) { printf("towerbuilder: no EwokOS surface entry\n"); return -1; }
    if (pfnCreateSurface(T.instance, width, height, VK_FORMAT_B8G8R8A8_UNORM,
                         (void *)tower_present, NULL, &T.surface) != VK_SUCCESS) {
        printf("towerbuilder: vkCreateEwokOSSurfaceVK failed\n"); return -1;
    }

    if (vkEnumeratePhysicalDevices(T.instance, &nphys, NULL) != VK_SUCCESS || nphys == 0) {
        printf("towerbuilder: no physical devices\n"); return -1;
    }
    nphys = 1;
    vkEnumeratePhysicalDevices(T.instance, &nphys, &T.phys);
    vkGetPhysicalDeviceQueueFamilyProperties(T.phys, &nq, qfam);
    for (i = 0; i < nq; i++)
        if (qfam[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) { T.qfi = i; break; }

    memset(&qci, 0, sizeof(qci));
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = T.qfi;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    memset(&dci, 0, sizeof(dci));
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    if (vkCreateDevice(T.phys, &dci, NULL, &T.device) != VK_SUCCESS) {
        printf("towerbuilder: vkCreateDevice failed\n"); return -1;
    }
    vkGetDeviceQueue(T.device, T.qfi, 0, &T.queue);

    {
        VkPhysicalDeviceProperties pprops;
        vkGetPhysicalDeviceProperties(T.phys, &pprops);
        g_gpu = (pprops.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ||
                 pprops.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU);
    }

    T.format = VK_FORMAT_B8G8R8A8_UNORM;
    {
        uint32_t nfmt = 1;
        if (vkGetPhysicalDeviceSurfaceFormatsKHR(T.phys, T.surface, &nfmt, &sfmt) == VK_SUCCESS
            && nfmt >= 1 && sfmt.format != VK_FORMAT_UNDEFINED)
            T.format = sfmt.format;
    }

    if (create_swapchain() != 0) return -1;
    if (create_depth(width, height) != 0) return -1;

    memset(att, 0, sizeof(att));
    att[0].format = T.format;
    att[0].samples = VK_SAMPLE_COUNT_1_BIT;
    att[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att[0].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    att[0].finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    att[1].format = T.depth_format;
    att[1].samples = VK_SAMPLE_COUNT_1_BIT;
    att[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att[1].storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att[1].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att[1].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att[1].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    att[1].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    colorRef.attachment = 0;
    colorRef.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    depthRef.attachment = 1;
    depthRef.layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    memset(&subpass, 0, sizeof(subpass));
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.colorAttachmentCount = 1;
    subpass.pColorAttachments = &colorRef;
    subpass.pDepthStencilAttachment = &depthRef;
    memset(&rpci, 0, sizeof(rpci));
    rpci.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpci.attachmentCount = 2;
    rpci.pAttachments = att;
    rpci.subpassCount = 1;
    rpci.pSubpasses = &subpass;
    if (vkCreateRenderPass(T.device, &rpci, NULL, &T.rp) != VK_SUCCESS) {
        printf("towerbuilder: vkCreateRenderPass failed\n"); return -1;
    }
    if (create_swapchain_views_fbs() != 0) {
        printf("towerbuilder: swapchain views/framebuffers failed\n"); return -1;
    }

    /* one big pos+colour pair: birds | backdrop | town stream */
    vbytes = (VkDeviceSize)MAX_VERTS * 4 * sizeof(float);
    if (hbuf_create(T.device, T.phys, &T.pos, vbytes, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT) != 0 ||
        hbuf_create(T.device, T.phys, &T.col, vbytes, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT) != 0 ||
        hbuf_create(T.device, T.phys, &T.ubo, 64, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT) != 0) {
        printf("towerbuilder: resource buffers failed\n"); return -1;
    }
    g_pos_map = (float *)T.pos.map;
    g_col_map = (float *)T.col.map;
    if (mesh_alloc() != 0) {
        printf("towerbuilder: mesh arrays failed\n"); return -1;
    }
    build_town_into();
    town_fit_zoom();

    memset(&ub, 0, sizeof(ub));
    ub.binding = 0;
    ub.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    ub.descriptorCount = 1;
    ub.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
    memset(&dslci, 0, sizeof(dslci));
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = 1;
    dslci.pBindings = &ub;
    if (vkCreateDescriptorSetLayout(T.device, &dslci, NULL, &T.dsl) != VK_SUCCESS)
        return -1;

    memset(&plci, 0, sizeof(plci));
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &T.dsl;
    if (vkCreatePipelineLayout(T.device, &plci, NULL, &T.pl) != VK_SUCCESS)
        return -1;

    memset(&smci, 0, sizeof(smci));
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = sizeof(kTowerVs); smci.pCode = kTowerVs;
    if (vkCreateShaderModule(T.device, &smci, NULL, &vs) != VK_SUCCESS) {
        printf("towerbuilder: VS module failed\n"); return -1;
    }
    smci.codeSize = sizeof(kTowerFs); smci.pCode = kTowerFs;
    if (vkCreateShaderModule(T.device, &smci, NULL, &fs) != VK_SUCCESS) {
        printf("towerbuilder: FS module failed\n"); return -1;
    }
    memset(stages, 0, sizeof(stages));
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vs; stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fs; stages[1].pName = "main";

    memset(vbind, 0, sizeof(vbind));
    vbind[0].binding = 0; vbind[0].stride = 4 * sizeof(float);
    vbind[0].inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
    vbind[1].binding = 1; vbind[1].stride = 4 * sizeof(float);
    vbind[1].inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
    memset(vattr, 0, sizeof(vattr));
    vattr[0].location = 0; vattr[0].binding = 0; vattr[0].offset = 0;
    vattr[0].format = VK_FORMAT_R32G32B32A32_SFLOAT;
    vattr[1].location = 1; vattr[1].binding = 1; vattr[1].offset = 0;
    vattr[1].format = VK_FORMAT_R32G32B32A32_SFLOAT;
    memset(&vi, 0, sizeof(vi));
    vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vi.vertexBindingDescriptionCount = 2; vi.pVertexBindingDescriptions = vbind;
    vi.vertexAttributeDescriptionCount = 2; vi.pVertexAttributeDescriptions = vattr;

    memset(&ia, 0, sizeof(ia));
    ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    memset(&vps, 0, sizeof(vps));
    vps.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    vps.viewportCount = 1; vps.scissorCount = 1;
    memset(&rs, 0, sizeof(rs));
    rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;   /* two-sided: culling is done on the CPU */
    rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rs.lineWidth = 1.0f;
    memset(&ms, 0, sizeof(ms));
    ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    memset(&ds, 0, sizeof(ds));
    ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    ds.depthTestEnable = VK_TRUE;
    ds.depthWriteEnable = VK_TRUE;
    ds.depthCompareOp = VK_COMPARE_OP_LESS;
    memset(&cba, 0, sizeof(cba));
    cba.blendEnable = VK_FALSE;
    cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                         VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    memset(&cb, 0, sizeof(cb));
    cb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cb.attachmentCount = 1; cb.pAttachments = &cba;
    memset(&dsci, 0, sizeof(dsci));
    dsci.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dsci.dynamicStateCount = 2; dsci.pDynamicStates = dyn;

    memset(&gpci, 0, sizeof(gpci));
    gpci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gpci.stageCount = 2; gpci.pStages = stages;
    gpci.pVertexInputState = &vi;
    gpci.pInputAssemblyState = &ia;
    gpci.pViewportState = &vps;
    gpci.pRasterizationState = &rs;
    gpci.pMultisampleState = &ms;
    gpci.pDepthStencilState = &ds;
    gpci.pColorBlendState = &cb;
    gpci.pDynamicState = &dsci;
    gpci.layout = T.pl;
    gpci.renderPass = T.rp;
    gpci.subpass = 0;
    if (vkCreateGraphicsPipelines(T.device, VK_NULL_HANDLE, 1, &gpci, NULL, &T.pipeline)
            != VK_SUCCESS) {
        printf("towerbuilder: vkCreateGraphicsPipelines failed\n"); return -1;
    }
    vkDestroyShaderModule(T.device, vs, NULL);
    vkDestroyShaderModule(T.device, fs, NULL);

    psz.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    psz.descriptorCount = 1;
    memset(&dpci, 0, sizeof(dpci));
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 1;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &psz;
    if (vkCreateDescriptorPool(T.device, &dpci, NULL, &T.dpool) != VK_SUCCESS)
        return -1;
    memset(&dsai, 0, sizeof(dsai));
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = T.dpool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &T.dsl;
    if (vkAllocateDescriptorSets(T.device, &dsai, &T.dset) != VK_SUCCESS)
        return -1;
    memset(&ubo_info, 0, sizeof(ubo_info));
    ubo_info.buffer = T.ubo.buf;
    ubo_info.offset = 0;
    ubo_info.range = 64;
    memset(&wr, 0, sizeof(wr));
    wr.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    wr.dstSet = T.dset;
    wr.dstBinding = 0;
    wr.descriptorCount = 1;
    wr.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    wr.pBufferInfo = &ubo_info;
    vkUpdateDescriptorSets(T.device, 1, &wr, 0, NULL);

    memset(&cpci, 0, sizeof(cpci));
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = T.qfi;
    if (vkCreateCommandPool(T.device, &cpci, NULL, &T.cpool) != VK_SUCCESS)
        return -1;
    memset(&cbai, 0, sizeof(cbai));
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = T.cpool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    if (vkAllocateCommandBuffers(T.device, &cbai, &T.cmd) != VK_SUCCESS)
        return -1;
    memset(&fci, 0, sizeof(fci));
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (vkCreateFence(T.device, &fci, NULL, &T.fence) != VK_SUCCESS)
        return -1;
    memset(&semci, 0, sizeof(semci));
    semci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    if (vkCreateSemaphore(T.device, &semci, NULL, &T.acquired) != VK_SUCCESS)
        return -1;

    T.ready = 1;
    return 0;
}

/* refresh the dynamic segments + MVP, then record/submit/present one frame */
static void render_frame(uint32_t idx, float dt)
{
    VkCommandBufferBeginInfo bi;
    VkRenderPassBeginInfo rpi;
    VkClearValue clear[2];
    VkViewport vp;
    VkRect2D sc;
    VkDeviceSize offsets[2] = { 0, 0 };
    VkBuffer bufs[2];
    VkSubmitInfo si;
    VkPresentInfoKHR pi;
    VkResult res;
    float view[16], proj[16], mvp[16];
    int total, first, n;
    static float s_yaw, s_pitch, s_dist;
    static uint32_t s_w = 0, s_h = 0;

    g_time += dt;
    camera_basis();
    update_backdrop(g_pos_map + (size_t)BACK_OFF * 4,
                    g_col_map + (size_t)BACK_OFF * 4, g_time,
                    (float)T.width / (float)T.height);
    update_fish(g_pos_map, g_col_map, g_time, (float)T.width / (float)T.height);
    if (g_birds_on)
        update_birds(g_pos_map + (size_t)BIRD_OFF * 4,
                     g_col_map + (size_t)BIRD_OFF * 4, g_time);
    else {
        /* collapse the bird slots so the head draw can stay one range */
        size_t i;
        for (i = (size_t)BIRD_OFF * 4; i < (size_t)BACK_OFF * 4; i += 4) {
            g_pos_map[i] = g_pos_map[i+1] = g_pos_map[i+2] = 0.0f;
            g_pos_map[i+3] = 1.0f;
            g_col_map[i] = g_col_map[i+1] = g_col_map[i+2] = 0.0f;
            g_col_map[i+3] = 1.0f;
        }
    }
    if (g_stream_dirty || s_yaw != g_yaw || s_pitch != g_pitch || s_dist != g_dist ||
        s_w != T.width || s_h != T.height) {
        stream_town(T.width, T.height);
        s_yaw = g_yaw; s_pitch = g_pitch; s_dist = g_dist;
        s_w = T.width; s_h = T.height;
    }
    total = DYN_OFF + g_big_verts;

    look_at(view, g_eye[0], g_eye[1], g_eye[2],
            g_target[0], g_target[1], g_target[2]);
    perspective(proj, 45.0f, (float)T.width / (float)T.height, 0.5f, 2000.0f);
    memcpy(mvp, proj, sizeof(mvp));
    multiply(mvp, view);
    memcpy(T.ubo.map, mvp, 64);

    memset(&bi, 0, sizeof(bi));
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    if (vkBeginCommandBuffer(T.cmd, &bi) != VK_SUCCESS) return;

    /* the backdrop covers everything; clear to the sea colour all the same */
    clear[0].color.float32[0] = g_water_col[0];
    clear[0].color.float32[1] = g_water_col[1];
    clear[0].color.float32[2] = g_water_col[2];
    clear[0].color.float32[3] = 1.0f;
    clear[1].depthStencil.depth = 1.0f;
    clear[1].depthStencil.stencil = 0;
    memset(&rpi, 0, sizeof(rpi));
    rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rpi.renderPass = T.rp;
    rpi.framebuffer = T.sc_fbs[idx];
    rpi.renderArea.extent.width = T.width;
    rpi.renderArea.extent.height = T.height;
    rpi.clearValueCount = 2;
    rpi.pClearValues = clear;
    vkCmdBeginRenderPass(T.cmd, &rpi, VK_SUBPASS_CONTENTS_INLINE);

    vkCmdBindPipeline(T.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, T.pipeline);
    vkCmdBindDescriptorSets(T.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, T.pl,
                            0, 1, &T.dset, 0, NULL);
    vp.x = 0; vp.y = 0;
    vp.width = (float)T.width; vp.height = (float)T.height;
    vp.minDepth = 0.0f; vp.maxDepth = 1.0f;
    vkCmdSetViewport(T.cmd, 0, 1, &vp);
    sc.offset.x = 0; sc.offset.y = 0;
    sc.extent.width = T.width; sc.extent.height = T.height;
    vkCmdSetScissor(T.cmd, 0, 1, &sc);

    bufs[0] = T.pos.buf; bufs[1] = T.col.buf;
    vkCmdBindVertexBuffers(T.cmd, 0, 2, bufs, offsets);

    /* chunked draws keep every dispatch under the GPU back-end vertex cap;
     * DRAW_CHUNK is a multiple of 3 so triangle pairing is never broken */
    for (first = 0; first < total; first += DRAW_CHUNK) {
        n = total - first;
        if (n > DRAW_CHUNK) n = DRAW_CHUNK;
        vkCmdDraw(T.cmd, (uint32_t)n, 1, (uint32_t)first, 0);
    }
    /* the run of small triangles lives at the buffer tail */
    for (first = MAX_VERTS - g_small_verts; first < MAX_VERTS; first += DRAW_CHUNK) {
        n = MAX_VERTS - first;
        if (n > DRAW_CHUNK) n = DRAW_CHUNK;
        vkCmdDraw(T.cmd, (uint32_t)n, 1, (uint32_t)first, 0);
    }

    if (!g_nohud)
        ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), T.cmd);

    vkCmdEndRenderPass(T.cmd);
    if (vkEndCommandBuffer(T.cmd) != VK_SUCCESS) return;

    vkResetFences(T.device, 1, &T.fence);
    memset(&si, 0, sizeof(si));
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &T.cmd;
    if (vkQueueSubmit(T.queue, 1, &si, T.fence) != VK_SUCCESS) return;
    vkWaitForFences(T.device, 1, &T.fence, VK_TRUE, 2000000000ull);

    memset(&pi, 0, sizeof(pi));
    pi.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
    pi.swapchainCount = 1;
    pi.pSwapchains = &T.swapchain;
    pi.pImageIndices = &idx;
    pi.pResults = &res;
    vkQueuePresentKHR(T.queue, &pi);
}

/* ---- fps accounting ------------------------------------------------------ */
static int fps_count = 0, fps = 0;
static uint32_t last_tic = 0, last_frame_tic = 0;

static float frame_dt(void)
{
    uint32_t cur = 0;
    float dt;
    kernel_tic32(NULL, NULL, &cur);
    if (last_frame_tic == 0) last_frame_tic = cur;
    dt = (float)(cur - last_frame_tic) / 1000000.0f;
    last_frame_tic = cur;
    if (dt > 0.1f) dt = 0.1f;
    return dt;
}

static void update_fps(void)
{
    uint32_t low = 0;
    kernel_tic32(NULL, NULL, &low);
    if (last_tic == 0 || (low - last_tic) >= 1000000) {
        last_tic = low;
        fps = fps_count;
        fps_count = 0;
        if (g_fpslog) {
            FILE *fp = fopen(g_fpslog, "w");
            if (fp) { fprintf(fp, "%d\n", fps); fclose(fp); }
        }
    }
    fps_count++;
}

/* ---- input --------------------------------------------------------------- */
static int g_press_mx = 0, g_press_my = 0;
static bool g_orbiting = false;
/* latest pointer position of the live drag.  yaw/pitch are derived from it at
 * render time, so a backlog of queued DRAG events collapses to one position
 * instead of replaying its deltas after the button was released */
static bool g_drag_live = false;
static int g_drag_mx = 0, g_drag_my = 0;
static int g_applied_mx = 0, g_applied_my = 0;

/* Coalesced repaint for discrete input (wheel, button edges).  DRAG events
 * must NOT queue one: x_run dispatches a single event per pass and local
 * repaint events go first, so a repaint per DRAG interleaves a full frame
 * between every two pointer reports -- the server queue then drains at frame
 * rate, a fast pointer builds a backlog, and the UP event waits behind it
 * (the camera keeps orbiting after release).  Instead the continuous loop()
 * renders whenever the queue is empty: DRAGs drain in microseconds and the
 * release lands within one frame. */
static bool g_repaint_req = false;

static void repaint_soon(xwin_t *xwin)
{
    if (!g_repaint_req) {
        g_repaint_req = true;
        xwin_repaint_req(xwin);
    }
}

/* fold the newest drag position into the camera.  Shared by the render loop
 * and the button-up edge so the final position lands exactly once */
static void apply_drag(void)
{
    if (!g_drag_live || !g_orbiting) return;
    g_yaw -= (g_drag_mx - g_applied_mx) * 0.4f;
    g_pitch += (g_drag_my - g_applied_my) * 0.3f;
    if (g_pitch < 10) g_pitch = 10;
    if (g_pitch > 80) g_pitch = 80;
    g_applied_mx = g_drag_mx; g_applied_my = g_drag_my;
}

static void refresh_hover(void)
{
    pick_t p = pick_at(mouse_x, mouse_y, T.width, T.height);
    /* no placement ghost over the UI bar: it would paint through the rings */
    if (ui_hit((float)mouse_x, (float)mouse_y)) p.kind = PICK_NONE;
    if (p.kind != g_hover.kind || p.cell != g_hover.cell ||
        p.level != g_hover.level || p.dir != g_hover.dir) {
        g_hover = p;
        rebuild_hover();
    }
}

static void on_event(xwin_t *xwin, xevent_t *ev)
{
    if (g_nohud) {
        if (ev->type == XEVT_IM && ev->value.im.value == 27 &&
            ev->state == XIM_STATE_PRESS)
            xwin_close(xwin);
        return;
    }
    ImGuiIO &io = ImGui::GetIO();

    if (ev->type == XEVT_IM) {
        int key = ev->value.im.value;
        int32_t state = ev->state;
        key_shift = (ev->value.im.shift != 0);
        key_ctrl = (ev->value.im.ctrl != 0);

        if (state == XIM_STATE_PRESS) {
            if (key == 27) { xwin_close(xwin); return; }
            if (key == 'z' || key == 'Z') { do_undo(); refresh_hover(); }
            if (key == 'h' || key == 'H') g_show_help = !g_show_help;
            if (key >= '1' && key <= '9') { g_color = key - '1'; build_town_into(); }
            if (key == '0') { g_color = 9; build_town_into(); }
            if (key == 276) { g_yaw -= 6.0f; refresh_hover(); }   /* left  */
            if (key == 275) { g_yaw += 6.0f; refresh_hover(); }   /* right */
            if (key == 273) { g_pitch += 4.0f; if (g_pitch > 80) g_pitch = 80; refresh_hover(); }
            if (key == 274) { g_pitch -= 4.0f; if (g_pitch < 10) g_pitch = 10; refresh_hover(); }
            if (key == '=' || key == '+') { g_dist *= 0.9f; if (g_dist < 6) g_dist = 6; refresh_hover(); }
            if (key == '-') { g_dist *= 1.1f; if (g_dist > 80) g_dist = 80; refresh_hover(); }
        }
        ImGuiKey ik = KeyCodeToImGuiKey(key);
        if (ik != ImGuiKey_None)
            io.AddKeyEvent(ik, state == XIM_STATE_PRESS);
        if (state == XIM_STATE_PRESS && key >= 32 && key < 127)
            io.AddInputCharacter(key);
    }
    else if (ev->type == XEVT_MOUSE) {
        gpos_t pos = xwin_get_inside_pos(xwin, ev->value.mouse.x, ev->value.mouse.y);
        int32_t state = ev->state;
        int32_t button = ev->value.mouse.button;
        bool down = (state == MOUSE_STATE_DOWN || state == MOUSE_STATE_DRAG);

        /* wheel notches arrive as MOVE with a scroll button (direction-only) */
        if (button == MOUSE_BUTTON_SCROLL_UP || button == MOUSE_BUTTON_SCROLL_DOWN) {
            if (!ui_hit((float)pos.x, (float)pos.y)) {
                g_dist *= (button == MOUSE_BUTTON_SCROLL_UP) ? 0.9f : 1.1f;
                if (g_dist < 6) g_dist = 6;
                if (g_dist > 80) g_dist = 80;
                mouse_x = pos.x; mouse_y = pos.y;
                refresh_hover();
                repaint_soon(xwin);
            }
            return;
        }

        mouse_x = pos.x;
        mouse_y = pos.y;
        /* feed ImGui per event: a tap that starts and ends between two frames
         * must still reach it (a once-per-frame latch drops those) */
        if (!g_nohud)
            ImGui::GetIO().AddMousePosEvent((float)pos.x, (float)pos.y);
        if (button == MOUSE_BUTTON_LEFT) {
            mouse_buttons[0] = down;
            if (!g_nohud) ImGui::GetIO().AddMouseButtonEvent(0, down);
            if (state == MOUSE_STATE_DOWN) {
                g_press_mx = pos.x; g_press_my = pos.y;
                g_orbiting = false;
                g_drag_live = false;
                g_ui_release = false;
                g_applied_mx = pos.x; g_applied_my = pos.y;
                g_press_on_ui = ui_hit((float)pos.x, (float)pos.y);
                refresh_hover();
                rebuild_hover();   /* ghost appears on press, even without motion */
            }
            else if (state == MOUSE_STATE_CLICK && !g_press_on_ui &&
                     !g_orbiting && !g_drag_live && !g_ui_release) {
                refresh_hover();
                do_place();
                refresh_hover();
            }
            if (state == MOUSE_STATE_UP) {
                apply_drag();      /* settle the last motion before the latch clears */
                g_orbiting = false;
                g_drag_live = false;
                g_ui_release = ui_hit((float)pos.x, (float)pos.y);
                refresh_hover();
                rebuild_hover();   /* ghost disappears on release */
                repaint_soon(xwin);   /* render the final drag position once */
            }
        }
        else if (button == MOUSE_BUTTON_RIGHT) {
            mouse_buttons[1] = down;
            if (!g_nohud) ImGui::GetIO().AddMouseButtonEvent(1, down);
            if (state == MOUSE_STATE_CLICK && !ui_hit((float)pos.x, (float)pos.y) &&
                !g_ui_release) {
                refresh_hover();
                do_remove();
                refresh_hover();
            }
        }
        else if (button == MOUSE_BUTTON_MID) {
            mouse_buttons[2] = down;
            if (!g_nohud) ImGui::GetIO().AddMouseButtonEvent(2, down);
        }
        else if (state == MOUSE_STATE_MOVE && !mouse_buttons[0]) {
            refresh_hover();
        }
        /* motion events may carry button NONE (xmouse promotes the state but
         * not the button), so the held latch decides which button drags.  A
         * stale DRAG backlog arriving after UP sees the latch clear and is
         * ignored: the camera must stop the instant the button is released */
        if (state == MOUSE_STATE_DRAG && mouse_buttons[0] && !g_press_on_ui) {
            int dx = pos.x - g_press_mx, dy = pos.y - g_press_my;
            if (!g_orbiting && dx * dx + dy * dy > 25) {
                g_orbiting = true;
                g_applied_mx = g_press_mx; g_applied_my = g_press_my;
            }
            if (g_orbiting) {
                g_drag_live = true;
                g_drag_mx = pos.x; g_drag_my = pos.y;
                /* no repaint here: loop() renders the newest position as soon
                 * as the queue empties, so DRAGs never queue up behind frames */
            }
        }
    }
}

/* ---- ImGui overlay -------------------------------------------------------- */
static void imgui_check_vk(VkResult err)
{
    if (err != VK_SUCCESS)
        printf("towerbuilder: imgui vulkan error %d\n", (int)err);
}

static void init_imgui(void)
{
    ImGui_ImplVulkan_InitInfo init_info;
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO &io = ImGui::GetIO();
    io.IniFilename = NULL;
    io.DisplaySize = ImVec2((float)T.width, (float)T.height);
    ImGui::StyleColorsDark();
    ImGui::GetStyle().ScaleAllSizes(g_ui);

    memset(&init_info, 0, sizeof(init_info));
    init_info.ApiVersion = VK_API_VERSION_1_3;
    init_info.Instance = T.instance;
    init_info.PhysicalDevice = T.phys;
    init_info.Device = T.device;
    init_info.QueueFamily = T.qfi;
    init_info.Queue = T.queue;
    init_info.DescriptorPoolSize = IMGUI_IMPL_VULKAN_MINIMUM_IMAGE_SAMPLER_POOL_SIZE;
    init_info.MinImageCount = 2;
    init_info.ImageCount = (T.sc_count >= 2) ? T.sc_count : 2;
    init_info.CheckVkResultFn = imgui_check_vk;
    init_info.PipelineInfoMain.RenderPass = T.rp;
    init_info.PipelineInfoMain.Subpass = 0;
    if (!ImGui_ImplVulkan_Init(&init_info))
        printf("towerbuilder: ImGui_ImplVulkan_Init failed\n");
    io.Fonts->AddFontFromFileTTF("/usr/system/fonts/system.ttf", 16.0f * g_ui);
    g_font_small = io.Fonts->AddFontFromFileTTF("/usr/system/fonts/system.ttf", 8.0f * g_ui);
}

static ImGuiKey KeyCodeToImGuiKey(int keycode)
{
    switch (keycode) {
        case 9:   return ImGuiKey_Tab;
        case 27:  return ImGuiKey_Escape;
        case 13:  return ImGuiKey_Enter;
        case 8:   return ImGuiKey_Backspace;
        case 127: return ImGuiKey_Delete;
        case 32:  return ImGuiKey_Space;
        case 276: return ImGuiKey_LeftArrow;
        case 275: return ImGuiKey_RightArrow;
        case 273: return ImGuiKey_UpArrow;
        case 274: return ImGuiKey_DownArrow;
        case '0': return ImGuiKey_0;
        case '1': return ImGuiKey_1;
        case '2': return ImGuiKey_2;
        case '3': return ImGuiKey_3;
        case '4': return ImGuiKey_4;
        case '5': return ImGuiKey_5;
        case '6': return ImGuiKey_6;
        case '7': return ImGuiKey_7;
        case '8': return ImGuiKey_8;
        case '9': return ImGuiKey_9;
        case 'a': case 'A': return ImGuiKey_A;
        case 'b': case 'B': return ImGuiKey_B;
        case 'c': case 'C': return ImGuiKey_C;
        case 'd': case 'D': return ImGuiKey_D;
        case 'e': case 'E': return ImGuiKey_E;
        case 'f': case 'F': return ImGuiKey_F;
        case 'g': case 'G': return ImGuiKey_G;
        case 'h': case 'H': return ImGuiKey_H;
        case 'i': case 'I': return ImGuiKey_I;
        case 'j': case 'J': return ImGuiKey_J;
        case 'k': case 'K': return ImGuiKey_K;
        case 'l': case 'L': return ImGuiKey_L;
        case 'm': case 'M': return ImGuiKey_M;
        case 'n': case 'N': return ImGuiKey_N;
        case 'o': case 'O': return ImGuiKey_O;
        case 'p': case 'P': return ImGuiKey_P;
        case 'q': case 'Q': return ImGuiKey_Q;
        case 'r': case 'R': return ImGuiKey_R;
        case 's': case 'S': return ImGuiKey_S;
        case 't': case 'T': return ImGuiKey_T;
        case 'u': case 'U': return ImGuiKey_U;
        case 'v': case 'V': return ImGuiKey_V;
        case 'w': case 'W': return ImGuiKey_W;
        case 'x': case 'X': return ImGuiKey_X;
        case 'y': case 'Y': return ImGuiKey_Y;
        case 'z': case 'Z': return ImGuiKey_Z;
        case '-': return ImGuiKey_Minus;
        case '=': return ImGuiKey_Equal;
        default:  return ImGuiKey_None;
    }
}

/* the bottom-centre bar: round colour swatches at 2/3 size plus Clear / Exit,
 * width computed from the actual item layout so the whole bar always fits */
static void draw_palette(void)
{
    const float SW = 26.0f * g_ui * (2.0f / 3.0f);
    const float pad = 8.0f * g_ui, gap = 2.0f * g_ui;
    ImGuiStyle &st = ImGui::GetStyle();
    ImFont *sf = g_font_small ? g_font_small : ImGui::GetFont();
    /* measure through the same font+size path the buttons render with, so
     * global font scales cannot desync the bar width from its content */
    ImGui::PushFont(sf, sf->LegacySize);
    ImVec2 tc = ImGui::CalcTextSize("Clear");
    ImVec2 te = ImGui::CalcTextSize("Exit");
    ImGui::PopFont();
    float bw = tc.x + st.FramePadding.x * 2.0f;
    float be = te.x + st.FramePadding.x * 2.0f;
    float bh = tc.y + st.FramePadding.y * 2.0f;
    float swb = SW - 2.0f * g_ui;
    float winw = 2 * pad + 16 * swb + 15 * gap + 10.0f * g_ui + bw + gap + be;
    float winh = 2 * pad + bh;
    float x0 = ((float)T.width - winw) * 0.5f;
    if (x0 < 4.0f) x0 = 4.0f;
    ImGui::SetNextWindowPos(ImVec2(x0, (float)T.height - winh - 8.0f * g_ui),
                            ImGuiCond_Always);
    ImGui::SetNextWindowSize(ImVec2(winw, winh), ImGuiCond_Always);
    ImGui::SetNextWindowBgAlpha(0.35f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(pad, pad));
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(gap, 0.0f));
    ImGui::Begin("palette", NULL,
                 ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoSavedSettings |
                 ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoNav);
    ImDrawList *dl = ImGui::GetWindowDrawList();
    for (int i = 0; i < 16; i++) {
        ImGui::PushID(i);
        if (i > 0) ImGui::SameLine();
        ImGui::InvisibleButton("sw", ImVec2(swb, bh));
        ImVec2 lo = ImGui::GetItemRectMin();
        ImVec2 hi = ImGui::GetItemRectMax();
        ImVec2 c((lo.x + hi.x) * 0.5f, (lo.y + hi.y) * 0.5f);
        const float *col = g_palette[i];
        ImU32 fill = ImGui::GetColorU32(ImVec4(col[0], col[1], col[2], 1.0f));
        dl->AddCircleFilled(c, SW * 0.3846f, fill, 24);
        if (i == g_color)
            dl->AddCircle(c, SW * 0.4615f, IM_COL32(255, 255, 255, 255), 24, SW * 0.0769f);
        else if (ImGui::IsItemHovered())
            dl->AddCircle(c, SW * 0.4615f, IM_COL32(255, 255, 255, 140), 24, SW * 0.0577f);
        if (ImGui::IsItemClicked()) {
            g_color = i;
            build_town_into();
        }
        ImGui::PopID();
    }
    ImGui::SameLine(0, 10.0f * g_ui);
    ImGui::PushFont(sf, sf->LegacySize);
    if (ImGui::Button("Clear")) { do_clear(); refresh_hover(); }
    ImGui::SameLine();
    if (ImGui::Button("Exit")) g_quit = true;
    ImGui::PopFont();
    ui_rect_record();
    ImGui::End();
    ImGui::PopStyleVar(2);
}

static void process_imgui_frame(void)
{
    ImGuiIO &io = ImGui::GetIO();
    io.DisplaySize = ImVec2((float)T.width, (float)T.height);
    /* mouse position/buttons arrive per event in on_event; only the modifier
     * latch is refreshed here */
    io.KeyCtrl = key_ctrl;
    io.KeyShift = key_shift;
    io.KeyAlt = key_alt;
    io.KeySuper = key_super;
    g_ui_nrect = 0;

    ImGui_ImplVulkan_NewFrame();
    ImGui::NewFrame();

    draw_palette();

    if (g_show_help) {
        ImGui::SetNextWindowPos(ImVec2((float)T.width * 0.5f - 170.0f * g_ui, 60.0f * g_ui),
                                ImGuiCond_FirstUseEver);
        ImGui::SetNextWindowBgAlpha(0.80f);
        ImGui::Begin("How to build", &g_show_help, ImGuiWindowFlags_AlwaysAutoResize);
        ImGui::TextUnformatted("Left click water: place a block");
        ImGui::TextUnformatted("Click a roof: stack a floor on top");
        ImGui::TextUnformatted("Click a wall: extend sideways at that floor");
        ImGui::TextUnformatted("Left drag: orbit camera   Wheel: zoom");
        ImGui::TextUnformatted("Right click: remove (blocks above fall)");
        ImGui::TextUnformatted("Palette / 1-0: colour   Z: undo   H: help");
        ImGui::TextUnformatted("ESC: quit");
        ui_rect_record();
        ImGui::End();
    }
}

static void on_repaint(xwin_t *xwin, graph_t *g)
{
    uint32_t idx = 0;
    float dt;
    (void)xwin;
    g_repaint_req = false;
    if (!T.ready) return;
    if (g && g->w > 0 && g->h > 0 &&
        ((uint32_t)g->w != T.width || (uint32_t)g->h != T.height))
        recreate_swapchain((uint32_t)g->w, (uint32_t)g->h);
    if (!T.ready) return;
    g_cur = g;
    /* apply the drag from the newest pointer position, once per frame */
    apply_drag();
    if (vkAcquireNextImageKHR(T.device, T.swapchain, UINT64_MAX, T.acquired,
                              VK_NULL_HANDLE, &idx) != VK_SUCCESS)
        return;
    if (idx >= T.sc_count) idx = 0;
    dt = frame_dt();
    if (!g_nohud) {
        process_imgui_frame();
        ImGui::Render();
    }
    render_frame(idx, dt);
    update_fps();
}

static void loop(void *p)
{
    if (g_quit) {
        xwin_close((xwin_t *)p);
        return;
    }
    xwin_repaint((xwin_t *)p);
    sched_yield();
}

static void cleanup_vulkan(void)
{
    uint32_t i;
    if (!T.device) return;
    for (i = 0; i < T.sc_count; i++) {
        if (T.sc_fbs[i])   vkDestroyFramebuffer(T.device, T.sc_fbs[i], NULL);
        if (T.sc_views[i]) vkDestroyImageView(T.device, T.sc_views[i], NULL);
    }
    hbuf_destroy(T.device, &T.pos);
    hbuf_destroy(T.device, &T.col);
    hbuf_destroy(T.device, &T.ubo);
    if (T.depth_view) vkDestroyImageView(T.device, T.depth_view, NULL);
    if (T.depth_img)  vkDestroyImage(T.device, T.depth_img, NULL);
    if (T.depth_mem)  vkFreeMemory(T.device, T.depth_mem, NULL);
    if (T.acquired)   vkDestroySemaphore(T.device, T.acquired, NULL);
    if (T.fence)      vkDestroyFence(T.device, T.fence, NULL);
    if (T.cpool)      vkDestroyCommandPool(T.device, T.cpool, NULL);
    if (T.dpool)      vkDestroyDescriptorPool(T.device, T.dpool, NULL);
    if (T.pipeline)   vkDestroyPipeline(T.device, T.pipeline, NULL);
    if (T.pl)         vkDestroyPipelineLayout(T.device, T.pl, NULL);
    if (T.dsl)        vkDestroyDescriptorSetLayout(T.device, T.dsl, NULL);
    if (T.rp)         vkDestroyRenderPass(T.device, T.rp, NULL);
    if (T.swapchain)  vkDestroySwapchainKHR(T.device, T.swapchain, NULL);
    vkDestroyDevice(T.device, NULL);
    if (T.surface)  vkDestroySurfaceKHR(T.instance, T.surface, NULL);
    if (T.instance) vkDestroyInstance(T.instance, NULL);
}

int main(int argc, char *argv[])
{
    x_t x;
    xwin_t *xwin;
    if (argc > 1 && argv[1][0] != '-') g_fpslog = argv[1];
    if (argc > 2 && strcmp(argv[2], "nohud") == 0) g_nohud = 1;

    build_grid();
    {
        int a;
        for (a = 1; a < argc; a++) {
            if (strcmp(argv[a], "--demo") == 0) seed_demo_town();
            /* stream tuning: keep back faces / set the split length (0 = off) */
            if (strcmp(argv[a], "--nocull") == 0) g_cull = 0;
            if (strncmp(argv[a], "--edge=", 7) == 0) g_split_edge = (float)atof(argv[a] + 7);
            if (strncmp(argv[a], "--backdist=", 11) == 0) g_back_dist = (float)atof(argv[a] + 11);
            /* --cam=yaw,pitch,dist: start from a given viewpoint */
            if (strncmp(argv[a], "--cam=", 6) == 0) {
                const char *s = argv[a] + 6, *c1 = strchr(s, ','), *c2;
                g_yaw = (float)atof(s);
                if (c1) {
                    g_pitch = (float)atof(c1 + 1);
                    c2 = strchr(c1 + 1, ',');
                    if (c2) g_dist = (float)atof(c2 + 1);
                }
                if (g_pitch < 10) g_pitch = 10;
                if (g_pitch > 80) g_pitch = 80;
                if (g_dist < 6) g_dist = 6;
                if (g_dist > 60) g_dist = 60;
            }
        }
    }

    if (init_vulkan(TOWER_W, TOWER_H) != 0) {
        printf("towerbuilder: Vulkan init failed\n");
        cleanup_vulkan();
        return -1;
    }
    if (!g_nohud) {
        xscreen_info_t scr;
        if (x_screen_info(&scr, 0) == 0 && scr.size.h > 0)
            g_ui = (float)scr.size.h / 600.0f;
        if (g_ui < 1.0f) g_ui = 1.0f;
        if (g_ui > 3.0f) g_ui = 3.0f;
        init_imgui();
    }

    x_init(&x, NULL);
    x.on_loop = loop;
    xwin = xwin_open(&x, -1, 32, 32, TOWER_W, TOWER_H, "towerbuilder", XWIN_STYLE_NORMAL);
    if (xwin == NULL) {
        cleanup_vulkan();
        return -1;
    }
    xwin->on_event = on_event;
    xwin->on_repaint = on_repaint;
    g_xwin = xwin;
    xwin_fullscreen(xwin);
    xwin_set_visible(xwin, true);

    x_run(&x, xwin);

    if (!g_nohud) {
        ImGui_ImplVulkan_Shutdown();
        ImGui::DestroyContext();
    }
    xwin_destroy(xwin);
    cleanup_vulkan();
    return 0;
}