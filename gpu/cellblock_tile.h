/*
 * cellblock_tile.h: variable-width storage of the fixed-step cell block in
 * 8x8 tiles (the cost model of lbm_mx turned into a GPU layout).
 *
 * A tile record is a header of width tags followed by the packed cells in
 * row-major order (cell l = 8 ly + lx), LSB first:
 *   CBT_CELL    one 4-bit tag (w - 4) per cell: 64 tags, 256 bits;
 *               cell l holds k_q at q w, 9 w bits.
 *   CBT_G2X2T3  one group per 2x2 cells (16 groups, g = 4 (ly/2) + lx/2),
 *               three 4-bit tags per group: rest (q = 0), axis (q = 1..4)
 *               and diagonal (q = 5..8) widths ("2x2 cells, 3 tags");
 *               192 bits; a cell holds k_0 (w0 bits), k_1..4 (w1 each),
 *               k_5..8 (w2 each): w0 + 4 w1 + 4 w2 bits.
 * The stored values do not depend on the mode, only their packing.
 * The size of a record follows from its header. Each tile owns a slot of
 * CBT_SLOT words (the largest possible record, rounded to 32-byte sectors),
 * so a tile never moves; only the words used are read and written.
 */
#ifndef LBMGPU_CELLBLOCK_TILE_H
#define LBMGPU_CELLBLOCK_TILE_H

#include "cellblock.h"

#define CBT_N 8
#define CBT_CELLS 64
#define CBT_CELL 0
#define CBT_G2X2T3 1
#define CBT_CAP_WORDS (8 + CBT_CELLS * CB_Q * CB_KBITS / 32)    /* 332 */
#define CBT_SLOT 336                                              /* 42 sectors of 32 bytes */

template <int MODE> HD int cbt_header_bits(void) { return MODE == CBT_CELL ? 256 : 192; }
HD int cbt_group(int l) { return 4 * ((l >> 3) >> 1) + ((l & 7) >> 1); }
HD int cbt_type(int q) { return q == 0 ? 0 : q < 5 ? 1 : 2; }

/* widths of one cell's own values: w[type] (CELL: the same width three times) */
template <int MODE>
HD void cbt_cell_widths(const int32_t k[CB_Q], int w[3])
{
    if (MODE == CBT_CELL) { w[0] = w[1] = w[2] = cb_width(k); return; }
    w[0] = cb_width_range(k, 0, 1);
    w[1] = cb_width_range(k, 1, 5);
    w[2] = cb_width_range(k, 5, 9);
}

template <int MODE> HD int cbt_cell_bits(const int w[3])
{
    return MODE == CBT_CELL ? CB_Q * w[0] : w[0] + 4 * w[1] + 4 * w[2];
}

template <int MODE> HD int cbt_elem_pos(const int w[3], int q)
{
    if (MODE == CBT_CELL) return q * w[0];
    return q == 0 ? 0 : q < 5 ? w[0] + (q - 1) * w[1] : w[0] + 4 * w[1] + (q - 5) * w[2];
}

/* widths of cell l from a record header */
template <int MODE>
HD void cbt_widths_of(const uint32_t *hdr, int l, int w[3])
{
    if (MODE == CBT_CELL) { w[0] = w[1] = w[2] = (int)cb_get(hdr, 4 * l, 4) + 4; return; }
    int g = cbt_group(l);
    for (int t = 0; t < 3; t++) w[t] = (int)cb_get(hdr, 12 * g + 4 * t, 4) + 4;
}

/* bit offset of every cell in a record (host and tests; kernels scan) */
template <int MODE>
HD void cbt_offsets(const uint32_t *rec, int off[CBT_CELLS])
{
    int pos = cbt_header_bits<MODE>();
    for (int l = 0; l < CBT_CELLS; l++) {
        int w[3];
        cbt_widths_of<MODE>(rec, l, w);
        off[l] = pos;
        pos += cbt_cell_bits<MODE>(w);
    }
}

template <int MODE>
HD int cbt_tile_words(const uint32_t *rec)
{
    int off[CBT_CELLS], w[3];
    cbt_offsets<MODE>(rec, off);
    cbt_widths_of<MODE>(rec, CBT_CELLS - 1, w);
    return (off[CBT_CELLS - 1] + cbt_cell_bits<MODE>(w) + 31) >> 5;
}

template <int MODE>
HD int32_t cbt_get(const uint32_t *rec, const int off[CBT_CELLS], int l, int q)
{
    int w[3];
    cbt_widths_of<MODE>(rec, l, w);
    int n = w[cbt_type(q)];
    return cb_sext(cb_get(rec, off[l] + cbt_elem_pos<MODE>(w, q), n), n);
}

/* group widths: the largest of the cells of each group, per type */
template <int MODE>
HD void cbt_tile_widths(const int32_t k[CBT_CELLS][CB_Q], int w[CBT_CELLS][3])
{
    for (int l = 0; l < CBT_CELLS; l++) cbt_cell_widths<MODE>(k[l], w[l]);
    if constexpr (MODE == CBT_G2X2T3)
    for (int l = 0; l < CBT_CELLS; l++)
        if (((l & 7) & 1) == 0 && ((l >> 3) & 1) == 0) {
            const int m[4] = {l, l + 1, l + 8, l + 9};
            for (int t = 0; t < 3; t++) {
                int x = 0;
                for (int i = 0; i < 4; i++) x = w[m[i]][t] > x ? w[m[i]][t] : x;
                for (int i = 0; i < 4; i++) w[m[i]][t] = x;
            }
        }
}

/* serial packer of a whole tile (host reference); rec must be zeroed */
template <int MODE>
HD int cbt_pack_tile(const int32_t k[CBT_CELLS][CB_Q], uint32_t *rec)
{
    int w[CBT_CELLS][3];
    cbt_tile_widths<MODE>(k, w);
    int pos = cbt_header_bits<MODE>();
    for (int l = 0; l < CBT_CELLS; l++) {
        if (MODE == CBT_CELL) cb_put(rec, 4 * l, 4, (uint32_t)(w[l][0] - 4));
        else if ((l & 1) == 0 && ((l >> 3) & 1) == 0)
            for (int t = 0; t < 3; t++) cb_put(rec, 12 * cbt_group(l) + 4 * t, 4, (uint32_t)(w[l][t] - 4));
        for (int q = 0; q < CB_Q; q++)
            cb_put(rec, pos + cbt_elem_pos<MODE>(w[l], q), w[l][cbt_type(q)], (uint32_t)k[l][q]);
        pos += cbt_cell_bits<MODE>(w[l]);
    }
    return (pos + 31) >> 5;
}

#endif
