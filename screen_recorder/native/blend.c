/* Portable BGR alpha blend. No CPU-specific flags are required to build it.
 *
 * out = (fg * a + bg * (255 - a) + 127) / 255
 * a is round(alpha * 255), clamped to 0..255.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static int alpha_byte(float value) {
    if (value <= 0.0f) {
        return 0;
    }
    if (value >= 1.0f) {
        return 255;
    }
    return (int)(value * 255.0f + 0.5f);
}

/* One row. `alpha` is already 0..255. Solid runs are copied; partial runs are blended. */
static void blend_row(
    const uint8_t *frow,
    const uint8_t *brow,
    const uint8_t *alpha,
    uint8_t *orow,
    int width
) {
    int x = 0;

    while (x < width) {
        int a = alpha[x];
        int start = x;
        x++;
        if (a == 0 || a == 255) {
            const uint8_t *src = a == 255 ? frow : brow;
            while (x < width && alpha[x] == a) {
                x++;
            }
            memcpy(orow + (size_t)start * 3, src + (size_t)start * 3, (size_t)(x - start) * 3);
        } else {
            while (x < width) {
                int next = alpha[x];
                if (next == 0 || next == 255) {
                    break;
                }
                x++;
            }
            for (; start < x; start++) {
                int value = alpha[start];
                int inv = 255 - value;
                const uint8_t *f = frow + (size_t)start * 3;
                const uint8_t *b = brow + (size_t)start * 3;
                uint8_t *o = orow + (size_t)start * 3;
                o[0] = (uint8_t)((f[0] * value + b[0] * inv + 127) / 255);
                o[1] = (uint8_t)((f[1] * value + b[1] * inv + 127) / 255);
                o[2] = (uint8_t)((f[2] * value + b[2] * inv + 127) / 255);
            }
        }
    }
}

int blend_bgr_u8(
    const uint8_t *fg,
    int fg_stride,
    const uint8_t *bg,
    int bg_stride,
    const uint8_t *alpha,
    int alpha_stride,
    uint8_t *out,
    int out_stride,
    int width,
    int height
) {
    int y;

    if (fg == NULL || bg == NULL || alpha == NULL || out == NULL) {
        return -1;
    }
    if (width <= 0 || height <= 0 || fg_stride < width * 3 || bg_stride < width * 3 ||
        out_stride < width * 3 || alpha_stride < width) {
        return -1;
    }
    for (y = 0; y < height; y++) {
        blend_row(
            fg + (size_t)y * (size_t)fg_stride,
            bg + (size_t)y * (size_t)bg_stride,
            alpha + (size_t)y * (size_t)alpha_stride,
            out + (size_t)y * (size_t)out_stride,
            width
        );
    }
    return 0;
}

int blend_bgr_f32(
    const uint8_t *fg,
    int fg_stride,
    const uint8_t *bg,
    int bg_stride,
    const float *alpha,
    int alpha_stride,
    uint8_t *out,
    int out_stride,
    int width,
    int height
) {
    int y;
    int x;
    static _Thread_local uint8_t *row = NULL;
    static _Thread_local int row_width = 0;

    if (fg == NULL || bg == NULL || alpha == NULL || out == NULL) {
        return -1;
    }
    if (width <= 0 || height <= 0 || fg_stride < width * 3 || bg_stride < width * 3 ||
        out_stride < width * 3 || alpha_stride < width) {
        return -1;
    }
    if (row_width < width) {
        uint8_t *grown = (uint8_t *)realloc(row, (size_t)width);
        if (grown == NULL) {
            return -1;
        }
        row = grown;
        row_width = width;
    }

    for (y = 0; y < height; y++) {
        const float *arow = alpha + (size_t)y * (size_t)alpha_stride;
        for (x = 0; x < width; x++) {
            row[x] = (uint8_t)alpha_byte(arow[x]);
        }
        blend_row(
            fg + (size_t)y * (size_t)fg_stride,
            bg + (size_t)y * (size_t)bg_stride,
            row,
            out + (size_t)y * (size_t)out_stride,
            width
        );
    }
    return 0;
}
