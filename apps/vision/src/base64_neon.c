#include <arm_neon.h>
#include <stddef.h>

static const unsigned char alphabet[64] =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

void vision_base64_neon(const unsigned char *input, size_t length, char *output) {
    const uint8x16x4_t table = vld1q_u8_x4(alphabet);
    // Deinterleave 16 triples, then translate four 6-bit indices per triple.
    while (length >= 48) {
        const uint8x16x3_t bytes = vld3q_u8(input);
        const uint8x16_t a = bytes.val[0], b = bytes.val[1], c = bytes.val[2];
        const uint8x16_t mask = vdupq_n_u8(63);
        uint8x16x4_t encoded;
        encoded.val[0] = vqtbl4q_u8(table, vshrq_n_u8(a, 2));
        encoded.val[1] = vqtbl4q_u8(table, vandq_u8(mask, vorrq_u8(vshlq_n_u8(a, 4), vshrq_n_u8(b, 4))));
        encoded.val[2] = vqtbl4q_u8(table, vandq_u8(mask, vorrq_u8(vshlq_n_u8(b, 2), vshrq_n_u8(c, 6))));
        encoded.val[3] = vqtbl4q_u8(table, vandq_u8(mask, c));
        vst4q_u8((unsigned char *)output, encoded);
        input += 48;
        output += 64;
        length -= 48;
    }
    while (length) {
        const unsigned a = input[0], b = length > 1 ? input[1] : 0;
        const unsigned c = length > 2 ? input[2] : 0;
        output[0] = alphabet[a >> 2];
        output[1] = alphabet[((a & 3) << 4) | (b >> 4)];
        output[2] = length > 1 ? alphabet[((b & 15) << 2) | (c >> 6)] : '=';
        output[3] = length > 2 ? alphabet[c & 63] : '=';
        if (length <= 3) break;
        input += 3;
        output += 4;
        length -= 3;
    }
}
