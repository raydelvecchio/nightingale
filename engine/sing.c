// sing: the neural singer of tools/neural.py as one C program. It reads a score (the format of tools/vocal.py), sings each phrase with a DiffSinger voice through ONNX Runtime's C library and
// writes sounds/SCORE/SOUND-v1-1.wav: no Python at render time. Every number it hands the models is the one tools/neural.py hands them; that file stays the reference and the fallback.
// usage: sing write SCORE [--voice V] [--again] [key=value ...] | serve [MINUTES]
//        checks against Python: sing zig | words LIST | prim STEP IN OUT [P] | model FILE.onnx SEED THREADS IN OUT
// build: cc -O3 -ffast-math -mcpu=native -pthread -ffp-contract=off engine/sing.c -o bin/sing -lm -Imodels/ort/include models/ort/lib/libonnxruntime.1.32.0.dylib -Wl,-rpath,@executable_path/../models/ort/lib
//        (the renderer's line, the library setup.sh fetches, and -ffp-contract=off: a multiply and an add stay two steps unless fma() is written, which is how numpy rounds. Without it the
//        compiler fuses them wherever it likes and takes land a last bit away from Python's.)
// exit status: 0 sung. 1 the score is wrong (a line starting with ! says how). 3 the job needs something only tools/neural.py does (nothing was written; neural.py then sings it).
// Each voice is read from models/svs/voices/NAME/sing.txt and words from models/svs/words.txt, both written by `tools/neural.py flat`. Notes on speed and proof: research/voice/notes/fast.md
#include <arpa/inet.h>
#include <dirent.h>
#include <fcntl.h>
#include <mach-o/dyld.h>
#include <math.h>
#include <netinet/in.h>
#include <setjmp.h>
#include <signal.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <unistd.h>
#include <utime.h>
#include "onnxruntime_c_api.h"
#pragma float_control(precise, on)  // the planning arithmetic is done exactly as written, as numpy does it: the same frames, lengths and curves reach the models
#pragma STDC FP_CONTRACT OFF
// The maths library is called through pointers the compiler cannot see through: under -ffast-math it would swap pow(2, x) for exp2(x), pow(x, 1.5) for x * sqrt(x) and a sin beside a cos for one joint
// call, each a last bit away from what numpy computes
static double (*volatile sin_)(double) = sin, (*volatile cos_)(double) = cos, (*volatile tan_)(double) = tan, (*volatile exp_)(double) = exp, (*volatile log_)(double) = log, (*volatile log2_)(double) = log2, (*volatile log10_)(double) = log10, (*volatile log1p_)(double) = log1p, (*volatile pow_)(double, double) = pow;
static float (*volatile expf_)(float) = expf, (*volatile logf_)(float) = logf;
#define sin sin_
#define cos cos_
#define tan tan_
#define exp exp_
#define log log_
#define log2 log2_
#define log10 log10_
#define log1p log1p_
#define pow pow_
#define expf expf_
#define logf logf_

#define SR 44100
#define NC 21
typedef unsigned char uc;
typedef uint64_t u64;
static char ROOT[900], SVS[1000], ERR[2100], AT[1300];  // AT: which line of which score is being read, for the message when it is wrong
static FILE *OUT;  // where a job prints: this program's output, or the connection of whoever asked a loaded singer
static jmp_buf JOB;
static int SERVING, THREADS = 4, GPU = -1, TIMES;
static const char *WHO = "bin/sing";
static void *KEEP[1 << 18];
static int NKEEP;  // all that a job allocates, freed when it ends
static void *get(size_t n) { void *p = calloc(n ? n : 1, 1); if (!p || NKEEP >= (1 << 18)) { fprintf(stderr, "sing: out of memory\n"); exit(2); } return KEEP[NKEEP++] = p; }
static void clear(void) { while (NKEEP) free(KEEP[--NKEEP]); }
static void leave(int st, const char *f, va_list a) {
    int k = st == 1 ? snprintf(ERR, sizeof ERR, "%s", AT) : 0; vsnprintf(ERR + k, sizeof ERR - k, f, a); AT[0] = 0;
    if (SERVING) longjmp(JOB, st);
    if (st == 1) fprintf(stderr, "! %s\n", ERR); else if (getenv("SING_WHY")) fprintf(stderr, "sing: left to tools/neural.py: %s\n", ERR);
    exit(st);
}
static void die(const char *f, ...) { va_list a; va_start(a, f); leave(1, f, a); }     // the score or the command is wrong
static void python(const char *f, ...) { va_list a; va_start(a, f); leave(3, f, a); }  // only tools/neural.py can do this job
static double now(void) { struct timeval t; gettimeofday(&t, 0); return t.tv_sec + t.tv_usec * 1e-6; }
static double clip(double x, double a, double b) { return x < a ? a : x > b ? b : x; }
static double mx(double a, double b) { return a > b ? a : b; }
static double mn(double a, double b) { return a < b ? a : b; }
static char *slurp(const char *f, size_t *n) {
    FILE *h = fopen(f, "rb"); if (!h) return 0;
    fseek(h, 0, SEEK_END); long z = ftell(h); rewind(h); char *b = malloc(z + 1);
    if (fread(b, 1, z, h) != (size_t)z) { fclose(h); free(b); return 0; }
    fclose(h); b[z] = 0; if (n) *n = z; return b;
}
static long long mtime(const char *f, long long *size) { struct stat s; if (stat(f, &s)) { if (size) *size = -1; return 0; } if (size) *size = s.st_size; return (long long)s.st_mtimespec.tv_sec * 1000000000LL + s.st_mtimespec.tv_nsec; }

// ---------------------------------------------------------------- numpy's and scipy's arithmetic
static double kth(double *a, int n, int k) {  // the k-th smallest; afterwards nothing right of it is smaller
    int lo = 0, hi = n - 1;
    while (lo < hi) {
        double p = a[(lo + hi) / 2]; int i = lo, j = hi;
        while (i <= j) { while (a[i] < p) i++; while (a[j] > p) j--; if (i <= j) { double t = a[i]; a[i] = a[j]; a[j] = t; i++; j--; } }
        if (k <= j) hi = j; else if (k >= i) lo = i; else break;
    }
    return a[k];
}
static double pct(const double *x, int n, double q) {  // numpy.percentile
    double *s = get(n * sizeof *s), p = q / 100 * (n - 1); int i = (int)p; memcpy(s, x, n * sizeof *s);
    double a = kth(s, n, i), b = a, t = p - i; if (i + 1 < n) { b = s[i + 1]; for (int k = i + 2; k < n; k++) if (s[k] < b) b = s[k]; }
    return t >= .5 ? b - (b - a) * (1 - t) : a + (b - a) * t;
}
static double median(const double *x, int n) {  // numpy.median: the middle one, or the mean of the middle two
    double *s = get(n * sizeof *s); memcpy(s, x, n * sizeof *s); double a = kth(s, n, (n - 1) / 2), b = a;
    if (!(n % 2)) { b = s[n / 2]; for (int k = n / 2 + 1; k < n; k++) if (s[k] < b) b = s[k]; }
    return n % 2 ? a : (a + b) / 2;
}
static double psum(const double *a, int n) {  // numpy's way of adding many numbers: eight running sums, joined in pairs, and long runs split in two
    if (n < 8) { double r = 0; for (int i = 0; i < n; i++) r += a[i]; return r; }
    if (n <= 128) { double r[8], t; int i; for (i = 0; i < 8; i++) r[i] = a[i]; for (i = 8; i < n - n % 8; i += 8) for (int k = 0; k < 8; k++) r[k] += a[i + k]; t = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7])); for (; i < n; i++) t += a[i]; return t; }
    int h = n / 2; h -= h % 8; return psum(a, h) + psum(a + h, n - h);
}
static float psumf(const float *a, int n) {  // the same in single precision
    if (n < 8) { float r = 0; for (int i = 0; i < n; i++) r += a[i]; return r; }
    if (n <= 128) { float r[8], t; int i; for (i = 0; i < 8; i++) r[i] = a[i]; for (i = 8; i < n - n % 8; i += 8) for (int k = 0; k < 8; k++) r[k] += a[i + k]; t = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7])); for (; i < n; i++) t += a[i]; return t; }
    int h = n / 2; h -= h % 8; return psumf(a, h) + psumf(a + h, n - h);
}
static double sdev(const double *x, int n) {  // numpy.std
    double m = psum(x, n) / n, *d = get(n * sizeof *d); for (int i = 0; i < n; i++) { d[i] = x[i] - m; d[i] = d[i] * d[i]; }
    return sqrt(psum(d, n) / n);
}
static double *gauss(const double *x, int n, double sd) {  // scipy's gaussian_filter1d to the last bit: a reach of 4 sd, the ends mirrored, each output adding its pairs from the farthest inwards
    int r = (int)(4 * sd + .5), one = r < 10 ? r : r % 8; double *y = get(n * sizeof *y), *w = get((2 * r + 1) * sizeof *w), *e = get((n + 2 * r) * sizeof *e), s;
    for (int k = -r; k <= r; k++) w[k + r] = exp(-.5 / (sd * sd) * (k * k));
    s = psum(w, 2 * r + 1); for (int k = 0; k <= 2 * r; k++) w[k] = w[k] / s;
    for (int i = -r; i < n + r; i++) { int q = i; while (q < 0 || q >= n) q = q < 0 ? -q - 1 : 2 * n - 1 - q; e[i + r] = x[q]; }
    for (int i = 0; i < n; i++) {
        const double *c = e + r + i; double a = c[0] * w[r];
        for (int j = -r; j < -one; j++) a += (c[j] + c[-j]) * w[j + r];  // scipy's compiled loop takes the pairs eight at a time when there are ten or more, each product then added in turn,
        for (int j = -one; j < 0; j++) a = fma(c[j] + c[-j], w[j + r], a);  // and the rest one by one, multiply and add fused (scipy 1.18 as built for this processor; checked by research/voice/notes/fast.md's step test)
        y[i] = a;
    }
    return y;
}
static double interp(double x, const double *xp, const double *fp, int n) {  // numpy.interp for rising xp; its multiply and add are one fused step, as numpy is compiled
    if (x <= xp[0]) return fp[0];
    if (x >= xp[n - 1]) return fp[n - 1];
    int lo = 0, hi = n - 1; while (hi - lo > 1) { int m = (lo + hi) / 2; if (xp[m] <= x) lo = m; else hi = m; }
    return fma((fp[hi] - fp[lo]) / (xp[hi] - xp[lo]), x - xp[lo], fp[lo]);
}

// numpy.random.default_rng: a seed spread into 256 bits, the PCG64 generator, and normal numbers by the 256-layer table (the ziggurat)
static const unsigned long long ZW[256] = {  // numpy's table for normal numbers: the width of each of the 256 layers, as the bits of a double
    0x3ccf493b7815d979, 0x3c8b8d0be3fdf6c6, 0x3c9250af3c2c5bb4, 0x3c957cb938443b61, 0x3c9801fce82fa70c, 0x3c9a230c2e4cd0bc, 0x3c9c004d2f3861f7, 0x3c9dac2f5a747274, 0x3c9f32482d4cd5c3, 0x3ca04d32278ebbad, 0x3ca0f5053b025d43, 0x3ca192a697413677,
    0x3ca227a28f7a1af5, 0x3ca2b52e3863d880, 0x3ca33c3fc05791f5, 0x3ca3bd9ec1a2b12f, 0x3ca439ef8dff9b55, 0x3ca4b1bb363dfea7, 0x3ca52575621ad374, 0x3ca59580a707ce96, 0x3ca60231cfd97eea, 0x3ca66bd261a37c3d, 0x3ca6d2a292000570, 0x3ca736dad346f8a6,
    0x3ca798ad10b32a77, 0x3ca7f845ad46f543, 0x3ca855cc53430a77, 0x3ca8b1649e7b769a, 0x3ca90b2ea94ecf98, 0x3ca96347822c1eea, 0x3ca9b9c98e38c546, 0x3caa0eccdca4a72c, 0x3caa62676d77cd59, 0x3caab4ad6e101630, 0x3cab05b16d136c9c, 0x3cab558487427a29,
    0x3caba4368e529f3a, 0x3cabf1d62abf8232, 0x3cac3e70f9594ef3, 0x3cac8a13a5323b61, 0x3cacd4c9fe72268b, 0x3cad1e9f0e80b748, 0x3cad679d29e41f10, 0x3cadafce0023b8c3, 0x3cadf73aa9f17653, 0x3cae3debb5d2edfe, 0x3cae83e9337a6f00, 0x3caec93abdf982ce,
    0x3caf0de784f06226, 0x3caf51f654d8f688, 0x3caf956d9e87d7ae, 0x3cafd8537dfa2eac, 0x3cb00d56e04234ec, 0x3cb02e40f5398f9a, 0x3cb04eea9e16a5fc, 0x3cb06f565b72a010, 0x3cb08f869071f40b, 0x3cb0af7d84bc6113, 0x3cb0cf3d664bcc7f, 0x3cb0eec84b16086b,
    0x3cb10e20329515ee, 0x3cb12d4707310fbe, 0x3cb14c3e9f8e9141, 0x3cb16b08bfc4201e, 0x3cb189a71a78da34, 0x3cb1a81b51ee6d88, 0x3cb1c666f8f82acb, 0x3cb1e48b93e0d42e, 0x3cb2028a9940a09f, 0x3cb2206572c4c6e9, 0x3cb23e1d7de9c31f, 0x3cb25bb40ca96bfb,
    0x3cb2792a661dd37f, 0x3cb29681c719d71b, 0x3cb2b3bb62b82eda, 0x3cb2d0d862e1b853, 0x3cb2edd9e8cba98e, 0x3cb30ac10d6e48d7, 0x3cb3278ee1f4b930, 0x3cb3444470265ea1, 0x3cb360e2baca52d5, 0x3cb37d6abe05586a, 0x3cb399dd6fb2b264, 0x3cb3b63bbfb83d03,
    0x3cb3d28698561de0, 0x3cb3eebede725a83, 0x3cb40ae571e09e74, 0x3cb426fb2da6745d, 0x3cb44300e83c30a4, 0x3cb45ef773cac75d, 0x3cb47adf9e66c336, 0x3cb496ba32488f2f, 0x3cb4b287f602415d, 0x3cb4ce49acb311dc, 0x3cb4ea001638a605, 0x3cb505abef5e5562,
    0x3cb5214df20a8b5a, 0x3cb53ce6d56a664f, 0x3cb558774e1bb2c8, 0x3cb574000e555f78, 0x3cb58f81c60e8514, 0x3cb5aafd23241b59, 0x3cb5c672d17d733d, 0x3cb5e1e37b2f8cd3, 0x3cb5fd4fc89f5e38, 0x3cb618b860a31fc3, 0x3cb6341de8a2b0a2, 0x3cb64f8104b7260b,
    0x3cb66ae257c99672, 0x3cb6864283b13137, 0x3cb6a1a22950b2b1, 0x3cb6bd01e8b343bb, 0x3cb6d8626128d352, 0x3cb6f3c43161f854, 0x3cb70f27f78b68eb, 0x3cb72a8e516914c6, 0x3cb745f7dc70eedc, 0x3cb7616535e5731f, 0x3cb77cd6faeff449, 0x3cb7984dc8babd93,
    0x3cb7b3ca3c8b1409, 0x3cb7cf4cf3db22fb, 0x3cb7ead68c73dee7, 0x3cb80667a486ea1f, 0x3cb82200dac88676, 0x3cb83da2ce899f15, 0x3cb8594e1fd1f5bd, 0x3cb875036f7a7ec5, 0x3cb890c35f47f72d, 0x3cb8ac8e9205c043, 0x3cb8c865aba10c9c, 0x3cb8e44951446a27,
    0x3cb9003a2973b58f, 0x3cb91c38dc288347, 0x3cb9384612ef0afc, 0x3cb954627903a28a, 0x3cb9708ebb70d5ee, 0x3cb98ccb892e2a31, 0x3cb9a919933f99bf, 0x3cb9c5798cd5d92c, 0x3cb9e1ec2b6f7411, 0x3cb9fe7226fad24a, 0x3cba1b0c39f93692, 0x3cba37bb21a2c85b,
    0x3cba547f9e0bbb88, 0x3cba715a724aa9a4, 0x3cba8e4c64a0313d, 0x3cbaab563e9ff108, 0x3cbac878cd5af5ce, 0x3cbae5b4e18bb336, 0x3cbb030b4fc3a11a, 0x3cbb207cf09a985b, 0x3cbb3e0aa0e00c00, 0x3cbb5bb541ce3d03, 0x3cbb797db93f8927, 0x3cbb9764f1e5f73c,
    0x3cbbb56bdb85256e, 0x3cbbd3936b2ec0a2, 0x3cbbf1dc9b81ae83, 0x3cbc10486cec16a0, 0x3cbc2ed7e5f07a2d, 0x3cbc4d8c136e0d1c, 0x3cbc6c6608ec8705, 0x3cbc8b66e0eba617, 0x3cbcaa8fbd36a2ab, 0x3cbcc9e1c73bd690, 0x3cbce95e3068e037, 0x3cbd0906328b8f6e,
    0x3cbd28db1037ef20, 0x3cbd48de1533c647, 0x3cbd691096e7f123, 0x3cbd8973f4d7fba5, 0x3cbdaa0999206e70, 0x3cbdcad2f8fc490e, 0x3cbdebd195522e37, 0x3cbe0d06fb49d21c, 0x3cbe2e74c4ea46f6, 0x3cbe501c99c1d188, 0x3cbe72002f97fe25, 0x3cbe94214b2abf0a,
    0x3cbeb681c0f76f08, 0x3cbed9237610a73a, 0x3cbefc086101eca9, 0x3cbf1f328ac25321, 0x3cbf42a40fb74d6d, 0x3cbf665f20c90168, 0x3cbf8a6604899782, 0x3cbfaebb187122bf, 0x3cbfd360d22fe785, 0x3cbff859c118f60b, 0x3cc00ed447d3a075, 0x3cc021a8028fc947,
    0x3cc034a983a902ab, 0x3cc047da4e3ef5c7, 0x3cc05b3bf6adb37e, 0x3cc06ed023a72668, 0x3cc082988f632e17, 0x3cc0969708e8a254, 0x3cc0aacd7571c0c4, 0x3cc0bf3dd1eed448, 0x3cc0d3ea34aa3d30, 0x3cc0e8d4cf116593, 0x3cc0fdffefa69fb6, 0x3cc1136e04207041,
    0x3cc129219bbb5d35, 0x3cc13f1d69c4096d, 0x3cc1556448602e3b, 0x3cc16bf93b9deef3, 0x3cc182df74d21261, 0x3cc19a1a564eebac, 0x3cc1b1ad777f2f8e, 0x3cc1c99ca971a694, 0x3cc1e1ebfbe4ae39, 0x3cc1fa9fc2e2d901, 0x3cc213bc9d04cc81, 0x3cc22d477a6fd3ee,
    0x3cc24745a4ac9c24, 0x3cc261bcc77658e0, 0x3cc27cb2faa8592e, 0x3cc2982ecd770e78, 0x3cc2b437532a0a52, 0x3cc2d0d43196db97, 0x3cc2ee0db1a978f5, 0x3cc30becd256aeee, 0x3cc32a7b5e68a4a3, 0x3cc349c405ae12a3, 0x3cc369d27a33a840, 0x3cc38ab39256410a,
    0x3cc3ac7570ae88fa, 0x3cc3cf27b31704a6, 0x3cc3f2dbaa60f475, 0x3cc417a49cb9e5da, 0x3cc43d9815545e94, 0x3cc464ce44a73a15, 0x3cc48d62759c43bc, 0x3cc4b7739d6b5a27, 0x3cc4e3250dcd8902, 0x3cc5109f53e9ac41, 0x3cc54011523a7e42, 0x3cc571b1a94ae41b,
    0x3cc5a5c08b718dd9, 0x3cc5dc8a243ad0fe, 0x3cc61669cf861e4c, 0x3cc653ce7b006aea, 0x3cc69540be9fe5c3, 0x3cc6db6b8d09e232, 0x3cc72728f05f7a34, 0x3cc7799556090673, 0x3cc7d42df4d6ce8c, 0x3cc839030529f234, 0x3cc8ab0fbfaa7c14, 0x3cc92ee0946f4496,
    0x3cc9cbee014057ab, 0x3cca8fdc7894775a, 0x3ccb981f3878fdb1, 0x3ccd3bb48209ad33};
static const char ZK[] = "1111121222221121121112121111111211121111121111111112112112121111111112112121111111111122121122211111211211111121111111111111211121111121211211221111122121211221112112222121111112211111111111121221111112112111111111121111121211111122112111111211112111122211";  // each layer's whole-number threshold is its width over the next one's, times 2^52, rounded down, plus this digit minus 1
static const unsigned long long ZSUM = 0x1811175e6b9de63eULL;  // the thresholds and heights, each times its place, added up: checked when the table is built
typedef struct { __uint128_t s, inc; } Rng;
static u64 ZKI[256];
static double ZWI[256], ZFI[256];
static void zig(void) {
    double x[256]; u64 sum = 0;
    for (int i = 0; i < 256; i++) { memcpy(&ZWI[i], &ZW[i], 8); x[i] = ZWI[i] * 4503599627370496.; ZFI[i] = i ? exp(-.5 * x[i] * x[i]) : 1; }
    { u64 u; memcpy(&u, &ZFI[38], 8); u += 1; memcpy(&ZFI[38], &u, 8); }  // the one height numpy's table rounds the other way
    for (int i = 0; i < 256; i++) { double q = x[i ? i - 1 : 255] / x[i]; u64 u; memcpy(&u, &ZFI[i], 8); ZKI[i] = i == 1 ? 0 : (u64)(q * 4503599627370496.) + (ZK[i] - '1'); sum += (ZKI[i] + u) * (i + 1); }
    if (sum != ZSUM) python("this build's table for normal numbers is not numpy's");
}
static uint32_t hmix(uint32_t v, uint32_t *h) { v ^= *h; *h *= 0x931e8875u; v *= *h; return v ^ v >> 16; }
static uint32_t mix2(uint32_t x, uint32_t y) { uint32_t r = 0xca01f9ddu * x - 0x4973f715u * y; return r ^ r >> 16; }
static void step(Rng *g) { g->s = g->s * (((__uint128_t)2549297995355413924ULL << 64) + 4865540595714422341ULL) + g->inc; }
static Rng seeded(u64 seed) {
    uint32_t e[2] = {(uint32_t)seed, (uint32_t)(seed >> 32)}, pool[4], h = 0x43b0d7e5u, hb = 0x8b51f9ddu, o[8]; int ne = e[1] ? 2 : 1; u64 w[4];
    for (int i = 0; i < 4; i++) pool[i] = hmix(i < ne ? e[i] : 0, &h);
    for (int s = 0; s < 4; s++) for (int d = 0; d < 4; d++) if (s != d) pool[d] = mix2(pool[d], hmix(pool[s], &h));
    for (int i = 0; i < 8; i++) { uint32_t v = pool[i % 4] ^ hb; hb *= 0x58f38dedu; v *= hb; o[i] = v ^ v >> 16; }
    for (int i = 0; i < 4; i++) w[i] = o[2 * i] | (u64)o[2 * i + 1] << 32;
    Rng g = {0, ((((__uint128_t)w[2] << 64) | w[3]) << 1) | 1}; step(&g); g.s += ((__uint128_t)w[0] << 64) | w[1]; step(&g); return g;
}
static u64 next(Rng *g) { step(g); u64 x = (u64)(g->s >> 64) ^ (u64)g->s; int r = (int)(g->s >> 122); return x >> r | x << (-r & 63); }
static double uniform(Rng *g) { return (next(g) >> 11) * (1. / 9007199254740992.); }
static double normal(Rng *g) {
    for (;;) {
        u64 r = next(g); int i = r & 255; r >>= 8; int neg = r & 1; u64 a = (r >> 1) & 0x000fffffffffffffULL; double x = a * ZWI[i];
        if (neg) x = -x;
        if (a < ZKI[i]) return x;
        if (!i) { for (;;) { double xx = -0.27366123732975827203338247596 * log1p(-uniform(g)), yy = -log1p(-uniform(g)); if (yy + yy > xx * xx) return (a >> 8) & 1 ? -(3.6541528853610087963519472518 + xx) : 3.6541528853610087963519472518 + xx; } }
        else if ((ZFI[i - 1] - ZFI[i]) * uniform(g) + ZFI[i] < exp(-.5 * x * x)) return x;
    }
}

// ---------------------------------------------------------------- models
// The diffusion models and some sound stages draw their own noise, seeded when a model is loaded. Python sets one seed for the whole runtime (onnxruntime.set_seed) and each drawing node adds its
// own number in the graph; the C library has no such call, so the same seed is written into the model itself: every Random* node gets the attribute `seed` = the seed + 1 + its number.
typedef struct { uc *b; size_t n, cap; } Buf;
typedef struct { Buf b; size_t at[16]; int idx[16], k, ni, noisy; } Model;  // a model's bytes, where each seed is written, and the number of the node it belongs to
enum { MODEL, GRAPH, NODE, ATTR };
static void put(Buf *o, const void *d, size_t n) { if (o->n + n > o->cap) { o->cap = (o->n + n) * 5 / 4 + 64; o->b = realloc(o->b, o->cap); if (!o->b) { fprintf(stderr, "sing: out of memory\n"); exit(2); } } memcpy(o->b + o->n, d, n); o->n += n; }
static void putv(Buf *o, u64 v) { uc t[10]; int k = 0; do { t[k] = v & 127; v >>= 7; if (v) t[k] |= 128; k++; } while (v); put(o, t, k); }
static u64 vint(const uc **p, const uc *e) { u64 v = 0; int s = 0; while (*p < e) { uc c = *(*p)++; v |= (u64)(c & 127) << s; s += 7; if (!(c & 128)) break; } return v; }
static int walk(const uc *p, size_t n, Buf *o, int kind, Model *m) {  // copies one message of an ONNX file. Returns 1 for a node that is a Constant (the runtime does not number those), and for an attribute called seed
    const uc *e = p + n; int ni = 0, random = 0, constant = 0, seeded_ = 0, named = 0;
    while (p < e) {
        const uc *q = p; u64 tag = vint(&p, e); int f = (int)(tag >> 3), w = tag & 7; size_t len = 0;
        if (w == 0) vint(&p, e); else if (w == 1) p += 8; else if (w == 5) p += 4; else if (w == 2) { len = vint(&p, e); p += len; } else python("a model file this program cannot read");
        if (p > e) python("a model file that ends early");
        int sub = w != 2 ? -1 : kind == MODEL && f == 7 ? GRAPH : kind == GRAPH && f == 1 ? NODE : kind == NODE && f == 5 ? ATTR : kind == ATTR && f == 6 ? GRAPH : -1;
        if (kind == NODE && f == 4 && w == 2) { random = len >= 6 && !memcmp(p - len, "Random", 6); constant = len == 8 && !memcmp(p - len, "Constant", 8); }
        if (kind == ATTR && f == 1 && w == 2) named = len == 4 && !memcmp(p - len, "seed", 4);
        if (sub < 0) { put(o, q, p - q); continue; }
        Buf c = {0}; int k0 = m->k, mine = m->ni; if (sub == NODE) m->ni = ni;
        int r = walk(p - len, len, &c, sub, m); m->ni = mine;
        if (sub == NODE && !r) ni++;
        if (sub == ATTR && r) seeded_ = 1;
        putv(o, tag); putv(o, c.n); for (int i = k0; i < m->k; i++) m->at[i] += o->n;
        put(o, c.b, c.n); free(c.b);
    }
    if (kind == NODE && random) {
        m->noisy = 1;
        if (!seeded_) { uc a[16] = {0x2a, 14, 0x0a, 4, 's', 'e', 'e', 'd', 0x15, 0, 0, 0, 0, 0xa0, 0x01, 0x01}; if (m->k >= 16) python("a model with more noise sources than this program keeps"); m->at[m->k] = o->n + 9; m->idx[m->k++] = m->ni; put(o, a, 16); }
    }
    return kind == NODE ? constant : named;
}
static void load(Model *m, const char *f) {
    int h = open(f, O_RDONLY); struct stat s; if (h < 0 || fstat(h, &s)) die("cannot read %s", f);
    uc *b = mmap(0, s.st_size, PROT_READ, MAP_PRIVATE, h, 0); close(h); if (b == MAP_FAILED) die("cannot read %s", f);
    memset(m, 0, sizeof *m); walk(b, s.st_size, &m->b, MODEL, m); munmap(b, s.st_size);
}
static void seed(Model *m, long long py) {
    for (int i = 0; i < m->k; i++) { float v = (float)(py + 1 + m->idx[i]); if ((long long)v != py + 1 + m->idx[i] || py < 0) python("a seed too large to hand to the models exactly"); memcpy(m->b.b + m->at[i], &v, 4); }
}

static const OrtApi *O;
static OrtEnv *ENV;
static OrtAllocator *AL;
static OrtMemoryInfo *MI;
typedef struct { OrtSession *s; size_t ni, no; char *in[32], *out[32]; int type[32], rank[32], gpu; } Sess;
typedef struct { const char *name; int rank; int64_t dim[3]; const double *d; OrtValue *v; } Feed;  // one named input: numbers (cast to what the model asks for), or a tensor another model gave
static void ok(OrtStatus *s) { if (s) { char m[500]; snprintf(m, sizeof m, "%s", O->GetErrorMessage(s)); O->ReleaseStatus(s); die("the model runtime: %s", m); } }
static void ort(void) {
    if (O) return;
    O = OrtGetApiBase()->GetApi(ORT_API_VERSION); if (!O) die("models/ort holds an older ONNX Runtime than this program was built for");
    ok(O->CreateEnv(ORT_LOGGING_LEVEL_ERROR, "sing", &ENV)); ok(O->GetAllocatorWithDefaultOptions(&AL)); ok(O->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &MI));
}
static Sess *session(const char *path, const Model *m, int gpu) {  // from a file, or from bytes that carry a seed. gpu: through CoreML where it can; 0 comes back if it cannot
    OrtSessionOptions *so; ort(); ok(O->CreateSessionOptions(&so)); ok(O->SetIntraOpNumThreads(so, THREADS)); ok(O->SetInterOpNumThreads(so, 1)); ok(O->SetSessionLogSeverityLevel(so, 3));
    if (gpu) { const char *k[] = {"ModelFormat", "MLComputeUnits"}, *v[] = {"MLProgram", "ALL"}; OrtStatus *e = O->SessionOptionsAppendExecutionProvider(so, "CoreML", k, v, 2); if (e) { O->ReleaseStatus(e); O->ReleaseSessionOptions(so); return 0; } }
    Sess *s = calloc(1, sizeof *s); OrtStatus *e = m ? O->CreateSessionFromArray(ENV, m->b.b, m->b.n, so, &s->s) : O->CreateSession(ENV, path, so, &s->s); O->ReleaseSessionOptions(so); s->gpu = gpu;
    if (e && gpu) { O->ReleaseStatus(e); free(s); return 0; }
    ok(e); ok(O->SessionGetInputCount(s->s, &s->ni)); ok(O->SessionGetOutputCount(s->s, &s->no)); if (s->ni > 32 || s->no > 32) die("a model with more than 32 inputs");
    for (size_t i = 0; i < s->ni; i++) {
        OrtTypeInfo *ti; const OrtTensorTypeAndShapeInfo *t; ONNXTensorElementDataType ty; size_t r;
        ok(O->SessionGetInputName(s->s, i, AL, &s->in[i])); ok(O->SessionGetInputTypeInfo(s->s, i, &ti)); ok(O->CastTypeInfoToTensorInfo(ti, &t)); ok(O->GetTensorElementType(t, &ty)); ok(O->GetDimensionsCount(t, &r));
        s->type[i] = ty; s->rank[i] = (int)r; O->ReleaseTypeInfo(ti);
    }
    for (size_t i = 0; i < s->no; i++) ok(O->SessionGetOutputName(s->s, i, AL, &s->out[i]));
    return s;
}
static void drop(Sess *s) {
    if (!s) return;
    for (size_t i = 0; i < s->ni; i++) (void)O->AllocatorFree(AL, s->in[i]);
    for (size_t i = 0; i < s->no; i++) (void)O->AllocatorFree(AL, s->out[i]);
    O->ReleaseSession(s->s); free(s);
}
static int run(Sess *s, const Feed *f, int nf, OrtValue **out, int soft) {  // only the inputs this model declares are sent, each cast to the type and rank it asks for. soft: a failure returns 0
    OrtValue *in[32]; int made[32];
    for (size_t i = 0; i < s->ni; i++) {
        const Feed *g = 0; for (int k = nf - 1; k >= 0 && !g; k--) if (!strcmp(f[k].name, s->in[i])) g = &f[k];
        if (!g) python("a model wants '%s', which bin/sing does not know", s->in[i]);
        if (!(made[i] = !g->v)) { in[i] = g->v; continue; }
        int64_t cnt = 1, one[8] = {1, 1, 1, 1, 1, 1, 1, 1}; for (int k = 0; k < g->rank; k++) cnt *= g->dim[k];
        int ty = s->type[i], sz = ty == ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL ? 1 : ty == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || ty == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32 ? 4 : 8; void *b = get(cnt * sz + 8);
        for (int64_t k = 0; k < cnt; k++) {
            double x = g->d[k];
            if (ty == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) ((float *)b)[k] = (float)x; else if (ty == ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL) ((uc *)b)[k] = x != 0;
            else if (ty == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64) ((int64_t *)b)[k] = (int64_t)x; else if (ty == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32) ((int32_t *)b)[k] = (int32_t)x;
            else if (ty == ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE) ((double *)b)[k] = x; else python("a model input of a type bin/sing does not fill");
        }
        int flat = cnt == 1 && (g->rank == 0 || s->rank[i] < g->rank);
        ok(O->CreateTensorWithDataAsOrtValue(MI, b, cnt * sz, flat ? one : g->dim, flat ? s->rank[i] : g->rank, ty, &in[i]));
    }
    for (size_t i = 0; i < s->no; i++) out[i] = 0;
    OrtStatus *e = O->Run(s->s, 0, (const char *const *)s->in, (const OrtValue *const *)in, s->ni, (const char *const *)s->out, s->no, out);
    for (size_t i = 0; i < s->ni; i++) if (made[i]) O->ReleaseValue(in[i]);
    if (e && soft) { O->ReleaseStatus(e); return 0; }
    ok(e); return 1;
}
static void release(OrtValue **v, size_t n) { for (size_t i = 0; i < n; i++) if (v[i]) O->ReleaseValue(v[i]); }
static float *floats(Sess *s, OrtValue **out, const char *name, int64_t *n) {  // a float output by name (the first output when name is 0), or 0
    for (size_t i = 0; i < s->no; i++) if (!name || !strcmp(s->out[i], name)) {
        OrtTensorTypeAndShapeInfo *t; ONNXTensorElementDataType ty; size_t c; void *d;
        ok(O->GetTensorTypeAndShape(out[i], &t)); ok(O->GetTensorElementType(t, &ty)); ok(O->GetTensorShapeElementCount(t, &c)); O->ReleaseTensorTypeAndShapeInfo(t);
        if (ty != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) python("a model output that is not float"); ok(O->GetTensorMutableData(out[i], &d)); *n = c; return d;
    }
    return 0;
}

// ---------------------------------------------------------------- voices
#define NSYM 42
static const char *SYM[NSYM] = {"SP", "AP", "AX", "IY", "IH", "EH", "AE", "AA", "AO", "UH", "UW", "AH", "ER", "EY", "AY", "OW", "AW", "OY", "P", "B", "T", "D", "K", "G", "CH", "JH",
                                "F", "V", "TH", "DH", "S", "Z", "SH", "ZH", "HH", "M", "N", "NG", "L", "R", "W", "Y"};  // silence, breath, the weak 'uh', 15 vowels, 8 stops, 8 hisses, h, 3 nasals, 4 glides
enum { SP, AP, AX, AH = 11, P_ = 18, T_ = 20, K_ = 22, S_ = 30, HH = 34, M_ = 35, N_ = 36, L_ = 38, R_ = 39, W_ = 40, Y_ = 41 };
static const char *CN[NC] = {"gender", "breath", "tension", "energy", "voicing", "speed", "keep", "expr", "tune", "vib", "air", "steps", "depth", "key", "cfg", "push", "tight", "draft", "life", "rate", "near"};
static const double CD[NC] = {0, 0, 0, 0, 0, 1, .5, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 5.4, 0};
enum { GENDER, BREATH, TENSION, ENERGY, VOICING, SPEED, KEEPS, EXPR, TUNE, VIB, AIR, STEPS, DEPTH, KEY, CFG, PUSH, TIGHT, DRAFT, LIFE, RATE, NEAR };
static const char *VAR[4] = {"energy", "breathiness", "voicing", "tension"};
typedef struct { double v[NC]; char has[NC], pitch[64], body[48], hasp, hasb, vowel; } Ctl;  // the controls of tools/neural.py's docstring; has: which were said; vowel: tune was given by its name
typedef struct { int on, lang, tok[NSYM], nspk, loaded, loadedl; char dir[400], ling[200], model[200], spk[24][64], emb[24][500]; Sess *sl, *sm; Model m, ml; } Stage;
typedef struct Voice {
    char name[64], lend[64], col[24][64], melbase[8], vdir[500], vmodel[200], vbase[8]; double hop, lim, lo, hi, fmin, fmax, depth, used; int span, ncol, predict[4], use[4], vsr, nfile, vnoisy, vloaded, nogpu, job;
    Stage st[4]; Sess *sv; Model mv; char (*file)[520]; long long *fsize, *ftime; u64 mark; struct Voice *next;
} Voice;
typedef struct { char name[64]; double w; } Mix;
static Voice *VOICES;
static int JOBNO;
static int sym(const char *s) { for (int i = 0; i < NSYM; i++) if (!strcmp(SYM[i], s)) return i; return -1; }
static int vowel(int s) { return s >= 3 && s <= 17; }
static int kind(int s) { return s >= 18 && s <= 25 ? 1 : s >= 26 && s <= 33 ? 2 : 0; }  // 1 a stop, 2 a hiss
static double real(int s) { return s < 18 ? 0 : s <= 25 ? ((s - 18) % 2 ? .058 : .081) : s <= 34 ? .104 : .093; }  // seconds a real singer keeps each consonant beside a short vowel (REAL in neural.py)
static u64 fnv(u64 h, const void *p, size_t n) { const uc *c = p; for (size_t i = 0; i < n; i++) h = (h ^ c[i]) * 0x100000001b3ULL; return h; }
static void unload(Voice *v) {
    for (int k = 0; k < 4; k++) { drop(v->st[k].sl); drop(v->st[k].sm); free(v->st[k].m.b.b); free(v->st[k].ml.b.b); }
    drop(v->sv); free(v->mv.b.b); free(v->file); free(v->fsize); free(v->ftime);
    for (Voice **p = &VOICES; *p; p = &(*p)->next) if (*p == v) { *p = v->next; break; }
    free(v);
}
static int installed(const char *nm) {  // 1: a voice bin/sing can sing. 0: no such voice here
    char f[1300]; struct stat s; if (!*nm || strchr(nm, '.') || strchr(nm, '/')) return 0;
    snprintf(f, sizeof f, "%s/voices/%s/sing.txt", SVS, nm); if (!stat(f, &s)) return 1;
    snprintf(f, sizeof f, "%s/voices/%s", SVS, nm); if (!stat(f, &s)) python("the voice %s has no sing.txt yet", nm);
    return 0;
}
static Voice *voice(const char *nm) {
    Voice *v; char f[1600];
    for (v = VOICES; v; v = v->next) if (!strcmp(v->name, nm)) break;
    if (!v) {
        if (!installed(nm)) python("'%s' is not a voice in models/svs/voices", nm);
        snprintf(f, sizeof f, "%s/voices/%s/sing.txt", SVS, nm); char *t = slurp(f, 0); if (!t) python("cannot read %s", f);
        v = calloc(1, sizeof *v); snprintf(v->name, sizeof v->name, "%s", nm); v->mark = fnv(1469598103934665603ULL, t, strlen(t)); int cap = 0, good = 0;
        for (char *l = t; *l;) {
            char *e = strchr(l, '\n'), *F[90]; int nf = 0; if (e) *e = 0;
            for (char *p = l; p && nf < 90;) { F[nf++] = p; p = strchr(p, '\t'); if (p) *p++ = 0; }
            int k = nf > 1 ? !strcmp(F[1], "dur") ? 0 : !strcmp(F[1], "pitch") ? 1 : !strcmp(F[1], "variance") ? 2 : !strcmp(F[1], "acoustic") ? 3 : -1 : -1; Stage *s = k >= 0 ? &v->st[k] : 0;
            if (!strcmp(F[0], "sing")) good = nf > 1 && atoi(F[1]) == 1;
            else if (!strcmp(F[0], "hop") && nf > 1) v->hop = strtod(F[1], 0);
            else if (!strcmp(F[0], "lim") && nf > 1) v->lim = strtod(F[1], 0);
            else if (!strcmp(F[0], "lend") && nf > 1) snprintf(v->lend, sizeof v->lend, "%s", F[1]);
            else if (!strcmp(F[0], "span") && nf > 2) { v->span = 1; v->lo = strtod(F[1], 0); v->hi = strtod(F[2], 0); }
            else if (!strcmp(F[0], "colours")) { for (int i = 1; i < nf && v->ncol < 24; i++) snprintf(v->col[v->ncol++], 64, "%s", F[i]); }
            else if (!strcmp(F[0], "stage") && s && nf > 5) { s->on = 1; snprintf(s->dir, sizeof s->dir, "%s", F[2]); snprintf(s->ling, sizeof s->ling, "%s", F[3]); snprintf(s->model, sizeof s->model, "%s", F[4]); s->lang = atoi(F[5]); }
            else if (!strcmp(F[0], "tok") && s) { for (int i = 2; i < nf; i++) { char *q = strchr(F[i], '='); if (q) { *q = 0; int a = sym(F[i]); if (a >= 0) s->tok[a] = atoi(q + 1); } } }
            else if (!strcmp(F[0], "spk") && s) { for (int i = 2; i < nf && s->nspk < 24; i++) { char *q = strchr(F[i], '='); if (q) { *q = 0; snprintf(s->spk[s->nspk], 64, "%s", F[i]); snprintf(s->emb[s->nspk++], 500, "%s", q + 1); } } }
            else if (!strcmp(F[0], "predict") || !strcmp(F[0], "use")) { for (int i = 1; i < nf; i++) for (int q = 0; q < 4; q++) if (!strcmp(F[i], VAR[q])) (F[0][0] == 'p' ? v->predict : v->use)[q] = 1; }
            else if (!strcmp(F[0], "mel") && nf > 4) { snprintf(v->melbase, 8, "%s", F[1]); v->fmin = strtod(F[2], 0); v->fmax = strtod(F[3], 0); v->depth = strtod(F[4], 0); }
            else if (!strcmp(F[0], "vocoder") && nf > 4) { snprintf(v->vdir, sizeof v->vdir, "%s", F[1]); snprintf(v->vmodel, sizeof v->vmodel, "%s", F[2]); snprintf(v->vbase, 8, "%s", F[3]); v->vsr = atoi(F[4]); }
            else if (!strcmp(F[0], "file") && nf > 3) {
                if (v->nfile >= cap) { cap = cap * 2 + 64; v->file = realloc(v->file, cap * sizeof *v->file); v->fsize = realloc(v->fsize, cap * sizeof *v->fsize); v->ftime = realloc(v->ftime, cap * sizeof *v->ftime); }
                snprintf(v->file[v->nfile], 520, "%s", F[1]); v->fsize[v->nfile] = atoll(F[2]); v->ftime[v->nfile++] = atoll(F[3]);
            }
            l = e ? e + 1 : l + strlen(l);
        }
        free(t); v->next = VOICES; VOICES = v;
        if (!good || !v->st[3].on || !v->hop || v->vsr != SR) { unload(v); python("the voice %s is set up in a way bin/sing does not sing", nm); }
    }
    if (v->job != JOBNO) {  // once a job: are the files this voice was read from still the ones on the disk?
        for (int i = 0; i < v->nfile; i++) { long long z, t; snprintf(f, sizeof f, "%s/%s", SVS, v->file[i]); t = mtime(f, &z); if (z != v->fsize[i] || (z >= 0 && t != v->ftime[i])) { unload(v); python("the files of the voice %s have changed", nm); } }
        v->job = JOBNO;
    }
    v->used = now(); return v;
}
static Sess *stage(Stage *s, int own, long long sd) {  // a stage's text encoder (own 0) or its own model (own 1). A model that draws random numbers is loaded anew for every phrase with the phrase's seed written into it, so the same phrase comes out the same every time; the others stay loaded
    Model *m = own ? &s->m : &s->ml; Sess **keep = own ? &s->sm : &s->sl; int *seen = own ? &s->loaded : &s->loadedl; char f[1600]; snprintf(f, sizeof f, "%s/%s/%s", SVS, s->dir, own ? s->model : s->ling);
    if (*keep) return *keep;
    if (!*seen) { load(m, f); *seen = 1; if (!m->noisy) { free(m->b.b); m->b.b = 0; } }
    if (!m->noisy) return *keep = session(f, 0, 0);
    seed(m, sd); return session(0, m, 0);
}
static void rest(Stage *s, Sess *x) { if (x && x != s->sl && x != s->sm) drop(x); }  // a model loaded for one phrase leaves once the phrase is sung
static double *embed(Stage *s, const Mix *mix, int nmix, int n, int *E) {  // the singer's colour for n frames: one of the voice's colours or a blend (float arithmetic, as numpy does it)
    float *acc = 0; double tot = 0; int e = 0; if (!s->nspk) return 0;
    for (int q = 0; q < (nmix ? nmix : 1); q++) {
        const char *want = nmix ? mix[q].name : s->spk[0]; float w = nmix ? (float)mix[q].w : 1; int k = -1; size_t z; char f[1600];
        for (int i = 0; i < s->nspk && k < 0; i++) if (!strcmp(s->spk[i], want)) k = i;
        for (int i = 0; i < s->nspk && k < 0; i++) if (strcasestr(s->spk[i], want)) k = i;
        if (k < 0) k = 0;
        snprintf(f, sizeof f, "%s/%s", SVS, s->emb[k]); float *v = (float *)slurp(f, &z); if (!v) die("cannot read %s", f);
        if (!acc) { e = (int)(z / 4); acc = get(e * sizeof *acc); }
        for (int i = 0; i < e && i < (int)(z / 4); i++) acc[i] = acc[i] + w * v[i];
        free(v); tot += nmix ? mix[q].w : 1;
    }
    double *out = get((size_t)n * e * sizeof *out); for (int i = 0; i < e; i++) { float x = acc[i] / (float)tot; for (int t = 0; t < n; t++) out[(size_t)t * e + i] = x; }
    *E = e; return out;
}

// ---------------------------------------------------------------- words and scores (tools/phones.py, tools/vocal.py)
typedef struct { int on[5], non, v, co[7], nco, nn; double t, d, m[10], nd[10], vel; char word[64], stress; } Syl;  // one syllable: sounds before the vowel, the vowel, sounds after; start and length in seconds; its notes
typedef struct { double at; Syl *s; int n; char *text; Ctl own; } Line;
typedef struct { char body[48]; double seed, gain, pan, late, harm, oct, loose; } Take;
typedef struct { char name[80]; Line *l; int nl; Take *t; int nt; } Sound;
typedef struct { char name[48], like[48]; double mouth, breath, open; } Body;
typedef struct { char body[48], voice[200]; Ctl c; } Who;
typedef struct { double bpm; char key[64]; Sound *s; int ns, nown, nwho; Body own[24]; Who who[48]; } Score;
static const Body BODIES[7] = {{"ana", "", 1.17, .45, .66}, {"leo", "", 1.0, .25, .56}, {"nox", "", .92, .2, .5}, {"wisp", "", 1.2, .9, .78}, {"belt", "", 1.12, .12, .46}, {"mae", "", 1.17, .3, .58}, {"sol", "", 1.0, .3, .58}};
static char *DICT;
static size_t NDICT;
static double num(const char *s) { char *e; double v = strtod(s, &e); if (e == s || *e) die("'%s' is not a number", s); return v; }
static const char *lookup(const char *w) {  // how a word is said: the sounds after it on its line of words.txt
    size_t lo = 0, hi, L = strlen(w); char f[1100];
    if (!DICT) { snprintf(f, sizeof f, "%s/words.txt", SVS); DICT = slurp(f, &NDICT); if (!DICT) python("models/svs/words.txt is not written yet"); }
    for (hi = NDICT; lo < hi;) {
        size_t m = (lo + hi) / 2; while (m > lo && DICT[m - 1] != '\n') m--;
        const char *l = DICT + m, *sp = strchr(l, ' '), *e = strchr(l, '\n'); size_t n = sp - l; int c = strncmp(w, l, n < L ? n : L); if (!c) c = (L > n) - (L < n);
        if (!c) return sp + 1;
        if (c < 0) hi = m; else lo = e ? (size_t)(e - DICT) + 1 : NDICT;
    }
    return 0;
}
static int say(const char *word, int *p, char *st) {  // a word as speech sounds, with the stress mark of each vowel. {D R IY M} spells them directly
    char b[200], *q = b; int n = 0; const char *src;
    if (word[0] == '{') { snprintf(b, sizeof b, "%s", word); for (char *c = b; *c; c++) *c = *c == '{' || *c == '}' ? ' ' : (*c >= 'a' && *c <= 'z') ? *c - 32 : *c; src = b; }
    else {
        for (const char *c = word; *c && q < b + 190; c++) { char x = *c >= 'A' && *c <= 'Z' ? *c + 32 : *c; if ((x >= 'a' && x <= 'z') || x == '\'') *q++ = x; }
        *q = 0; src = *b ? lookup(b) : 0; if (!src) die("I don't know how to say '%s'. Spell its sounds, like {D R IY M}. Sounds: IY IH EH AE AA AO UH UW AH ER EY AY OW AW OY P B T D K G CH JH F V TH DH S Z SH ZH HH M N NG L R W Y", word);
    }
    while (*src && *src != '\n') {
        char t[16]; int k = 0; while (*src == ' ' || *src == '\t') src++;
        while (*src && *src != ' ' && *src != '\n' && *src != '\t' && k < 15) t[k++] = *src++;
        if (!k) break;
        t[k] = 0; char d = '1'; if (word[0] != '{' && t[k - 1] >= '0' && t[k - 1] <= '9') { d = t[k - 1]; t[k - 1] = 0; }
        int s = sym(t); if (s >= 3 && n >= 48) python("a word of more than 48 sounds");
        if (s < 3) die("'%s' is not a speech sound. Sounds: IY IH EH AE AA AO UH UW AH ER EY AY OW AW OY P B T D K G CH JH F V TH DH S Z SH ZH HH M N NG L R W Y", t);
        st[n] = d; p[n++] = s;
    }
    return n;
}
static int midi(const char *n) {
    static const int sem[7] = {9, 11, 0, 2, 4, 5, 7}; int a = n[0] >= 'A' && n[0] <= 'G', k = a && (n[1] == '#' || n[1] == 'b') ? 2 : 1;
    if (!a || n[k] < '0' || n[k] > '9' || n[k + 1]) die("a note is like C4, not '%s'", n);
    return sem[n[0] - 'A'] + (k == 2 ? n[1] == '#' ? 1 : -1 : 0) + 12 * (n[k] - '0') + 12;
}
static double degree(double m, int steps, const char *key) {  // a note moved up or down the key by scale steps: how a harmony is sung
    static const int sem[7] = {9, 11, 0, 2, 4, 5, 7}, maj[7] = {0, 2, 4, 5, 7, 9, 11}, min[7] = {0, 2, 3, 5, 7, 8, 10}; int ok[7], notes[77], best = 0;
    if (key[0] < 'A' || key[0] > 'G') die("a key is like A minor, not '%s'", key);
    const char *q = key + 1; int r = sem[key[0] - 'A']; if (*q == '#') { r++; q++; } else if (*q == 'b') { r--; q++; }
    while (*q == ' ' || *q == '\t') q++;
    int major = !strncasecmp(q, "maj", 3);
    for (int i = 0; i < 7; i++) ok[i] = ((r + (major ? maj : min)[i]) % 12 + 12) % 12;
    for (int i = 1; i < 7; i++) for (int j = i; j > 0 && ok[j] < ok[j - 1]; j--) { int t = ok[j]; ok[j] = ok[j - 1]; ok[j - 1] = t; }
    for (int o = 0; o < 11; o++) for (int i = 0; i < 7; i++) notes[o * 7 + i] = o * 12 + ok[i];
    for (int i = 1; i < 77; i++) if (fabs(notes[i] - m) < fabs(notes[best] - m)) best = i;
    if (best + steps < 0 || best + steps >= 77) die("a harmony that far leaves the keyboard");
    return m + notes[best + steps] - notes[best];
}
static int phrase(char *text, double bpm, Syl **out) {  // word:NOTE:BEATS. Syllables are split with /, notes inside one syllable with ~. _:BEATS rests. ! is louder, ? softer
    Syl *S = get((strlen(text) / 2 + 2) * sizeof *S); int n = 0; double t = 0, b = 60 / bpm; char *sv;
    for (char *tok = strtok_r(text, " \t", &sv); tok; tok = strtok_r(0, " \t", &sv)) {
        char whole[300]; snprintf(whole, sizeof whole, "%s", tok);
        char *rest = strchr(tok, ':'), *w = tok; if (rest) *rest++ = 0; else rest = "";
        if (w[0] == '{') for (char *c = w; *c; c++) if (*c == '_') *c = ' ';
        if (!strcmp(w, "_")) { t += num(rest) * b; continue; }
        char *beats = strchr(rest, ':'), *notes = rest; if (beats) *beats++ = 0; else beats = "";
        size_t L = strlen(w); double vel = L && w[L - 1] == '!' ? 1.25 : L && w[L - 1] == '?' ? .75 : 1.; while (L && (w[L - 1] == '!' || w[L - 1] == '?')) w[--L] = 0;
        if (!*notes || !*beats) die("write it as word:NOTE:BEATS, not '%s'", whole);
        int p[48], np, v[24], nv = 0, cut[25]; char st[48]; np = say(w, p, st);
        for (int i = 0; i < np; i++) if (vowel(p[i])) { if (nv >= 24) python("a word of more than 24 syllables"); v[nv++] = i; }
        if (!nv) { char all[300] = ""; for (int i = 0; i < np; i++) snprintf(all + strlen(all), sizeof all - strlen(all), "%s%s", i ? " " : "", SYM[p[i]]); die("no vowel in %s", all); }
        cut[0] = 0;
        for (int a = 0; a + 1 < nv; a++) {  // consonants go to the next vowel when they can start a syllable in English
            const int *c = p + v[a] + 1; int len = v[a + 1] - v[a] - 1, k = len < 1 ? len : 1;
            if (len >= 2 && (((c[len - 1] == R_ || c[len - 1] == L_ || c[len - 1] == W_ || c[len - 1] == Y_) && kind(c[len - 2])) || (c[len - 2] == S_ && (c[len - 1] == P_ || c[len - 1] == T_ || c[len - 1] == K_ || c[len - 1] == M_ || c[len - 1] == N_ || c[len - 1] == L_ || c[len - 1] == W_)))) k = 2;
            if (len >= 3 && k == 2 && c[len - 3] == S_ && kind(c[len - 2]) == 1) k = 3;
            cut[a + 1] = v[a + 1] - k;
        }
        cut[nv] = np;
        char sy[500] = ""; for (int i = 0; i < nv; i++) for (int k = cut[i]; k < cut[i + 1]; k++) snprintf(sy + strlen(sy), sizeof sy - strlen(sy), "%s%s", k > cut[i] ? " " : i ? " | " : "", SYM[p[k]]);
        char *ns, *bs, *nn = strtok_r(notes, "/", &ns), *bb = strtok_r(beats, "/", &bs);
        for (int i = 0; i < nv; i++, nn = strtok_r(0, "/", &ns), bb = strtok_r(0, "/", &bs)) {
            if (!nn || !bb) die("'%s' has %d syllables (%s): give it %d notes and lengths separated by /", w, nv, sy, nv);
            Syl *y = &S[n++]; memset(y, 0, sizeof *y); y->v = p[v[i]]; y->stress = st[v[i]]; y->t = t; y->vel = vel; snprintf(y->word, sizeof y->word, "%s", w);
            if (v[i] - cut[i] > 5 || cut[i + 1] - v[i] - 1 > 7) python("a syllable with more consonants than this program keeps");
            for (int k = cut[i]; k < v[i]; k++) y->on[y->non++] = p[k];
            for (int k = v[i] + 1; k < cut[i + 1]; k++) y->co[y->nco++] = p[k];
            char *s1, *s2, *a = strtok_r(nn, "~", &s1), *d = strtok_r(bb, "~", &s2);
            for (; a || d; a = strtok_r(0, "~", &s1), d = strtok_r(0, "~", &s2)) { if (!a || !d || y->nn >= 10) die("'%s': as many lengths as notes", whole); y->m[y->nn] = midi(a); y->nd[y->nn] = num(d) * b; y->d += y->nd[y->nn++]; }
            t += y->d;
        }
        if (nn || bb) die("'%s' has %d syllables (%s): give it %d notes and lengths separated by /", w, nv, sy, nv);
    }
    if (!n) die("the line has no words");
    *out = S; return n;
}
static void defaults(Ctl *c) { memset(c, 0, sizeof *c); memcpy(c->v, CD, sizeof CD); strcpy(c->pitch, "model"); }
static int setctl(Ctl *c, const char *k, const char *v) {  // one key=value. 0: not a control
    if (!strcmp(k, "pitch")) { snprintf(c->pitch, sizeof c->pitch, "%s", v); c->hasp = 1; return 1; }
    if (!strcmp(k, "body")) { snprintf(c->body, sizeof c->body, "%s", v); c->hasb = 1; return 1; }
    if (!strcmp(k, "lang")) { if (strcmp(v, "en")) python("a line in another language than English (lang=%s): tools/neural.py sings those, with the voice's own sounds of that language", v); return 1; }  // the words' language. English is what this program sings; any other is handed back whole (status 3), on a line or on the command
    if (!strcmp(k, "accent")) { python("a line with an accent (accent=%s): tools/neural.py sings those, with other sounds for the same words (tools/phones.py)", v); return 1; }  // an accent on a line or on the command: handed back whole (status 3), as another language is
    if (!strcmp(k, "tune")) { c->vowel = !strcmp(v, "vowel"); c->v[TUNE] = c->vowel ? 1 : num(v); c->has[TUNE] = 1; return 1; }
    for (int i = 0; i < NC; i++) if (!strcmp(k, CN[i])) { c->v[i] = num(v); c->has[i] = 1; return 1; }
    return 0;
}
static void settle(Ctl *c) { if (c->vowel) { c->vowel = 0; c->v[TUNE] = 0; if (!c->v[NEAR]) c->v[NEAR] = 35; } }  // tune=vowel is short for tune=0 near=35 (or the near that was given)
static void over(Ctl *a, const Ctl *b) {  // what b says is laid over a
    for (int i = 0; i < NC; i++) if (b->has[i]) { a->v[i] = b->v[i]; a->has[i] = 1; if (i == TUNE) a->vowel = b->vowel; }
    if (b->hasp) { strcpy(a->pitch, b->pitch); a->hasp = 1; }
    if (b->hasb) { strcpy(a->body, b->body); a->hasb = 1; }
}
static void pairs(Ctl *c, char *s) { char *sv; for (char *a = strtok_r(s, " \t\r\n", &sv); a; a = strtok_r(0, " \t\r\n", &sv)) { char *q = strchr(a, '='); if (!q || strchr(q + 1, '=')) die("'%s' is not key=value", a); *q = 0; if (!setctl(c, a, q + 1)) python("a control bin/sing does not know: %s", a); } }
static int neural(char *q, Who *o) {  // `# neural BODY = VOICE key=value ...`: which voice sings a body, and its controls. 0: some other comment
    while (*q == ' ' || *q == '\t') q++;
    if (strncmp(q, "neural", 6) || (q[6] != ' ' && q[6] != '\t')) return 0;
    char *b = q + 6, *r, *v = 0, *be = 0; while (*b == ' ' || *b == '\t') b++;
    for (r = b; *r && *r != ' ' && *r != '\t'; r++);
    char *s = r; while (*s == ' ' || *s == '\t') s++;
    if (r > b && *s == '=') { s++; while (*s == ' ' || *s == '\t') s++; if (*s) { be = r; v = s; } }
    for (char *c = r - 1; c > b && !v; c--) if (*c == '=') { s = c + 1; if (s == r) while (*s == ' ' || *s == '\t') s++; if (*s) { be = c; v = s; } }
    if (!v) return 0;
    for (r = v; *r && *r != ' ' && *r != '\t'; r++);
    memset(o, 0, sizeof *o); snprintf(o->body, sizeof o->body, "%.*s", (int)(be - b), b); snprintf(o->voice, sizeof o->voice, "%.*s", (int)(r - v), v); pairs(&o->c, r); return 1;
}
static void readscore(const char *path, Score *S) {
    char *t = slurp(path, 0), *l = t; if (!t) die("cannot read the score %s", path);
    memset(S, 0, sizeof *S); S->bpm = 120; strcpy(S->key, "A minor"); Sound *cur = 0; int cs = 0;
    for (int no = 1; l && *l; no++) {
        char *e = strchr(l, '\n'), raw[4000], *w[400], *sv; int nw = 0; if (e) *e = 0;
        snprintf(AT, sizeof AT, "%s line %d: ", path, no); snprintf(raw, sizeof raw, "%s", l);
        char *p = l; while (*p == ' ' || *p == '\t') p++;
        if (*p == '#' && S->nwho < 48 && neural(p + 1, &S->who[S->nwho])) { S->nwho++; l = e ? e + 1 : 0; continue; }
        for (char *c = l; *c; c++) if (*c == '#' && (c == l || c[-1] == ' ' || c[-1] == '\t')) { *c = 0; break; }
        for (char *a = strtok_r(l, " \t\r", &sv); a && nw < 400; a = strtok_r(0, " \t\r", &sv)) w[nw++] = a;
        l = e ? e + 1 : 0; if (!nw) continue;
        if (!strcmp(w[0], "bpm")) { if (nw < 2) die("%sbpm needs a number", AT); S->bpm = num(w[1]); }
        else if (!strcmp(w[0], "key")) { S->key[0] = 0; for (int i = 1; i < nw; i++) snprintf(S->key + strlen(S->key), sizeof S->key - strlen(S->key), "%s%s", i > 1 ? " " : "", w[i]); }
        else if (!strcmp(w[0], "body")) {
            if (nw < 2 || S->nown >= 24) die("body NAME key=value ...");
            Body o = {"", "", 1.0, .25, .58}, *B = &S->own[S->nown]; char *like = "";
            for (int i = 2; i < nw; i++) if (!strncmp(w[i], "like=", 5)) like = w[i] + 5;
            for (int i = 0; i < 7; i++) if (!strcmp(BODIES[i].name, like)) o = BODIES[i];
            for (int i = 0; i < S->nown; i++) if (!strcmp(S->own[i].name, like)) o = S->own[i];
            for (int i = 2; i < nw; i++) { char *q = strchr(w[i], '='); if (!q) die("'%s' is not key=value", w[i]); *q = 0; if (!strcmp(w[i], "like")) continue; double x = num(q + 1); if (!strcmp(w[i], "mouth")) o.mouth = x; else if (!strcmp(w[i], "breath")) o.breath = x; else if (!strcmp(w[i], "open")) o.open = x; }
            snprintf(o.name, sizeof o.name, "%s", w[1]); snprintf(o.like, sizeof o.like, "%s", like); *B = o; S->nown++;
        }
        else if (!strcmp(w[0], "sound")) {
            if (nw < 2) die("sound NAME");
            if (S->ns >= cs) { cs = cs * 2 + 16; Sound *x = get(cs * sizeof *x); if (S->ns) memcpy(x, S->s, S->ns * sizeof *x); S->s = x; }
            cur = &S->s[S->ns++]; memset(cur, 0, sizeof *cur); snprintf(cur->name, sizeof cur->name, "%s", w[1]); cur->l = get(600 * sizeof(Line)); cur->t = get(64 * sizeof(Take));
        }
        else if (!cur) die("start with: sound NAME");
        else if (!strcmp(w[0], "take")) {
            if (cur->nt >= 64) die("too many takes");
            Take *k = &cur->t[cur->nt++]; *k = (Take){"ana", 1, 0, 0, 0, 0, 0, 12};
            for (int i = 1; i < nw; i++) {
                char *q = strchr(w[i], '='); if (!q) die("'%s' is not key=value", w[i]); *q++ = 0;
                if (!strcmp(w[i], "body")) snprintf(k->body, sizeof k->body, "%s", q);
                else { double *d = !strcmp(w[i], "seed") ? &k->seed : !strcmp(w[i], "gain") ? &k->gain : !strcmp(w[i], "pan") ? &k->pan : !strcmp(w[i], "late") ? &k->late : !strcmp(w[i], "harm") ? &k->harm : !strcmp(w[i], "oct") ? &k->oct : !strcmp(w[i], "loose") ? &k->loose : 0; if (!d) die("a take has: body, seed, gain, pan, late, harm, oct, loose"); *d = num(q); }
            }
        }
        else if (w[0][0] == '@') {
            if (cur->nl >= 600) die("too many lines in one sound");
            Line *L = &cur->l[cur->nl++]; char join[4000] = "", words[4000] = ""; memset(&L->own, 0, sizeof L->own);
            char *h = strchr(raw, '#');  // the line's own controls: every key=value after its #
            for (char *c = h ? h + 1 : 0; c && *c;) {
                char *q = strchr(c, '='); if (!q) break;
                char *a = q, *z = q + 1; while (a > c && (a[-1] == '_' || (a[-1] >= '0' && a[-1] <= '9') || (a[-1] >= 'a' && a[-1] <= 'z') || (a[-1] >= 'A' && a[-1] <= 'Z'))) a--;
                while (*z == '-' || *z == '.' || *z == '_' || (*z >= '0' && *z <= '9') || (*z >= 'a' && *z <= 'z') || (*z >= 'A' && *z <= 'Z')) z++;
                if (a < q && z > q + 1) { char k[64], v[200]; snprintf(k, sizeof k, "%.*s", (int)(q - a), a); snprintf(v, sizeof v, "%.*s", (int)(z - q - 1), q + 1); if (!setctl(&L->own, k, v)) python("a control bin/sing does not know: %s", k); c = z; } else c = q + 1;
            }
            for (int i = 1; i < nw; i++) {
                snprintf(join + strlen(join), sizeof join - strlen(join), "%s%s", i > 1 ? " " : "", w[i]);
                if (w[i][0] != '_') { char x[300]; snprintf(x, sizeof x, "%s", w[i]); char *c = strchr(x, ':'); if (c) *c = 0; char *a = x; while (*a == '!' || *a == '?') a++; size_t n = strlen(a); while (n && (a[n - 1] == '!' || a[n - 1] == '?')) a[--n] = 0; snprintf(words + strlen(words), sizeof words - strlen(words), "%s%s", *words ? " " : "", a); }
            }
            L->at = num(w[0] + 1) * 60 / S->bpm; L->n = phrase(join, S->bpm, &L->s); L->text = get(strlen(words) + 1); strcpy(L->text, words);
        }
        else die("a line starts with @BEAT, take, sound, body, bpm or key");
    }
    AT[0] = 0; free(t);
}
static void cast(const Score *S, const char *body, const Body *own, char *spec, Ctl *c) {  // the voice and controls for one of vocal.py's bodies: women's bodies get a woman's voice, men's a man's
    static const char *pref[2][2] = {{"tiger", "canary"}, {"azure", "leona"}}; Body V = {"", "", 1.0, .25, .58}; const char *nm = 0; (void)S;
    for (int i = 0; i < 7; i++) if (!strcmp(BODIES[i].name, body)) V = BODIES[i];
    if (own) V = *own;
    int female = V.mouth > 1.08;
    for (int k = 0; k < 4 && !nm; k++) { const char *v = pref[k < 2 ? female : !female][k % 2]; if (installed(v)) nm = v; }
    if (!nm) python("none of the usual voices is installed");
    strcpy(spec, nm); memset(c, 0, sizeof *c);
#define SET(k, x) (c->v[k] = (x), c->has[k] = 1)
    if (!strcmp(body, "ana") || !strcmp(body, "leo")) return;
    if (!strcmp(body, "nox")) SET(GENDER, .35);
    else if (!strcmp(body, "wisp")) { SET(BREATH, 5.); SET(TENSION, -.4); SET(ENERGY, -2.); }
    else if (!strcmp(body, "belt")) { SET(TENSION, .5); SET(ENERGY, 3.); }
    else { SET(BREATH, rint((V.breath - .3) * 8 * 10) / 10); SET(TENSION, rint((.58 - V.open) * 3 * 100) / 100); SET(GENDER, rint(((female ? 1.17 : 1.0) - V.mouth) * 100) / 100 * 3); }
}

// ---------------------------------------------------------------- one phrase (perform, alive, starts and moved of tools/neural.py, line for line)
typedef struct { double *pit, *loud, *tilt, *air, *w; int *i, *j, ns; } Live;
typedef struct { float *x; int n, N; double *pit, hop; } Sung;
typedef struct { int ph[14], n, rest; double a, m; } Grp;
static int frames(double t, double hop) { return (int)rint(t / hop); }
static double *slow(Rng *g, int n, double sd) {  // a slow random wander, as large as it is long
    double *u = get((n + 200) * sizeof *u); for (int i = 0; i < n + 200; i++) u[i] = normal(g);
    double *y = gauss(u, n + 200, sd) + 100, s = sdev(y, n) + 1e-9; for (int i = 0; i < n; i++) y[i] /= s;
    return y;
}
static Live alive(const double *pit0, int n, const double *nm, const int64_t *nd, const char *nr, int K, double hop, double life, double rate, long long sd) {
    // What a singer does inside a held note and a model leaves still: vibrato that starts small and deepens, loudness that swells and falls away, brightness that follows, air at the edges
    Live L = {get(n * 8), get(n * 8), get(n * 8), 0, get(K * 8), get(K * sizeof(int)), get(K * sizeof(int)), 0}; Rng g = seeded((u64)(sd * 9176 + 5)); double fr = 1 / hop, *air = get(n * 8), *beat = get(n * 8), *fast = get(n * 8); int a = 0;
    double *wav1 = slow(&g, n, .35 * fr), *wav2 = slow(&g, n, .12 * fr), *smooth = gauss(pit0, n, .085 * fr);
    for (int i = 0; i < n; i++) { L.pit[i] = pit0[i]; fast[i] = pit0[i] - smooth[i]; }
    for (int k = 0; k < K; k++) {
        int i = a, j = a + (int)nd[k], len = j - i, last = k + 1 >= K || nr[k + 1]; a = j; double T = nd[k] * hop;
        if (nr[k] || T < .5) continue;
        double w = life * clip((T - .35) / .65, 0, 1);
        for (int q = 0; q < len; q++) {
            double x = q / mx(1, len - 1), t = q * hop, gate = clip((t - .06) / .12, 0, 1), c = clip((x - .82) / .18, 0, 1);  // the first tenth of a second is left as the model sang it: that is where the ear hears the beat
            L.loud[i + q] += w * gate * (-1.5 * (1 - sin(M_PI / 2 * mn(1, x / .33))) - 1. * clip((x - .33) / .55, 0, 1) - (last ? 3. : 1.) * (c * c) + .7);
            air[i + q] += w * 2.5 * (clip(1 - t / .18, 0, 1) + clip(1 - (T - t) / .25, 0, 1) * (last ? 1 : .4));
        }
        L.i[L.ns] = i; L.j[L.ns] = j; L.w[L.ns++] = w;
        int c0 = i + (int)(.1 * fr), c1 = j - (int)(.04 * fr), m = c1 - c0, z = 0;
        if (m < (int)(.3 * fr)) continue;
        double *v = get(m * 8), *vb = get(m * 8), *nv = get(m * 8), *sel = get(m * 8); int ns = 0; memcpy(v, fast + c0, m * 8);
        for (int q = 1; q < m; q++) z += ((v[q] > 0) - (v[q] < 0)) != ((v[q - 1] > 0) - (v[q - 1] < 0));
        double zc = z / 2. / (m * hop);  // how fast the model's vibrato beats
        if (rate && zc > 4 && zc < 8 && fabs(zc - rate) > .15) {  // played slower: the same wobble, at a singer's speed
            double *u = get(m * 8); for (int q = 0; q < m; q++) { double x = q * (rate / zc); int i0 = (int)x; u[q] = x >= m - 1 ? v[m - 1] : fma(v[i0 + 1] - v[i0], x - i0, v[i0]); }  // numpy.interp, whose multiply and add are one fused step
            v = u;
        }
        double *vs = gauss(v, m, .12 * fr), thr = mn(.25, .4 * ((m - 1) * hop));
        for (int q = 0; q < m; q++) { vb[q] = v[q] - vs[q]; if (q * hop > thr) sel[ns++] = vb[q]; }
        double dep = sdev(sel, ns) * 141;  // cents each way once the note has settled
        if (dep < 8) { double cs = 0, u0 = 0 + 6.28 * uniform(&g); for (int q = 0; q < m; q++) { cs += 2 * M_PI * (rate ? rate : 5.4) * (1 + .05 * wav1[c0 + q]) * hop; vb[q] = vb[q] + (26 - dep) / 100 * sin(cs + u0) * (1 + .2 * wav2[c0 + q]); } }  // a note with no vibrato at all is given one, never quite regular
        else if (dep < 24) { double s = mn(2.5, 25 / dep); for (int q = 0; q < m; q++) vb[q] = vb[q] * s; }  // a faint one is brought up to a singer's
        else if (dep > 52) for (int q = 0; q < m; q++) vb[q] = vb[q] * 52 / dep;  // and a wobble is calmed
        for (int q = 0; q < m; q++) {
            double tt = q * hop, grow = (.3 + .7 * pow(clip((tt - .12) / .5, 0, 1), 1.5)) * (1 + .3 * tt / mx(T, .5)), edge = mn(1, (q < m - 1 - q ? q : m - 1 - q) / (.04 * fr));
            if (w < 1) grow = 1 + w * (grow - 1);
            L.pit[c0 + q] = smooth[c0 + q] + fast[c0 + q] * (1 - edge) + (vs[q] + vb[q] * grow) * edge;
        }
        double *sm = gauss(L.pit + c0, m, .085 * fr); for (int q = 0; q < m; q++) { nv[q] = L.pit[c0 + q] - sm[q]; sel[q] = fabs(nv[q]); }
        double p90 = pct(sel, m, 90); for (int q = 0; q < m; q++) beat[c0 + q] = clip(nv[q] / (p90 + 1e-6), -1.3, 1.3) * w;
    }
    double *loud = gauss(L.loud, n, .03 * fr), *mask = get(n * 8); for (int i = 0; i < n; i++) mask[i] = loud[i] != 0;
    double *held = gauss(mask, n, .05 * fr), *s3, *s4; L.tilt = get(n * 8);
    for (int i = 0; i < n; i++) { held[i] *= life; loud[i] = loud[i] + held[i] * (.9 * wav1[i] + .45 * wav2[i]) + .8 * beat[i]; }  // it wavers, and each swing of vibrato is a little louder at the top
    s3 = slow(&g, n, .25 * fr); s4 = slow(&g, n, .07 * fr);
    for (int i = 0; i < n; i++) L.tilt[i] = .3 * loud[i] + .55 * beat[i] + held[i] * (.75 * s3[i] + .4 * s4[i]);  // dB an octave above 700 Hz: louder is brighter, and the tone never sits still
    L.loud = loud; L.air = gauss(air, n, .03 * fr); return L;
}
#pragma float_control(push)
#pragma float_control(precise, off)
static void band(const float *x, int nf, const char *need, double *lv) {  // dB of the sound between 500 and 4000 Hz in each 15 ms window, every 2.5 ms (scipy's stft: 660 samples, Hann): where vowels are loud and m, n, l and most hiss are not
    static float cs[52][660], sn[52][660]; static int made;
    if (!made) for (int b = 0; b < 52; b++) for (int i = 0; i < 660; i++) { double w = (.5 - .5 * cos(2 * M_PI * i / 660)) / 330, a = 2 * M_PI * (b + 8) * i / 660; cs[b][i] = (float)(w * cos(a)); sn[b][i] = (float)(w * sin(a)); made = 1; }
    for (int k = 0; k < nf; k++) if (need[k]) {
        const float *s = x + k * 110; double p = 0;
        for (int b = 0; b < 52; b++) { float re = 0, im = 0; for (int i = 0; i < 660; i++) { re += s[i] * cs[b][i]; im += s[i] * sn[b][i]; } p += (double)re * re + (double)im * im; }
        lv[k] = 10 * log10(p + 1e-12);
    }
}
#pragma float_control(pop)
static void starts(const float *x, int n, const Syl *syl, int ns, double lead, double push, double *e, char *okv) {
    // Where each vowel really begins against where the score put it: ms late (+) or early (-); not ok where it cannot be told. A vowel has begun when the level comes within 6 dB of the level it holds
    int nf = n >= 660 ? (n - 660) / 110 + 1 : 0; double *lv = get((nf + 1) * 8), *hold = get((nf + 1) * 8); char *need = get(nf + 1);
#define TF(k) ((330 + 110. * (k)) / SR)
    for (int s = 0; s < ns; s++) { double T = syl[s].t + push + lead; for (int k = 0; k < nf; k++) if (TF(k) > T - .17 && TF(k) < T + .26) need[k] = 1; }
    band(x, nf, need, lv);
    for (int s = 0; s < ns; s++) {
        const Syl *y = &syl[s]; double T = y->t + push + lead, d = y->d; int o = y->non ? y->on[y->non - 1] : -1, nh = 0, k0 = -1, k1 = -1; okv[s] = 0; e[s] = 0;
        double th = o == L_ || o == R_ || o == W_ || o == Y_ || o == HH ? 3. : 6.;  // these are nearly vowels themselves: only the last few dB tell them apart
        for (int k = 0; k < nf; k++) { double t = TF(k); if (t > T + mn(.05, .3 * d) && t < T + mn(mx(d * .9, .06), .25)) hold[nh++] = lv[k]; if (t > T - .16 && t < T + .13) { if (k0 < 0) k0 = k; k1 = k + 1; } }
        if (nh < 3 || k1 - k0 < 8) continue;
        double lvl = median(hold, nh), *w = lv + k0; int len = k1 - k0, lo = 0, j = -1;
        for (int q = 1; q < (int)(len * .75); q++) if (w[q] < w[lo]) lo = q;  // the quietest moment before the vowel
        if (w[lo] > lvl - th - 4) continue;  // the voice never stopped: two vowels run together, nothing to time
        for (int q = lo; q < len && j < 0; q++) if (w[q] >= lvl - th) j = q;
        if (j <= 0) continue;
        double f = (lvl - th - w[j - 1]) / (w[j] - w[j - 1] + 1e-9), v = TF(k0 + j - 1) + f * (TF(k0 + j) - TF(k0 + j - 1)) - T;
        if (fabs(v) > .07) continue;
        e[s] = v * 1000; okv[s] = 1;
    }
}
static Syl *moved(const Syl *syl, int n, double off) {  // the phrase with every syllable's start moved by off seconds (the `push` control); a syllable that ran into the next one still does
    Syl *o = get(n * sizeof *o); double *t = get(n * 8);
    for (int i = 0; i < n; i++) { t[i] = syl[i].t + off; if (i && t[i] < t[i - 1] + .05) t[i] = t[i - 1] + .05; }
    for (int i = 0; i < n; i++) {
        const Syl *y = &syl[i]; double d = i + 1 < n && syl[i + 1].t - (y->t + y->d) <= .06 ? t[i + 1] - t[i] : i + 1 == n ? mx(.05, y->d + y->t - t[i]) : mx(.05, mn(y->d, t[i + 1] - t[i] - .06));
        o[i] = *y; o[i].nd[y->nn - 1] = mx(.02, y->nd[y->nn - 1] + d - y->d); o[i].t = t[i]; o[i].d = d;
    }
    return o;
}
static double fsum(const double *p, int m, int f32) {  // numpy's sum of a few numbers, in single precision where the numbers are
    float t[16]; if (!f32) return psum(p, m);
    for (int k = 0; k < m && k < 16; k++) t[k] = (float)p[k];
    return psumf(t, m < 16 ? m : 16);
}
static void level(const float *mel, int N, int nb, int ln, double *lv) {  // dB of each frame of a spectrogram as numpy computes it: in single precision where the voice counts in natural logarithms, in double where it counts in tens
    float *f = get(nb * sizeof *f); double *d = get(nb * sizeof *d);
    for (int i = 0; i < N; i++) {
        const float *m = mel + (size_t)i * nb;
        if (ln) { for (int k = 0; k < nb; k++) f[k] = expf(2 * m[k]); lv[i] = (double)(logf(psumf(f, nb) / (float)nb + 1e-9f) * 10) / log(10); }
        else { for (int k = 0; k < nb; k++) d[k] = exp((double)(2 * m[k]) * log(10)); lv[i] = log(psum(d, nb) / nb + 1e-9) * 10 / log(10); }
    }
}
static double arrives(const double *p, int n, double m, double hop) {
    // Where a note arrives, in semitones from its written pitch m (`arrives` in tools/neural.py, step for step). p: the pitch over the note's sung part, n frames: the syllable's vowel and the
    // l, m, n, ng, r, w, y straight after it. A long sung part (0.55 s or more): the middle value of its 25 to 90%. A shorter one: of the stretches of 58 ms that stay inside 30 cents, the one
    // nearest the written note (a slow slide in can rest on a shelf of its own on the way); when no stretch is that calm, the calmest
    if (n >= (int)(.55 / hop + .5)) { int c0 = (int)(n * .25), c1 = (int)(n * .9); if (c1 < c0 + 1) c1 = c0 + 1; return median(p + c0, c1 - c0) - m; }
    int w = (int)(.058 / hop + .5), bc = 2; double bk = 0, bo = 0; if (w < 3) w = 3; if (w > n) w = n;
    for (int q = 0; q + w <= n; q++) {
        double lo = p[q], hi = p[q]; for (int z = 1; z < w; z++) { if (p[q + z] < lo) lo = p[q + z]; if (p[q + z] > hi) hi = p[q + z]; }
        double r = hi - lo, o = median(p + q, w) - m, k = r < .30 ? fabs(o) : r; int c = !(r < .30);
        if (c < bc || (c == bc && k < bk)) { bc = c; bk = k; bo = o; }
    }
    return bo;
}
static void lender(Voice *b, Ctl *C) {  // a voice that ships no pitch model sings with another voice's pitch movement: the one its settings name, else the first usual voice installed
    static const char *usual[4] = {"tiger", "canary", "azure", "leona"};
    if (b->st[1].on || strcmp(C->pitch, "model")) return;
    for (int k = -1; k < 4; k++) { const char *c = k < 0 ? b->lend : usual[k]; if (*c && strcmp(c, "-") && strcmp(c, b->name) && installed(c) && voice(c)->st[1].on) { snprintf(C->pitch, sizeof C->pitch, "%s", c); return; } }
}
static void toks(const Stage *s, const int *names, int T, double **tk, double **lg) { *tk = get(T * 8); *lg = get(T * 8); for (int i = 0; i < T; i++) { (*tk)[i] = s->tok[names[i]]; (*lg)[i] = names[i] <= AP ? 0 : s->lang; } }
static void took(const char *what, double *t) { double n = now(); if (TIMES) fprintf(stderr, "    %-9s %.2f s\n", what, n - *t); *t = n; }
static void perform(const Syl *syl, int n, const char *spec, long long sd, double lead, double tail, const Ctl *ctl, int sketch, Sung *R) {
    // One singer, one phrase. The audio starts `lead` seconds before the first beat, so the breath and the first consonant fit. sketch: only the pitch is wanted (a voice lending its pitch to another)
    char nm[200]; snprintf(nm, sizeof nm, "%s", spec); char *col = strchr(nm, '/'), *sv; if (col) *col++ = 0;
    Voice *b = voice(nm); Mix mix[8]; int nmix = 0; Ctl C = *ctl; settle(&C); double hop = b->hop, shift = C.v[KEY], tm = now();
    for (char *c = col ? strtok_r(col, "+", &sv) : 0; c && nmix < 8; c = strtok_r(0, "+", &sv)) {
        char *w = strchr(c, ':'); int found = 0; if (w) *w++ = 0;
        for (int i = 0; i < b->ncol; i++) if (strcasestr(b->col[i], c)) found = 1;
        if (!found) { char all[1600] = ""; for (int i = 0; i < b->ncol; i++) snprintf(all + strlen(all), sizeof all - strlen(all), "%s%s", i ? ", " : "", b->col[i]); die("%s has no colour '%s'. Colours: %s", nm, c, all); }
        snprintf(mix[nmix].name, 64, "%s", c); mix[nmix++].w = w && *w ? num(w) : 1;
    }
    if (C.v[DRAFT] && !C.v[STEPS]) C.v[STEPS] = 6;  // a first listen: the three diffusion models take 6 steps instead of 20
    int steps = (int)(C.v[STEPS] ? C.v[STEPS] : 20), speedup = 1000 / steps > 1 ? 1000 / steps : 1;
    // ---- the sounds, in groups that each start on a vowel: the consonants that follow belong to it, up to the next vowel. The first group is silence (and a breath) and the first consonants
    Grp *G = get((2 * n + 3) * sizeof *G), *g; int ng = 0, T = 0; double t0 = -lead, end = syl[n - 1].t + syl[n - 1].d;
    for (int i = 0; i < n; i++) {
        const Syl *y = &syl[i], *p = i ? &syl[i - 1] : 0;
        if (!i || y->t - (p->t + p->d) > .06) {
            if (i) { g = &G[ng++]; g->ph[g->n++] = p->v; for (int k = 0; k < p->nco; k++) g->ph[g->n++] = p->co[k]; g->a = p->t; g->m = p->m[0]; t0 = p->t + p->d; }
            g = &G[ng++]; g->ph[g->n++] = SP; if (C.v[AIR] && y->t - t0 > .45) g->ph[g->n++] = AP;
            for (int k = 0; k < y->non; k++) g->ph[g->n++] = y->on[k];
            g->a = t0; g->m = y->m[0]; g->rest = 1;
        } else { g = &G[ng++]; g->ph[g->n++] = p->v; for (int k = 0; k < p->nco; k++) g->ph[g->n++] = p->co[k]; for (int k = 0; k < y->non; k++) g->ph[g->n++] = y->on[k]; g->a = p->t; g->m = p->m[0]; }
    }
    { const Syl *y = &syl[n - 1]; g = &G[ng++]; g->ph[g->n++] = y->v; for (int k = 0; k < y->nco; k++) g->ph[g->n++] = y->co[k]; g->a = y->t; g->m = y->m[0]; g = &G[ng++]; g->ph[g->n++] = SP; g->a = end; g->m = y->m[y->nn - 1]; g->rest = 1; }
    for (int q = 0, i = 0; q < ng; q++) if (!G[q].rest) { if (syl[i].v == AH && syl[i].stress == '0') G[q].ph[0] = AX; i++; }  // the unstressed 'uh' of 'a', 'the', 'tonight': singers keep it small, and the voices have a sound for it
    int *edge = get((ng + 1) * sizeof *edge); for (int q = 0; q < ng; q++) { edge[q] = frames(G[q].a + lead, hop); T += G[q].n; }
    edge[ng] = frames(end + tail + lead, hop);
    for (int k = 1; k <= ng; k++) if (edge[k] < edge[k - 1] + G[k - 1].n) edge[k] = edge[k - 1] + G[k - 1].n;  // every sound gets at least a frame
    int N = edge[ng], *names = get(T * sizeof *names), E = 0, nf; double *gm = get(T * 8), *wdiv = get(ng * 8), *wdur = get(ng * 8), *tk, *lg, *se; Feed f[40]; OrtValue *e[32], *o[32]; Sess *sl, *sm; int64_t cnt;
    for (int q = 0, i = 0; q < ng; q++) { wdiv[q] = G[q].n; wdur[q] = edge[q + 1] - edge[q]; for (int k = 0; k < G[q].n; k++, i++) { names[i] = G[q].ph[k]; gm[i] = G[q].m; } }
#define FD(nm_, r_, a_, b_, c_, p_) (f[nf++] = (Feed){nm_, r_, {a_, b_, c_}, p_, 0})
#define LING(s_) do { sl = stage(s_, 0, sd); run(sl, f, nf, e, 0); for (size_t i_ = 0; i_ < sl->no; i_++) f[nf++] = (Feed){sl->out[i_], 0, {0, 0, 0}, 0, e[i_]}; } while (0)
    // ---- how long each sound lasts: the model's own sense of it, fitted so every vowel starts exactly on its note
    double *pred = get(T * 8); int f32 = 0; Stage *D = &b->st[0];
    if (D->on) {
        double *pm = get(T * 8); for (int i = 0; i < T; i++) pm[i] = names[i] <= AP ? 0 : gm[i] + shift;
        nf = 0; toks(D, names, T, &tk, &lg); FD("tokens", 2, 1, T, 0, tk); FD("languages", 2, 1, T, 0, lg); FD("word_div", 2, 1, ng, 0, wdiv); FD("word_dur", 2, 1, ng, 0, wdur); LING(D);
        FD("ph_midi", 2, 1, T, 0, pm); se = embed(D, mix, nmix, T, &E); if (se) FD("spk_embed", 3, 1, T, E, se);
        sm = stage(D, 1, sd); run(sm, f, nf, o, 0); float *pp = floats(sm, o, "ph_dur_pred", &cnt); if (!pp || cnt < T) python("a length model that answers in a shape bin/sing does not read");
        for (int i = 0; i < T; i++) pred[i] = pp[i] > .5f ? pp[i] : .5f;
        f32 = 1; release(e, sl->no); release(o, sm->no); rest(D, sl); rest(D, sm);
    } else for (int q = 0, i = 0; q < ng; q++) for (int k = 0; k < G[q].n; k++) pred[i++] = k ? 6. : mx(1., wdur[q] - 6. * (G[q].n - 1));
    took("lengths", &tm);
#define F32(x_) (f32 ? (double)(float)(x_) : (double)(x_))
    if (C.v[SPEED] != 1) for (int i = 0; i < T; i++) if (!vowel(names[i]) && names[i] > AP) pred[i] = f32 ? (double)(float)(pred[i] / (float)C.v[SPEED]) : pred[i] / C.v[SPEED];  // consonants take less or more of the time; vowels and silences absorb the difference
    double *dur = get(T * 8);
    for (int q = 0, i = 0; q < ng; i += G[q].n, q++) {
        double *p = pred + i, w = wdur[q], room, rest; int m = G[q].n, sil = G[q].ph[0] <= AP; int64_t prev = 0;
        if (m > 1) {  // the first sound of a group (its vowel or its silence) stretches; the consonants keep the length the model gave them unless there is no room
            if (C.v[KEEPS] < .5 && !sil && w * hop < .26) { for (int k = 1; k < m; k++) p[k] = F32(mx(p[k], real(G[q].ph[k]) / hop)); room = w - mx(mx(1., C.v[KEEPS] * w), .04 / hop); }
            else room = w - mx(1., sil ? 1. : mn(.5 * w, .13 / hop));  // on a short note the vowel keeps half of it
            rest = fsum(p + 1, m - 1, f32);
            if (rest > room) for (int k = 1; k < m; k++) p[k] = F32(p[k] * (room / rest));
            p[0] = F32(w - fsum(p + 1, m - 1, f32));
        } else p[0] = w;
        double cs = 0, run_ = 0;
        for (int k = 0; k < m; k++) {
            cs = k ? F32(cs + p[k]) : p[k]; double c = k == m - 1 ? w : rint(cs);
            if (c < k + 1) c = k + 1;
            if (c < run_) c = run_;
            run_ = c; if (c > w - (m - 1 - k)) c = w - (m - 1 - k);
            dur[i + k] = c - prev; prev = (int64_t)c;
        }
    }
    // ---- the notes as the pitch model reads them
    int cap = 2 * n + 3, K = 0, nn_ = 0; for (int i = 0; i < n; i++) cap += syl[i].nn;
    int *na = get(cap * sizeof *na); double *nm_ = get(cap * 8), *fill = get(cap * 8), *nmidi = get(cap * 8), *ndd = get(cap * 8), *nrd = get(cap * 8), last = 0; char *none = get(cap), *nrest = get(cap); int64_t *nd = get(cap * sizeof *nd);
    na[nn_] = edge[0]; none[nn_++] = 1;
    for (int i = 0; i < n; i++) {
        const Syl *y = &syl[i]; double tt = y->t;
        if (i && y->t - (syl[i - 1].t + syl[i - 1].d) > .06) { na[nn_] = frames(syl[i - 1].t + syl[i - 1].d + lead, hop); none[nn_++] = 1; }
        for (int k = 0; k < y->nn; k++) { na[nn_] = frames(tt + lead, hop); nm_[nn_++] = y->m[k]; tt += y->nd[k]; }
    }
    na[nn_] = frames(end + lead, hop); none[nn_++] = 1;
    for (int k = 0; k < nn_; k++) if (!none[k]) { last = nm_[k]; break; }
    for (int k = 0; k < nn_; k++) { if (!none[k]) last = nm_[k]; fill[k] = last; }
    for (int k = 0; k + 1 < nn_; k++) if (none[k] && !none[k + 1]) fill[k] = nm_[k + 1];  // a silence before a note is heard at the pitch of the note to come
    for (int k = 0, st = na[0]; k < nn_; k++) { int nx = k + 1 < nn_ ? na[k + 1] : N; if (nx < st) nx = st; if (nx > st) { nmidi[K] = fill[k]; nrest[K] = none[k]; nd[K++] = nx - st; } st = nx; }
    double *step_ = get(N * 8), *pit = 0, *got = 0; for (int k = 0, a = 0; k < K; k++) for (int q = 0; q < nd[k] && a < N; q++) step_[a++] = nmidi[k];
    for (int k = 0; k < K; k++) { ndd[k] = (double)nd[k]; nrd[k] = nrest[k]; }
    Stage *P = &b->st[1];
    lender(b, &C);
    if (strcmp(C.pitch, "model") && strcmp(C.pitch, "notes") && !installed(C.pitch)) die("pitch is model, notes or an installed voice, not '%s'", C.pitch);
    if (strcmp(C.pitch, "model") && strcmp(C.pitch, "notes") && strcmp(C.pitch, b->name) && installed(C.pitch)) {  // another voice's pitch model draws it
        static const int pass[7] = {EXPR, TUNE, VIB, AIR, STEPS, DRAFT, KEY}; Ctl S; Sung q; defaults(&S); for (int k = 0; k < 7; k++) S.v[pass[k]] = C.v[pass[k]];  // C, not ctl: tune=vowel has become its number by now, and the lender never moves vowels itself
        perform(syl, n, C.pitch, sd, lead, tail, &S, 1, &q); b = voice(nm); double *xp = get(q.N * 8); got = get(N * 8);
        for (int i = 0; i < q.N; i++) xp[i] = i * q.hop / hop;
        for (int i = 0; i < N; i++) got[i] = interp(i, xp, q.pit, q.N);
        pit = got;
    } else if (P->on && strcmp(C.pitch, "notes")) {
        double *one = get(N * 8), *ex = get(N * 8), *nmm = get(K * 8), *stp = get(N * 8), sp_[1] = {speedup}, st_[1] = {steps};
        for (int i = 0; i < N; i++) { one[i] = 1; ex[i] = clip(C.v[EXPR], 0, 1); stp[i] = step_[i] + shift; }
        for (int k = 0; k < K; k++) nmm[k] = nmidi[k] + shift;
        nf = 0; toks(P, names, T, &tk, &lg); FD("tokens", 2, 1, T, 0, tk); FD("languages", 2, 1, T, 0, lg); FD("ph_dur", 2, 1, T, 0, dur); LING(P);
        FD("note_midi", 2, 1, K, 0, nmm); FD("note_dur", 2, 1, K, 0, ndd); FD("note_rest", 2, 1, K, 0, nrd); FD("pitch", 2, 1, N, 0, stp); FD("retake", 2, 1, N, 0, one); FD("expr", 2, 1, N, 0, ex);
        se = embed(P, mix, nmix, N, &E); if (se) FD("spk_embed", 3, 1, N, E, se);
        FD("speedup", 0, 0, 0, 0, sp_); FD("steps", 0, 0, 0, 0, st_);
        sm = stage(P, 1, sd); run(sm, f, nf, o, 0); float *pp = floats(sm, o, "pitch_pred", &cnt); if (!pp || cnt < N) python("a pitch model that answers in a shape bin/sing does not read");
        pit = get(N * 8); for (int i = 0; i < N; i++) pit[i] = (double)pp[i] - shift;
        release(e, sl->no); release(o, sm->no); rest(P, sl); rest(P, sm);
    } else pit = gauss(step_, N, .035 / hop);
    took("pitch", &tm);
    // ---- intonation: keep the model's movement, but sit each note's centre on the score, and scale the movement
    if (!got && (C.v[TUNE] > 0 || C.v[VIB] != 1)) {
        double *base = get(N * 8); int a = 0;
        for (int k = 0; k < K; k++) {
            int d = (int)nd[k], s = a; a += d; if (nrest[k] || d < 4) continue;
            int c0 = (int)(d * .25), c1 = (int)(d * .9); if (c1 < c0 + 1) c1 = c0 + 1;
            double off = median(pit + s + c0, c1 - c0) - nmidi[k];  // the settled part of the note
            for (int q = s; q < s + d && q < N; q++) base[q] = off;
        }
        base = gauss(base, N, .03 / hop); for (int i = 0; i < N; i++) pit[i] = pit[i] - C.v[TUNE] * base[i];
        if (C.v[VIB] != 1) { double *sl_ = gauss(pit, N, .09 / hop); for (int i = 0; i < N; i++) pit[i] = sl_[i] + (pit[i] - sl_[i]) * C.v[VIB]; }
    }
    Live L; int live = C.v[LIFE] > 0; if (live) { L = alive(pit, N, nmidi, nd, nrest, K, hop, C.v[LIFE], C.v[RATE], sd); pit = L.pit; }
    // ---- near (tune=vowel): a scoop is delivery, the arrival is the pitch. Each note is read where it arrives, and one that arrives further than `near` cents from its written pitch is
    // moved whole by the difference and joined smoothly to its neighbours; every other note stays as it was drawn. Looked at three times at most, because a large move reaches a little
    // into the notes beside it
    if (C.v[NEAR] > 0) {
        char *isv = get(N + 1), *son = get(N + 1);
        for (int q = 0, i = 0; q < ng; i += G[q].n, q++) if (!G[q].rest) for (int z = edge[q]; z < edge[q] + (int)dur[i] && z < N; z++) isv[z] = 1;  // a group that is sung starts with its vowel
        for (int i = 0, a = 0; i < T; a += (int)dur[i], i++) if (names[i] >= M_ && names[i] <= Y_) for (int z = a; z < a + (int)dur[i] && z < N; z++) son[z] = 1;  // these carry the pitch as a vowel does: 'hold' arrives on its l
        for (int pass = 0; pass < 3; pass++) {
            double *base = get(N * 8); int any = 0;
            for (int k = 0, a = 0; k < K; k++) {
                int d = (int)nd[k], s = a, v0 = 0, nv = 0, ns; a += d;
                while (v0 < d && !isv[s + v0]) v0++;
                while (v0 + nv < d && isv[s + v0 + nv]) nv++;  // the vowel's frames inside this note
                for (ns = nv; nv && v0 + ns < d && son[s + v0 + ns]; ) ns++;
                if (nrest[k] || ns < 3) continue;
                double off = arrives(pit + s + v0, ns, nmidi[k], hop);
                if (fabs(off) * 100 > C.v[NEAR]) for (int z = s; z < s + d && z < N; z++) { base[z] = off; any |= off != 0; }
            }
            if (!any) break;
            base = gauss(base, N, .03 / hop); double *p2 = get(N * 8); for (int i = 0; i < N; i++) p2[i] = pit[i] - base[i]; pit = p2;
        }
    }
    double *f0 = get(N * 8); for (int i = 0; i < N; i++) f0[i] = 440 * pow(2, (pit[i] - 69) / 12);
    R->pit = pit; R->hop = hop; R->N = N; R->x = 0; R->n = 0; if (sketch) return;
    // ---- breath, effort and tone, frame by frame
    double *var[4] = {0, 0, 0, 0}, *vel = get(N * 8); Stage *V = &b->st[2]; int want = b->use[0] || b->use[1] || b->use[2] || b->use[3], npv = b->predict[0] + b->predict[1] + b->predict[2] + b->predict[3];
    if (V->on && want) {
        double *ones = get((size_t)N * (npv ? npv : 1) * 8), *zero = get(N * 8), *ps = get(N * 8), sp_[1] = {speedup}, st_[1] = {steps};
        for (int i = 0; i < N * (npv ? npv : 1); i++) ones[i] = 1;
        for (int i = 0; i < N; i++) ps[i] = pit[i] + shift;
        nf = 0; toks(V, names, T, &tk, &lg); FD("tokens", 2, 1, T, 0, tk); FD("languages", 2, 1, T, 0, lg); FD("ph_dur", 2, 1, T, 0, dur); LING(V);
        FD("pitch", 2, 1, N, 0, ps); FD("retake", 3, 1, N, npv ? npv : 1, ones); se = embed(V, mix, nmix, N, &E); if (se) FD("spk_embed", 3, 1, N, E, se);
        FD("speedup", 0, 0, 0, 0, sp_); FD("steps", 0, 0, 0, 0, st_); for (int k = 0; k < 4; k++) FD(VAR[k], 2, 1, N, 0, zero);
        sm = stage(V, 1, sd); run(sm, f, nf, o, 0);
        for (int k = 0; k < 4; k++) if (b->predict[k]) { char nmv[40]; snprintf(nmv, sizeof nmv, "%s_pred", VAR[k]); float *pp = floats(sm, o, nmv, &cnt); if (pp && cnt >= N) { var[k] = get(N * 8); for (int i = 0; i < N; i++) var[k][i] = pp[i]; } }
        release(e, sl->no); release(o, sm->no); rest(V, sl); rest(V, sm);
    }
    took("breath", &tm);
    for (int s = 0; s < n; s++) if (syl[s].vel != 1) { int a = frames(syl[s].t + lead - .05, hop), z = frames(syl[s].t + syl[s].d + lead, hop); for (int i = a < 0 ? 0 : a; i < z && i < N; i++) vel[i] = 20 * log10(syl[s].vel); }  // each syllable's loudness mark (! or ?)
    vel = gauss(vel, N, .03 / hop);
    for (int i = 0; i < N; i++) {  // the take's own controls move what the model chose
        if (var[0]) var[0][i] = mn(var[0][i] + C.v[ENERGY] + 1.5 * vel[i], -1.);
        if (var[1]) var[1][i] = mn(var[1][i] + C.v[BREATH] - .5 * vel[i], -1.);
        if (var[2]) var[2][i] = mn(var[2][i] + C.v[VOICING] + vel[i], -1.);
        if (var[3]) var[3][i] = clip(var[3][i] + 5 * C.v[TENSION] + .25 * vel[i] + (live ? .5 * L.loud[i] : 0), -10, 10);
        if (live && var[1]) var[1][i] = mn(var[1][i] + L.air[i], -1.);
    }
    for (int k = 0; k < 4; k++) if (b->use[k] && !var[k]) die("%s needs %s but has no model that predicts it", b->name, VAR[k]);
    // ---- the voice itself
    Stage *A = &b->st[3]; double ks = -clip(C.v[GENDER], -b->lim, b->lim) + 0, dp[1] = {C.v[DEPTH] ? C.v[DEPTH] : b->depth}, *gen = get(N * 8), *one = get(N * 8), sp_[1] = {speedup}, st_[1] = {steps};
    for (int i = 0; i < N; i++) { gen[i] = ks; one[i] = 1; }
    nf = 0; toks(A, names, T, &tk, &lg); FD("tokens", 2, 1, T, 0, tk); FD("languages", 2, 1, T, 0, lg); FD("durations", 2, 1, T, 0, dur); FD("f0", 2, 1, N, 0, f0); FD("gender", 2, 1, N, 0, gen); FD("velocity", 2, 1, N, 0, one);
    se = embed(A, mix, nmix, N, &E); if (se) FD("spk_embed", 3, 1, N, E, se);
    FD("steps", 0, 0, 0, 0, st_); FD("speedup", 0, 0, 0, 0, sp_); for (int k = 0; k < 4; k++) if (var[k]) FD(VAR[k], 2, 1, N, 0, var[k]);
    sm = stage(A, 1, sd);
    for (size_t i = 0; i < sm->ni; i++) if (!strcmp(sm->in[i], "depth") && (sm->type[i] == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 || sm->type[i] == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32)) dp[0] = rint(dp[0] * 1000 / speedup) * speedup;  // older voices count it in steps
    FD("depth", 0, 0, 0, 0, dp); run(sm, f, nf, o, 0); float *mel_ = floats(sm, o, "mel", &cnt); if (!mel_ || cnt % N) python("a voice model that answers in a shape bin/sing does not read");
    int nb = (int)(cnt / N); float *mel = get(cnt * sizeof *mel); memcpy(mel, mel_, cnt * sizeof *mel); release(o, sm->no); rest(A, sm);
    took("voice", &tm);
    if (live) {  // loudness and brightness move inside held notes: done on the spectrum the vocoder reads, so the harmonics stay whole
        double lo = b->fmin < 1000 ? b->fmin * 3 / 200 : 15 + 27 * log(b->fmin / 1000) / log(6.4), hi = 15 + 27 * log(b->fmax / 1000) / log(6.4), *octs = get(nb * 8), *lv = get(N * 8), ln = !strcmp(b->melbase, "e"), unit = ln ? log(10) / 20 : 1 / 20.;
        for (int k = 0; k < nb; k++) { double ml = lo + (k + 1) * (1. / (nb + 1)) * (hi - lo), fq = ml < 15 ? ml * 200 / 3 : 1000 * exp((ml - 15) * log(6.4) / 27); octs[k] = clip(log2(fq / 700), -1., 3.5); }
        level(mel, N, nb, ln, lv);  // dB, frame by frame, as the model sang it
        lv = gauss(lv, N, .03 / hop);
        for (int s = 0; s < L.ns; s++) {  // singers move about 5 dB inside a held note. Whatever shape the model gave it is made larger when it is flatter than that, and the whole is held back when it is already more
            int i = L.i[s], j = L.j[s] < N ? L.j[s] : N, q0 = i + (int)(.15 / hop), q1 = j - (int)(.05 / hop), len = j - i; double w = L.w[s];
            if (q1 - q0 < 8) continue;
            double own = pct(lv + q0, q1 - q0, 95) - pct(lv + q0, q1 - q0, 5), med = median(lv + q0, q1 - q0), *add = get(len * 8), *tot = get(len * 8);
            for (int q = 0; q < len; q++) { double gate = clip((q * hop - .08) / .12, 0, 1) * clip((len - q) * hop / .06, 0, 1); add[q] = L.loud[i + q] + w * clip((3.2 - own) / mx(own, .5), 0, 1) * gate * clip(lv[i + q] - med, -6, 6); tot[q] = lv[i + q] + add[q]; }
            double got_ = pct(tot + (q0 - i), q1 - q0, 95) - pct(tot + (q0 - i), q1 - q0, 5), sc = got_ > 6. ? clip((6. - own) / mx(got_ - own, .1), .25, 1) : 1.;
            for (int q = 0; q < len; q++) L.loud[i + q] = add[q] * sc;
        }
        for (int i = 0; i < N; i++) for (int k = 0; k < nb; k++) mel[(size_t)i * nb + k] = mel[(size_t)i * nb + k] + (float)((L.loud[i] + L.tilt[i] * octs[k]) * unit);
    }
    if (strcmp(b->melbase, b->vbase)) { double c = !strcmp(b->vbase, "e") ? log(10) : 1 / log(10); for (int64_t i = 0; i < cnt; i++) mel[i] = (float)(mel[i] * c); }  // the voice and its sound stage may count loudness in different logarithms
    char vf[1600]; snprintf(vf, sizeof vf, "%s/%s/%s", SVS, b->vdir, b->vmodel); double *md = get(cnt * 8); for (int64_t i = 0; i < cnt; i++) md[i] = mel[i];
    if (!b->vloaded) { load(&b->mv, vf); b->vnoisy = b->mv.noisy; b->vloaded = 1; if (!b->vnoisy) { free(b->mv.b.b); b->mv.b.b = 0; } }
    nf = 0; FD("mel", 3, 1, N, nb, md); FD("f0", 2, 1, N, 0, f0); Sess *vs;
    if (b->vnoisy) { seed(&b->mv, sd); vs = session(0, &b->mv, 0); }  // a sound stage with noise of its own is loaded anew, seeded, for every phrase: the same phrase then comes out the same every time
    else { if (!b->sv && !b->nogpu && (GPU == 1 || (GPU < 0 && SERVING))) b->sv = session(vf, 0, 1); if (!b->sv) b->sv = session(vf, 0, 0); vs = b->sv; }
    if (!run(vs, f, nf, o, vs->gpu)) { drop(b->sv); b->nogpu = 1; vs = b->sv = session(vf, 0, 0); run(vs, f, nf, o, 0); }  // the graphics chip refused this length: the processor sings it, now and from here on
    float *x = floats(vs, o, 0, &cnt); R->n = (int)cnt; R->x = get(cnt * sizeof *x); memcpy(R->x, x, cnt * sizeof *x); release(o, vs->no); if (b->vnoisy) drop(vs);
    took("sound", &tm);
}

// ---------------------------------------------------------------- scores to files (write of tools/neural.py)
typedef struct { int k, j, n; Take *t; double at; Syl *sy; char spec[200], key[40]; long long sd; Ctl c; } Job;
static void stamp(Job *q) {  // the name a sung phrase is kept under: a hash of all that decides its sound. The voice's files (their sizes and dates), every sound, start, length and note, the controls and the seed
    char nm[200]; snprintf(nm, sizeof nm, "%s", q->spec); char *c = strchr(nm, '/'); if (c) *c = 0;
    Voice *b = voice(nm); Ctl C = q->c; settle(&C); lender(b, &C); u64 h[2] = {1469598103934665603ULL, 0x9E3779B97F4A7C15ULL}, m2 = 0;
    if (strcmp(C.pitch, "model") && strcmp(C.pitch, "notes") && strcmp(C.pitch, b->name) && installed(C.pitch)) m2 = voice(C.pitch)->mark;
#define H(p_, n_) (h[0] = fnv(h[0], p_, n_), h[1] = fnv(h[1] * 31 + 7, p_, n_))
    H("sing 1", 6); H(q->spec, strlen(q->spec) + 1); H(&q->sd, 8); H(C.v, sizeof C.v); H(C.pitch, strlen(C.pitch) + 1); H(&b->mark, 8); H(&m2, 8);
    for (int i = 0; i < q->n; i++) { Syl *y = &q->sy[i]; H(y->on, sizeof(int) * y->non); H(&y->v, sizeof(int)); H(y->co, sizeof(int) * y->nco); H(&y->t, 8); H(&y->d, 8); H(y->m, 8 * y->nn); H(y->nd, 8 * y->nn); H(&y->vel, 8); H(&y->stress, 1); H(&y->nn, sizeof(int)); }
    snprintf(q->key, sizeof q->key, "c%016llx%016llx", (unsigned long long)h[0], (unsigned long long)h[1]);
}
static int recall(const char *key, float **x, int *n, double *lead, double *e, char *okv, int ne) {  // a phrase sung before under this name (.cache/sung, the same file layout tools/neural.py keeps)
    char f[1200], ty[8]; long long ns, nv; size_t z; snprintf(f, sizeof f, "%s/.cache/sung/%s", ROOT, key);
    char *b = slurp(f, &z), *p = b ? memchr(b, '\n', z) : 0; if (!p || sscanf(b, "sung 1 %7s %lf %lld %lld", ty, lead, &ns, &nv) != 4 || strcmp(ty, "f4") || nv != ne || (size_t)(p + 1 - b) + 4 * nv + 4 * ns != z) { free(b); return 0; }
    for (int i = 0; i < ne; i++) { uint32_t u; float v; memcpy(&u, p + 1 + 4 * i, 4); memcpy(&v, &u, 4); okv[i] = (u & 0x7fffffff) <= 0x7f800000; e[i] = okv[i] ? v : 0; }
    *x = get(4 * ns + 4); memcpy(*x, p + 1 + 4 * nv, 4 * ns); *n = (int)ns; free(b); utime(f, 0); return 1;
}
static void remember(const char *key, const float *x, int n, double lead, const double *e, const char *okv, int ne) {  // the samples exactly as the models gave them; the newest 200 stay
    char d[1100], f[1200], t[1300]; snprintf(d, sizeof d, "%s/.cache", ROOT); mkdir(d, 0755); snprintf(d, sizeof d, "%s/.cache/sung", ROOT); mkdir(d, 0755);
    snprintf(f, sizeof f, "%s/%s", d, key); snprintf(t, sizeof t, "%s.%d", f, (int)getpid()); FILE *h = fopen(t, "wb"); if (!h) return;
    fprintf(h, "sung 1 f4 %.17g %d %d\n", lead, n, ne);
    for (int i = 0; i < ne; i++) { float v = (float)e[i]; uint32_t u = 0x7fc00000; if (okv[i]) memcpy(&u, &v, 4); fwrite(&u, 4, 1, h); }
    fwrite(x, 4, n, h); fclose(h); rename(t, f);
    DIR *D = opendir(d); struct dirent *en; int c = 0, cap = 512; char (*nm)[300] = malloc(cap * 300); long long *tm = malloc(cap * sizeof *tm);
    while (D && (en = readdir(D))) if (en->d_name[0] != '.') { if (c >= cap) { cap *= 2; nm = realloc(nm, cap * 300); tm = realloc(tm, cap * sizeof *tm); } snprintf(nm[c], 300, "%s", en->d_name); snprintf(t, sizeof t, "%s/%s", d, en->d_name); tm[c++] = mtime(t, 0); }
    if (D) closedir(D);
    for (; c > 200; c--) { int o = 0; for (int i = 1; i < c; i++) if (tm[i] < tm[o]) o = i; snprintf(t, sizeof t, "%s/%s", d, nm[o]); remove(t); memcpy(nm[o], nm[c - 1], 300); tm[o] = tm[c - 1]; }
    free(nm); free(tm);
}
static double *polish(const float *x, int n) {  // rumble out and a steady level, nothing else: the dynamics are the singer's. The filter is scipy's butter(2, 70 Hz, high-pass) to the last bit: its three numbers,
    double b0 = 0x1.fc66e804b9252p-1, a1 = -0x1.fc63ab7ab6b12p+0, a2 = 0x1.f8d4491d77323p-1, z0 = 0, z1 = 0, *y = get(n * 8), *a = get(n * 8);  // and each multiply fused with the add after it, as scipy's sosfilt is compiled here
    for (int i = 0; i < n; i++) { double v = x[i], o = fma(b0, v, z0); z0 = fma(-2 * b0, v, -(a1 * o)) + z1; z1 = fma(b0, v, -(a2 * o)); y[i] = o; a[i] = fabs(o); }
    double p = pct(a, n, 99.9) + 1e-9; for (int i = 0; i < n; i++) y[i] = y[i] / p * .5;
    return y;
}
static const char *note(double m, char *b) { static const char *nm[12] = {"C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"}; int k = (int)rint(m); sprintf(b, "%s%d", nm[((k % 12) + 12) % 12], (k - (((k % 12) + 12) % 12)) / 12 - 1); return b; }
static void jsonstr(FILE *h, const char *s) {
    fputc('"', h);
    for (const uc *c = (const uc *)s; *c; c++) {
        if (*c == '"' || *c == '\\') fprintf(h, "\\%c", *c); else if (*c < 32) fprintf(h, "\\u%04x", *c); else if (*c < 128) fputc(*c, h);
        else { unsigned u = *c >= 0xf0 ? *c & 7 : *c >= 0xe0 ? *c & 15 : *c & 31; int more = *c >= 0xf0 ? 3 : *c >= 0xe0 ? 2 : 1; while (more-- && c[1]) u = u << 6 | (*++c & 63); if (u >= 0x10000) { u -= 0x10000; fprintf(h, "\\u%04x\\u%04x", 0xd800 + (u >> 10), 0xdc00 + (u & 1023)); } else fprintf(h, "\\u%04x", u); }
    }
    fputc('"', h);
}
static void write_(const char *path, const char *only, int again, const Ctl *cmd) {
    Score S; readscore(path, &S); char st[300], dir[1300], f[1700], nb1[16], nb2[16], nb3[16], nb4[16]; const char *base = strrchr(path, '/'); snprintf(st, sizeof st, "%s", base ? base + 1 : path); char *dot = strrchr(st, '.'); if (dot) *dot = 0;
    int use = !again && strcmp(getenv("NEURAL_KEEP") ? getenv("NEURAL_KEEP") : "1", "0"), total = 0; Job **jobs = get(S.ns * sizeof *jobs); int *nj = get(S.ns * sizeof *nj); char (*warn)[1200] = get((size_t)S.ns * 1200); Take plain = {"ana", 1, 0, 0, 0, 0, 0, 12};
    for (int s = 0; s < S.ns; s++) {  // first every phrase is planned, so a score this program cannot sing whole is handed to tools/neural.py before anything is written
        Sound *d = &S.s[s]; int nt = d->nt ? d->nt : 1; if (!d->nl) die("sound %s has no lines", d->name);
        Job *J = jobs[s] = get((size_t)nt * d->nl * sizeof *J);
        for (int k = 0; k < nt; k++) {
            Take *t = d->nt ? &d->t[k] : &plain; const Body *o = 0; const char *bd = t->body, *bs = bd; char spec[200]; Ctl c; double lo = 1e9, hi = -1e9;
            for (int i = 0; i < S.nown; i++) if (!strcmp(S.own[i].name, bd)) o = &S.own[i];
            if (o) for (int i = 0; i < 7; i++) if (!strcmp(BODIES[i].name, o->like)) bs = o->like;
            cast(&S, bs, o, spec, &c);
            for (int w = 0; w < 3; w++) { const char *who = w == 0 ? "*" : w == 1 ? bs : bd; for (int i = S.nwho - 1; i >= 0; i--) if (!strcmp(S.who[i].body, who)) { snprintf(spec, sizeof spec, "%s", S.who[i].voice); over(&c, &S.who[i].c); break; } }
            if (only) snprintf(spec, sizeof spec, "%s", only);
            over(&c, cmd); if (!c.hasb) { snprintf(c.body, sizeof c.body, "%s", bs); c.hasb = 1; }
            char nm[200]; snprintf(nm, sizeof nm, "%s", spec); char *sl = strchr(nm, '/'); if (sl) *sl = 0;
            Voice *b = voice(nm); Rng g = seeded((u64)((long long)t->seed * 77 + k)); if ((long long)t->seed < 0) python("a seed below zero");
            for (int j = 0; j < d->nl; j++) {
                Line *l = &d->l[j]; Job *q = &J[nj[s]++]; q->k = k; q->j = j; q->t = t; q->at = l->at; q->n = l->n; q->sy = get(l->n * sizeof(Syl)); snprintf(q->spec, sizeof q->spec, "%s", spec); q->sd = (long long)t->seed * 131 + j * 7 + k;
                for (int i = 0; i < l->n; i++) { Syl *y = &q->sy[i]; *y = l->s[i]; for (int z = 0; z < y->nn; z++) { y->m[z] = (t->harm ? degree(y->m[z], (int)t->harm, S.key) : y->m[z]) + 12 * (int)t->oct; lo = mn(lo, y->m[z]); hi = mx(hi, y->m[z]); } y->t = y->t + (k ? normal(&g) * t->loose / 1000 : 0); }
                defaults(&q->c); over(&q->c, &c); over(&q->c, &l->own);
                if (q->c.v[TIGHT] > 0) python("tight=1 sings a phrase three times: tools/neural.py does that");
                if (q->sd > 16000000) python("a seed too large to hand to the models exactly");
                stamp(q); total++;
            }
            if (b->span && (lo < b->lo - .5 || hi > b->hi + .5)) snprintf(warn[s] + strlen(warn[s]), 1200 - strlen(warn[s]), "! %s/%s take %d: the notes run %s to %s but %s is comfortable from %s to %s: it will sound thin or unsteady there. Give this body another voice (# neural %s = VOICE) or move the take with oct=\n", st, d->name, k + 1, note(lo, nb1), note(hi, nb2), spec, note(b->lo, nb3), note(b->hi, nb4), bd);
        }
    }
    snprintf(dir, sizeof dir, "%s/sounds", ROOT); mkdir(dir, 0755); snprintf(dir, sizeof dir, "%s/sounds/%s", ROOT, st); mkdir(dir, 0755);
    DIR *D = opendir(dir); struct dirent *en;
    while (D && (en = readdir(D))) {  // files of sounds the score no longer has
        size_t z = strlen(en->d_name); int cut = z > 9 && !strcmp(en->d_name + z - 4, ".wav") ? 9 : z > 10 && !strcmp(en->d_name + z - 5, ".sung") ? 10 : 0, found = 0;
        for (int s = 0; s < S.ns && cut; s++) if (strlen(S.s[s].name) == z - cut && !strncmp(S.s[s].name, en->d_name, z - cut)) found = 1;
        if (cut && !found) { snprintf(f, sizeof f, "%s/%s", dir, en->d_name); remove(f); }
    }
    if (D) closedir(D);
    for (int s = 0; s < S.ns; s++) {
        Sound *d = &S.s[s]; Job *J = jobs[s]; double L = 0, t0 = now(), es = 0, ess = 0; int nt = d->nt ? d->nt : 1, sung = 0, ne = 0, nok = 0; char head[1500], used[900] = "", whole[40], wav[1700], key[1700]; u64 h[2] = {1469598103934665603ULL, 0x9E3779B97F4A7C15ULL};
        for (int j = 0; j < d->nl; j++) L = mx(L, d->l[j].at + d->l[j].s[d->l[j].n - 1].t + d->l[j].s[d->l[j].n - 1].d);
        fputs(warn[s], OUT);
        L += 1.2; H(&L, 8);
        for (int i = 0; i < nj[s]; i++) { Job *q = &J[i]; H(q->key, strlen(q->key)); H(&q->t->gain, 8); H(&q->t->pan, 8); H(&q->t->late, 8); H(&q->at, 8); if (!q->j) snprintf(used + strlen(used), sizeof used - strlen(used), "%s%s", q->k ? ", " : "", q->spec); }
        snprintf(whole, sizeof whole, "c%016llx%016llx", (unsigned long long)h[0], (unsigned long long)h[1]);
        snprintf(head, sizeof head, "%s/%s: %d lines, %d takes (%s), %.1f beats, ", st, d->name, d->nl, nt, used, L * S.bpm / 60);
        snprintf(wav, sizeof wav, "%s/%s-v1-1.wav", dir, d->name); snprintf(key, sizeof key, "%s/%s-v1-1.sung", dir, d->name);
        char *was = use ? slurp(key, 0) : 0; struct stat sb; int same = was && !strcmp(was, whole) && !stat(wav, &sb); free(was);
        if (same) { fprintf(OUT, "%s%.1f s to sing %.1f s; nothing changed since it was last sung: the file is left as it is\n", head, now() - t0, L); fflush(OUT); continue; }
        long n = (long)(L * SR); double *y = get((size_t)n * 2 * 8), peak = 0;
        for (int i = 0; i < nj[s]; i++) {
            Job *q = &J[i]; int mark = NKEEP, nx = 0; float *x = 0; double lead = .6, *e = get(q->n * 8), push = q->c.v[PUSH] / 1000; char *okv = get(q->n);
            if (!use || !recall(q->key, &x, &nx, &lead, e, okv, q->n)) {
                Sung R; if (TIMES) fprintf(stderr, "  %s line %d take %d\n", d->name, q->j + 1, q->k + 1);
                perform(push ? moved(q->sy, q->n, push) : q->sy, q->n, q->spec, q->sd, .6, .5, &q->c, 0, &R); x = R.x; nx = R.n; lead = .6;
                double tm = now(); starts(x, nx, q->sy, q->n, lead, push, e, okv); took("listen", &tm); sung++;
                if (use) remember(q->key, x, nx, lead, e, okv, q->n);
            }
            if (!q->k) for (int z = 0; z < q->n; z++) { ne++; if (okv[z]) { nok++; es += e[z]; ess += e[z] * e[z]; } }
            double *p = polish(x, nx), gn = pow(10, q->t->gain / 20), a = (q->t->pan + 1) * M_PI / 4, cl = cos(a), cr = sin(a); long at = (long)((q->at - lead + q->t->late / 1000) * SR), from = at < 0 ? -at : 0;
            for (long z = from; z < nx && at + z < n; z++) { double v = p[z] * gn; y[2 * (at + z)] += v * cl * 1.414; y[2 * (at + z) + 1] += v * cr * 1.414; }
            while (NKEEP > mark) free(KEEP[--NKEEP]);
        }
        for (long i = 0; i < 2 * n; i++) peak = mx(peak, fabs(y[i]));
        double sc = .8 / mx(.8, peak); uc *b = malloc(44 + (size_t)n * 6), *p = b + 44; uint32_t dn = (uint32_t)(n * 6), hd[11] = {0x46464952, 36 + dn, 0x45564157, 0x20746d66, 16, 0x00020001, SR, SR * 6, 0x00180006, 0x61746164, dn};
        memcpy(b, hd, 44); for (long i = 0; i < 2 * n; i++) { double s = y[i] * sc * 2147483648.; long v = s >= 2147483647. ? 0x7fffff : s <= -2147483648. ? -0x800000 : lrint(s) >> 8; *p++ = v & 255; *p++ = (v >> 8) & 255; *p++ = (v >> 16) & 255; }  // 24 bits the way libsndfile writes them: rounded at 32 bits, the top 24 kept
        snprintf(f, sizeof f, "%s.%d", wav, (int)getpid()); FILE *o = fopen(f, "wb"); if (!o || fwrite(b, 1, 44 + (size_t)n * 6, o) != 44 + (size_t)n * 6) die("cannot write %s", wav);
        fclose(o); rename(f, wav); free(b); if ((o = fopen(key, "w"))) { fputs(whole, o); fclose(o); }
        double mean = nok ? es / nok : 0, sd_ = nok ? sqrt(mx(0, ess / nok - mean * mean)) : 0;
        fprintf(OUT, "%s%.1f s to sing %.1f s; %d of %d phrases sung by %s, %d taken as sung before; ", head, now() - t0, L, sung, nj[s], WHO, nj[s] - sung);
        if (nok) fprintf(OUT, "vowels start %+.0f ms from the beat, spread %.0f ms (%d of %d measured)\n", mean, sd_, nok, ne); else fprintf(OUT, "starts not measurable\n");
        fflush(OUT);
    }
    snprintf(f, sizeof f, "%s/words.json", dir); FILE *o = fopen(f, "w"); if (!o) die("cannot write %s", f);
    fputc('{', o);
    for (int s = 0; s < S.ns; s++) {
        size_t z = 2; for (int j = 0; j < S.s[s].nl; j++) z += strlen(S.s[s].l[j].text) + 1;
        char *all = get(z); for (int j = 0; j < S.s[s].nl; j++) { if (j) strcat(all, " "); strcat(all, S.s[s].l[j].text); }
        if (s) fputs(", ", o);
        jsonstr(o, S.s[s].name); fputs(": ", o); jsonstr(o, all);
    }
    fputc('}', o); fclose(o); (void)total;
}

// ---------------------------------------------------------------- commands
static int job(int argc, char **argv) {  // one command, as tools/neural.py reads it. Returns the exit status
    int st = setjmp(JOB); if (st) return st;
    Ctl cmd; memset(&cmd, 0, sizeof cmd); const char *only = 0, *a[8] = {0}; int again = 0, na = 0; JOBNO++;
    for (int i = 0; i < argc; i++) {
        char *q = strchr(argv[i], '='), *c = argv[i]; int kv = q && q > c && q[1]; for (; kv && c < q; c++) if (*c < 'a' || *c > 'z') kv = 0;
        for (c = q ? q + 1 : c; kv && *c; c++) if (!(*c == '-' || *c == '.' || *c == '_' || (*c >= '0' && *c <= '9') || (*c >= 'a' && *c <= 'z') || (*c >= 'A' && *c <= 'Z') || (uc)*c > 127)) kv = 0;
        if (kv) { char k[64]; snprintf(k, sizeof k, "%.*s", (int)(q - argv[i]), argv[i]); if (strcmp(k, "shift") && !setctl(&cmd, k, q + 1)) die("controls are: gender, breath, tension, energy, voicing, speed, keep, expr, tune, vib, air, steps, depth, key, cfg, push, tight, draft, life, rate, near, pitch, body"); }
        else if (!strcmp(argv[i], "--pitch") && i + 1 < argc) setctl(&cmd, "pitch", argv[++i]);
        else if (!strcmp(argv[i], "--voice") && i + 1 < argc) only = argv[++i];
        else if (!strcmp(argv[i], "--again")) again = 1;
        else if (!strcmp(argv[i], "--align")) python("--align writes what was sung for a learner: tools/neural.py does that");
        else if (strcmp(argv[i], "--json") && na < 8) a[na++] = argv[i];
    }
    if (na < 2 || strcmp(a[0], "write")) python("bin/sing sings scores: sing write SCORE [--voice V] [--again] [key=value ...] | serve [MINUTES]");
    write_(a[1], only, again, &cmd); return 0;
}
static int serve(double minutes) {  // stay up with the voices loaded and take `write` jobs, one at a time and only from this computer: tools/neural.py write finds this singer through .cache/singer and hands its job over
    char up[1100], bin[1100], line[8192]; struct sockaddr_in ad = {0}; socklen_t al = sizeof ad; int s = socket(AF_INET, SOCK_STREAM, 0), one = 1;
    ad.sin_family = AF_INET; ad.sin_addr.s_addr = htonl(INADDR_LOOPBACK); setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    if (s < 0 || bind(s, (struct sockaddr *)&ad, sizeof ad) || listen(s, 8) || getsockname(s, (struct sockaddr *)&ad, &al)) { fprintf(stderr, "! the singer cannot listen on this computer\n"); return 1; }
    int port = ntohs(ad.sin_port); snprintf(up, sizeof up, "%s/.cache", ROOT); mkdir(up, 0755); snprintf(up, sizeof up, "%s/.cache/singer", ROOT); snprintf(bin, sizeof bin, "%s/bin/sing", ROOT);
    FILE *h = fopen(up, "w"); if (!h) return 1;
    fprintf(h, "%d\nbin/sing\t%lld", port, mtime(bin, 0)); fclose(h);
    printf("the singer is up on 127.0.0.1:%d: `neural.py write` sings here from now on. It ends after %g minutes without a job\n", port, minutes); fflush(stdout);
    SERVING = 1; WHO = "the loaded singer (bin/sing)"; signal(SIGPIPE, SIG_IGN);
    for (;;) {
        fd_set fs; FD_ZERO(&fs); FD_SET(s, &fs); struct timeval tv = {(long)(minutes * 60), 0}; if (select(s + 1, &fs, 0, 0, &tv) <= 0) break;
        int c = accept(s, 0, 0), n = 0, argc = 0; char *argv[256]; if (c < 0) continue;
        while (n < (int)sizeof line - 1 && recv(c, line + n, 1, 0) == 1 && line[n] != '\n') n++;
        line[n] = 0; if (!strcmp(line, "quit")) { close(c); break; }
        for (char *p = line; p && argc < 256;) { argv[argc++] = p; p = strchr(p, '\t'); if (p) *p++ = 0; }
        OUT = fdopen(c, "w"); if (!OUT) { close(c); OUT = stdout; continue; }
        int st = chdir(argv[0]) ? 3 : job(argc - 1, argv + 1);
        if (st == 1) fprintf(OUT, "\x1e" "1\t! %s\n", ERR); else fprintf(OUT, "\x1e%d\n", st);
        fclose(OUT); OUT = stdout; clear();
        for (int k = 0; k < 8; k++) { int c2 = 0; Voice *old = 0; for (Voice *v = VOICES; v; v = v->next) { c2++; if (!old || v->used < old->used) old = v; } if (c2 > 3 && old) unload(old); else break; }  // three voices stay in memory
    }
    char *was = slurp(up, 0); if (was && atoi(was) == port) remove(up);
    free(was); return 0;
}
int main(int argc, char **argv) {
    char exe[2000], real[2000]; uint32_t z = sizeof exe; OUT = stdout;
    if (_NSGetExecutablePath(exe, &z) || !realpath(exe, real)) { fprintf(stderr, "sing: cannot find its own folder\n"); return 2; }
    for (int k = 0; k < 2; k++) { char *s = strrchr(real, '/'); if (s) *s = 0; }
    snprintf(ROOT, sizeof ROOT, "%s", real); snprintf(SVS, sizeof SVS, "%s/models/svs", ROOT);
    if (getenv("NEURAL_THREADS") && atoi(getenv("NEURAL_THREADS")) > 0) THREADS = atoi(getenv("NEURAL_THREADS"));
    if (getenv("NEURAL_GPU") && *getenv("NEURAL_GPU")) GPU = atoi(getenv("NEURAL_GPU")) == 1;
    TIMES = getenv("SING_TIMES") != 0; zig();
    if (argc > 1 && !strcmp(argv[1], "serve")) return serve(argc > 2 ? atof(argv[2]) : 20);
    if (argc > 1 && !strcmp(argv[1], "zig")) { for (int i = 0; i < 256; i++) { u64 w, f; memcpy(&w, &ZWI[i], 8); memcpy(&f, &ZFI[i], 8); printf("%016llx %016llx %016llx\n", (unsigned long long)ZKI[i], (unsigned long long)w, (unsigned long long)f); } return 0; }
    if (argc > 2 && !strcmp(argv[1], "words")) {  // every word of a list as the syllables and stresses the singer would sing: how the dictionary and the syllable rule are checked against Python
        char *b = slurp(argv[2], 0), *sv; if (!b) die("cannot read %s", argv[2]);
        for (char *w = strtok_r(b, "\n", &sv); w; w = strtok_r(0, "\n", &sv)) {
            int p[48], nv = 0, n = 0; char st[48], text[600], ns[200] = "", bs[200] = ""; int np = say(w, p, st); Syl *S;
            for (int i = 0; i < np; i++) if (vowel(p[i])) { strcat(ns, nv ? "/A4" : "A4"); strcat(bs, nv ? "/1" : "1"); nv++; }
            snprintf(text, sizeof text, "%s:%s:%s", w, ns, bs); for (char *c = text; *c && *c != ':'; c++) if (*c == ' ') *c = '_';
            n = phrase(text, 120, &S); printf("%s\t", w);
            for (int i = 0; i < n; i++) { printf(i ? " |" : ""); for (int k = 0; k < S[i].non; k++) printf(" %s", SYM[S[i].on[k]]); printf(" %s%c", SYM[S[i].v], S[i].stress); for (int k = 0; k < S[i].nco; k++) printf(" %s", SYM[S[i].co[k]]); }
            printf("\n"); clear();
        }
        return 0;
    }
    if (argc > 4 && !strcmp(argv[1], "prim")) {  // one planning step on a file of numbers: how each is checked against numpy and scipy
        size_t z; double *x = (double *)slurp(argv[3], &z), *o = 0, p = argc > 5 ? atof(argv[5]) : 0; int n = (int)(z / 8), m = n; const char *op = argv[2]; if (!x) die("cannot read %s", argv[3]);
        if (!strcmp(op, "gauss")) o = gauss(x, n, p);
        else if (!strcmp(op, "pct")) { o = get(8); *o = pct(x, n, p); m = 1; }
        else if (!strcmp(op, "median")) { o = get(8); *o = median(x, n); m = 1; }
        else if (!strcmp(op, "sdev")) { o = get(8); *o = sdev(x, n); m = 1; }
        else if (!strcmp(op, "fn")) { o = get(n * 8 * 9); m = n * 9; for (int i = 0; i < n; i++) { double v = x[i]; o[i] = sin(v); o[n + i] = cos(v); o[2 * n + i] = exp(v); o[3 * n + i] = log(fabs(v) + 1e-9); o[4 * n + i] = log2(fabs(v) + 1e-9); o[5 * n + i] = log10(fabs(v) + 1e-12); o[6 * n + i] = pow(fabs(v), 1.5); o[7 * n + i] = pow(2, v); o[8 * n + i] = sqrt(fabs(v)); } }
        else if (!strcmp(op, "interp")) { int k = (int)x[0], q = (int)x[1]; o = get(q * 8); m = q; for (int i = 0; i < q; i++) o[i] = interp(x[2 + 2 * k + i], x + 2, x + 2 + k, k); }
        else if (!strcmp(op, "slow")) { Rng g = seeded((u64)x[0]); m = (int)x[1]; o = get(2 * m * 8 + 8); memcpy(o, slow(&g, m, x[2]), m * 8); memcpy(o + m, slow(&g, m, x[3]), m * 8); o[2 * m] = uniform(&g); m = 2 * m + 1; }
        else if (!strcmp(op, "polish")) { float *f = get(n * 4); for (int i = 0; i < n; i++) f[i] = (float)x[i]; o = polish(f, n); }
        else if (!strcmp(op, "level")) { int N = (int)x[0], nb = (int)x[1]; float *f = get((size_t)N * nb * 4); for (int i = 0; i < N * nb; i++) f[i] = (float)x[3 + i]; o = get(N * 8); m = N; level(f, N, nb, x[2] != 0, o); }
        else if (!strcmp(op, "fsum")) { o = get(8); *o = fsum(x + 1, n - 1, x[0] != 0); m = 1; }
        else if (!strcmp(op, "alive")) {
            int N = (int)x[0], K = (int)x[1]; double *pit = x + 6, *nm = pit + N, *ndd = nm + K, *nrd = ndd + K; int64_t *nd = get(K * 8); char *nr = get(K); for (int k = 0; k < K; k++) { nd[k] = (int64_t)ndd[k]; nr[k] = nrd[k] != 0; }
            Live L = alive(pit, N, nm, nd, nr, K, x[2], x[3], x[4], (long long)x[5]); o = get(4 * N * 8); m = 4 * N; memcpy(o, L.pit, N * 8); memcpy(o + N, L.loud, N * 8); memcpy(o + 2 * N, L.tilt, N * 8); memcpy(o + 3 * N, L.air, N * 8);
        } else die("no such step: %s", op);
        FILE *h = fopen(argv[4], "wb"); fwrite(o, 8, m, h); fclose(h); return 0;
    }
    if (argc > 6 && !strcmp(argv[1], "model")) {  // run one model on a file of named tensors and write what it answers: how each model is checked against Python
        Model m; load(&m, argv[2]); if (atoll(argv[3]) >= 0) seed(&m, atoll(argv[3]));
        THREADS = atoi(argv[4]); Sess *s = session(0, &m, 0); size_t n; char *b = slurp(argv[5], &n), *p = b; Feed f[40]; int nf = 0; OrtValue *o[32]; if (!b) die("cannot read %s", argv[5]);
        while (p < b + n && nf < 40) {
            char name[100]; int rank, used; long long cnt = 1, d; if (sscanf(p, "%99s %d%n", name, &rank, &used) != 2) break;
            Feed *g = &f[nf++]; memset(g, 0, sizeof *g); g->name = strdup(name); g->rank = rank; p += used;
            for (int k = 0; k < rank; k++) { sscanf(p, "%lld%n", &d, &used); p += used; g->dim[k] = d; cnt *= d; }
            p++; double *v = get(cnt * 8); memcpy(v, p, cnt * 8); g->d = v; p += cnt * 8;
        }
        run(s, f, nf, o, 0); FILE *h = fopen(argv[6], "wb");
        for (size_t i = 0; i < s->no; i++) {
            OrtTensorTypeAndShapeInfo *t; ONNXTensorElementDataType ty; size_t c; void *d;
            ok(O->GetTensorTypeAndShape(o[i], &t)); ok(O->GetTensorElementType(t, &ty)); ok(O->GetTensorShapeElementCount(t, &c)); O->ReleaseTensorTypeAndShapeInfo(t); ok(O->GetTensorMutableData(o[i], &d));
            fprintf(h, "%s %d %zu\n", s->out[i], (int)ty, c); fwrite(d, ty == ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL ? 1 : ty == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || ty == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32 ? 4 : 8, c, h);
        }
        fclose(h); printf("seeds written: %d", m.k); for (int i = 0; i < m.k; i++) printf(" (node %d)", m.idx[i]); printf("\n"); return 0;
    }
    return job(argc - 1, argv + 1);
}
