// tt: renders a .song file to a mastered WAV. Format reference: GUIDE.md
// usage: tt song.song out_dir vox_dir [--stems] [--mute a,b] [--solo a,b]
#include <dirent.h>
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdatomic.h>
#include <string.h>
#include <unistd.h>

#define SR 44100
#define BLK 32
#define PI2 6.28318530717958647692
#define MAXT 40
#define MAXP 256
#define MAXS 64
#define MAXE 40000
#define MAXKV 40

typedef struct { char k[16], v[64]; } KV;
typedef struct { KV kv[MAXKV]; int n; } Opts;
typedef struct { char id[32]; float *d; int n, lead, ch; } Vox; // ch 2: a sung line that went through the vocal chain, with its room in the file
typedef struct { char set[32], art[32]; int vel, n; float *L, *R; } Smp; // one recording: set/art-v2-1.wav
typedef struct { char name[32], kind[16]; Opts o; int line; } Track;
typedef struct { int nn; float hz[6]; int vox, len, slide; float vel, off; char on, open, throw_, back; int prob, every, roll; char art[32]; } Step;
typedef struct { char name[32]; int tr, n; Step *s; } Pat;
typedef struct { int pat; Opts o; } Use;
typedef struct { char name[32]; int bar, bars, nu; Use u[32]; char *story; } Sect;
typedef struct { int at, len; Step st; float from, lfo; } Ev;
static Smp M[2048]; static int nM; static float groove[16], accent[16]; static int seed = 1;

static Track T[MAXT]; static int nT;
static Pat P[MAXP]; static int nP;
static Sect S[MAXS]; static int nS;
static Vox V[MAXP]; static int nV;
// what finished records of each kind measure in their loud parts: dB of the whole in 20-60, 60-120, 120-500, 500-2000, 2000-8000 and 8000-16000 Hz
enum { NTONE = 4 };
static const struct { const char *name; float b[6]; } TONES[NTONE] = {{"house", {-3.3f, -5.2f, -8, -14.4f, -15.5f, -19.3f}}, {"techno", {-3.3f, -5, -9, -15, -17.8f, -23.9f}}, {"melodic", {-5.4f, -7.6f, -8, -7, -12.5f, -20.5f}}, {"heavy", {-4.4f, -9.6f, -9.5f, -7.9f, -8.9f, -16.2f}}};
static int tone = -1, live;
static float bpm = 128, swing = 50, loud = -9, mdrive = 1.2f, mpunch = 0, mceil = .86f; // punch: 0 the low end is levelled and rounded off by itself, 1 it is left its height, so the kick stands above the bass
static char title[128] = "Untitled", key[32] = "";
static int N, bars, lineno, stems;
static double spstep;
static char *outdir, *voxdir, *mute = "", *solo = "";
static int *kicks, nk;
#define LEADLOW -4.f
#define LEADPRES -5.5f
#define LEADHARSH 4.5f
#define LEADTOP -13.5f
static double *mixL, *mixR, *leadL, *leadR; static int nlead, backing; // lead tracks (lead=1) are left out when the master measures the balance, so a voice in front is not turned down to fit
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static float *heldL[MAXT], *heldR[MAXT]; static int held[MAXT], inmix; static char *evb[MAXT]; static size_t evn[MAXT]; // finished tracks, and their lines of events.tsv, wait here to go out in track order
static float peaks[MAXT][1000]; static float loudest[MAXT], rmsdb[MAXT];
static float *lfe[MAXT], frontdb[MAXT]; // each track in front: its own energy in twentieths of a second, and how it sits against the band while it sounds (dB; 99: not measured)

static void die(const char *f, ...) {
    va_list a; va_start(a, f);
    fprintf(stderr, "line %d: ", lineno); vfprintf(stderr, f, a); fputc('\n', stderr);
    va_end(a); exit(1);
}

// ---------- parsing ----------
static const char *get(const Opts *o, const char *k) {
    for (int i = o->n - 1; i >= 0; i--) if (!strcmp(o->kv[i].k, k)) return o->kv[i].v;
    return 0;
}
static float num(const Opts *o, const char *k, float d) { const char *v = get(o, k); return v ? (float)atof(v) : d; }
static void addkv(Opts *o, const char *s) {
    const char *e = strchr(s, '=');
    if (!e || e == s) die("expected key=value, got '%s'", s);
    if (o->n == MAXKV) die("too many settings");
    if (e - s > 15 || strlen(e + 1) > 63) die("setting too long: '%s'", s);
    KV *k = &o->kv[o->n++];
    memcpy(k->k, s, (size_t)(e - s)); k->k[e - s] = 0; strcpy(k->v, e + 1);
}
static void known(const Opts *o, const char *list) {
    char b[24];
    for (int i = 0; i < o->n; i++) { snprintf(b, sizeof b, " %s ", o->kv[i].k); if (!strstr(list, b)) die("unknown setting '%s'", o->kv[i].k); }
}
static float notehz(const char *s, const char **end) {
    static const int sem[7] = {9, 11, 0, 2, 4, 5, 7};
    if (*s < 'A' || *s > 'G') return 0;
    int n = sem[*s++ - 'A'];
    if (*s == '#') n++, s++; else if (*s == 'b') n--, s++;
    if (*s < '0' || *s > '8') return 0;
    int oct = *s++ - '0';
    if (end) *end = s;
    return 440.f * powf(2, (float)(n + 12 * (oct + 1) - 69) / 12.f);
}
static int findt(const char *n) { for (int i = 0; i < nT; i++) if (!strcmp(T[i].name, n)) return i; return -1; }
static int findp(const char *n) { for (int i = 0; i < nP; i++) if (!strcmp(P[i].name, n)) return i; return -1; }
static int findv(const char *n) { for (int i = 0; i < nV; i++) if (!strcmp(V[i].id, n)) return i; return -1; }
static void name(char *d, const char *s) { if (!s) die("missing name"); if (strlen(s) > 31) die("name too long: %s", s); strcpy(d, s); }

static float *readwav(const char *p, int *n, int *chans) { // 16 or 24-bit 44.1k, as written by the tools
    FILE *f = fopen(p, "rb"); if (!f) return 0;
    fseek(f, 0, SEEK_END); long z = ftell(f); rewind(f); unsigned char *b = malloc((size_t)z + 1); float *d = 0;
    if (z < 44 || fread(b, 1, (size_t)z, f) != (size_t)z || memcmp(b, "RIFF", 4)) { fclose(f); free(b); return 0; }
    fclose(f); long q = 12; int16_t ch = 1, bits = 16; uint32_t rate = SR;
    while (q + 8 <= z) {
        uint32_t c; memcpy(&c, b + q + 4, 4);
        if (!memcmp(b + q, "fmt ", 4) && q + 24 <= z) { memcpy(&ch, b + q + 10, 2); memcpy(&rate, b + q + 12, 4); memcpy(&bits, b + q + 22, 2); }
        if (!memcmp(b + q, "data", 4)) {
            if ((bits != 16 && bits != 24) || rate != SR || ch < 1 || ch > 2) break;
            if (q + 8 + (long)c > z) c = (uint32_t)(z - q - 8);
            int w = bits / 8, m = (int)(c / (uint32_t)w); d = malloc(sizeof(float) * (size_t)(m + 2)); for (int i = 0; i < m; i++) { uint32_t x = 0; memcpy((char *)&x + 4 - w, b + q + 8 + (long)w * i, (size_t)w); d[i] = (float)(int32_t)x / 2147483648.f; }
            *n = m / ch; *chans = ch; break;
        }
        q += 8 + (long)c + (c & 1);
    }
    free(b); return d;
}
static void loadvox(const char *id) {
    char p[1200]; snprintf(p, sizeof p, "%s/%s.wav", voxdir, id); if (nV == MAXP) die("too many voices");
    Vox *v = &V[nV++]; name(v->id, id); int c = 1; v->d = readwav(p, &v->n, &c); if (!v->d || c < 1 || c > 2) die("voice '%s' has not been generated", id); v->ch = c;
    snprintf(p, sizeof p, "%s/%s.lead", voxdir, id); FILE *f = fopen(p, "r"); if (f) { if (fscanf(f, "%d", &v->lead) != 1 || v->lead < 0) v->lead = 0; fclose(f); }
}
static int cmps(const void *a, const void *b) { const Smp *x = a, *y = b; int c = strcmp(x->set, y->set); if (!c) c = strcmp(x->art, y->art); return c ? c : x->vel - y->vel; }
static void loadset(const char *set) {
    for (int i = 0; i < nM; i++) if (!strcmp(M[i].set, set)) return;
    if (!set || strlen(set) > 31 || strchr(set, '/') || strchr(set, '.')) die("bad sound set name");
    char dir[256]; snprintf(dir, sizeof dir, "sounds/%s", set); DIR *d = opendir(dir); if (!d) die("no sound set '%s': see ./nightingale sounds", set);
    char fn[300][64]; int nf = 0; for (struct dirent *e; (e = readdir(d));) { size_t l = strlen(e->d_name); if (l > 8 && l < 64 && !strcmp(e->d_name + l - 4, ".wav") && nf < 300) strcpy(fn[nf++], e->d_name); }
    closedir(d); qsort(fn, (size_t)nf, 64, (int (*)(const void *, const void *))strcmp);
    for (int i = 0; i < nf; i++) {
        char *v = 0; for (char *q = fn[i]; (q = strstr(q, "-v")); q++) v = q; if (!v || v - fn[i] > 31) continue;
        if (nM == 2048) die("too many recordings"); Smp *m = &M[nM]; strcpy(m->set, set); memcpy(m->art, fn[i], (size_t)(v - fn[i])); m->art[v - fn[i]] = 0; m->vel = atoi(v + 2);
        char p[400]; snprintf(p, sizeof p, "%s/%s", dir, fn[i]); int c = 1; float *x = readwav(p, &m->n, &c); if (!x) die("cannot read %s", p);
        if (c == 1) m->L = m->R = x; else { m->L = malloc(4 * (size_t)(m->n + 1)); m->R = malloc(4 * (size_t)(m->n + 1)); for (int k = 0; k < m->n; k++) { m->L[k] = x[2 * k]; m->R[k] = x[2 * k + 1]; } free(x); }
        nM++;
    }
    qsort(M, (size_t)nM, sizeof(Smp), cmps); for (int i = 0; i < nM; i++) if (!strcmp(M[i].set, set)) return; die("sound set '%s' is empty", set);
}
static int hasart(const char *set, const char *art) { for (int i = 0; i < nM; i++) if (!strcmp(M[i].set, set) && !strcmp(M[i].art, art)) return 1; return 0; }
// playable instruments: sounds named after their MIDI note, n57-v1-1.wav
static int keyof_(const Smp *m) { return m->art[0] == 'n' && m->art[1] >= '0' && m->art[1] <= '9' ? atoi(m->art + 1) : 0; }
static int haskeys(const char *set) { for (int i = 0; i < nM; i++) if (!strcmp(M[i].set, set) && keyof_(&M[i])) return 1; return 0; }
// what can follow a note or a name: ! ? ~ ^ < %50 /4 :3 @2.5
static void suffix(const char *q, Step *s, const char *tok) {
    while (*q) {
        char c = *q++; char *e = (char *)q;
        if (c == '!') s->vel *= 1.3f; else if (c == '?') s->vel *= .5f; else if (c == '~') s->slide = 1; else if (c == '^') s->throw_ = 1; else if (c == '<') s->back = 1;
        else if (c == '%') s->prob = (int)strtol(q, &e, 10); else if (c == '/') s->every = (int)strtol(q, &e, 10); else if (c == ':') s->roll = (int)strtol(q, &e, 10); else if (c == '@') s->off = strtof(q, &e);
        else die("cannot read '%s'", tok);
        if (strchr("%/:@", c) && e == q) die("'%s' needs a number after %c", tok, c);
        q = e;
    }
    if (s->roll > 16 || s->roll < 0) die("roll must be 2-16 in '%s'", tok);
}

static void pattern(char *body, Pat *p) {
    p->s = calloc(1024, sizeof(Step)); p->n = 0;
    int isvox = !strcmp(T[p->tr].kind, "vox"), iskit = !strcmp(T[p->tr].kind, "kit"), grid = !isvox; const char *set = get(&T[p->tr].o, "set");
    for (char *c = body; *c; c++) if (!strchr("xXgor.| \t", *c)) grid = 0;
    if (grid) {
        for (char *c = body; *c; c++) {
            if (strchr("| \t", *c)) continue;
            if (p->n == 1024) die("pattern too long");
            Step *s = &p->s[p->n++]; s->len = 1;
            if (*c != '.') { s->on = 1; s->open = *c == 'o'; s->vel = *c == 'X' ? 1.2f : *c == 'g' ? .4f : .85f; if (*c == 'r') s->prob = 50; if (iskit) { const char *a = get(&T[p->tr].o, "art"); if (!a) a = *c == 'o' ? "open" : "hit"; if (!hasart(set, a)) die("set '%s' has no '%s': name the sounds instead of x", set, a); strcpy(s->art, a); } }
        }
        if (!strcmp(T[p->tr].kind, "synth") || !strcmp(T[p->tr].kind, "keys")) for (int i = 0; i < p->n; i++) if (p->s[i].on) die("synth and keys patterns need notes such as A2, not x");
    } else {
        int last = -1;
        for (char *t = strtok(body, " \t|"); t; t = strtok(0, " \t|")) {
            int rep = 1; char *m = strrchr(t, '*');
            if (m && m != t) { rep = atoi(m + 1); *m = 0; if (rep < 1) die("bad repeat"); }
            while (rep--) {
                if (p->n == 1024) die("pattern longer than 64 bars");
                Step *s = &p->s[p->n]; s->len = 1;
                if (!strcmp(t, "_")) { if (last >= 0) p->s[last].len = p->n - last + 1; }
                else if (!strcmp(t, ".")) last = -1;
                else if (isvox || iskit) {
                    char id[64]; size_t l = strspn(t, "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"); if (!l || l > 31) die("cannot read '%s'", t);
                    memcpy(id, t, l); id[l] = 0; s->vel = .85f; suffix(t + l, s, t);
                    if (isvox) { s->vox = findv(id); if (s->vox < 0) die("no voice line called '%s'", id); } else { if (!hasart(set, id)) die("set '%s' has no sound '%s'", set, id); strcpy(s->art, id); }
                    s->on = 1; last = p->n;
                } else {
                    const char *q = t; s->vel = .85f;
                    for (;;) {
                        float h = notehz(q, &q);
                        if (h <= 0) die("bad note '%s' (use A2, C#3, A2+C3+E3, . or _)", t);
                        if (s->nn == 6) die("max 6 notes in a chord");
                        s->hz[s->nn++] = h; if (*q != '+') break; q++;
                    }
                    suffix(q, s, t); s->on = 1; last = p->n;
                }
                p->n++;
            }
        }
    }
    if (!p->n || p->n % 4) die("pattern '%s' has %d steps; use a multiple of 16 (one bar)", p->name, p->n);
}

static const char *TK = " gain level lead pan hp lp drive duck rel width rev size dly dtime dfb tune decay open tone punch click snap len hum "
    "wave uni det sub cut res env fd a d s r fm ratio lfo lfoamt glide gate noise "
    "set pitch vary loose push drift crush wow back loop trigger art strum ";
static void section(char *body, Sect *s) {
    for (char *t = strtok(body, " \t"); t; t = strtok(0, " \t")) {
        if (s->nu == 32) die("too many patterns in a section");
        Use *u = &s->u[s->nu++]; char *b = strchr(t, '[');
        if (b) {
            char *e = strrchr(b, ']'); if (!e) die("missing ] (no spaces inside [ ])");
            *b++ = 0; *e = 0;
            while (b && *b) { char *c = strchr(b, ','); if (c) *c++ = 0; addkv(&u->o, b); b = c; }
            known(&u->o, " gain lp hp cut rev dly lfo on from to gap swap ");
        }
        u->pat = findp(t); if (u->pat < 0) die("no pattern called '%s'", t);
    }
}
static char stn[MAXS][32], *stt[MAXS]; static int nst;
static void parse(const char *fn) {
    FILE *f = fopen(fn, "r"); if (!f) die("cannot open %s", fn);
    static char l[16384];
    while (fgets(l, sizeof l, f)) {
        lineno++;
        if (!strchr(l, '\n') && !feof(f)) die("line too long");
        l[strcspn(l, "\r\n")] = 0;
        char *p = l + strspn(l, " \t"); if (!*p || *p == '#') continue;
        char *w = p; p += strcspn(p, " \t"); if (*p) *p++ = 0; p += strspn(p, " \t");
        if (!strcmp(w, "title")) snprintf(title, sizeof title, "%s", p);
        else if (!strcmp(w, "key")) snprintf(key, sizeof key, "%s", p);
        else if (!strcmp(w, "bpm")) { bpm = (float)atof(p); if (!(bpm >= 60 && bpm <= 220)) die("bpm must be 60-220"); }
        else if (!strcmp(w, "swing")) { swing = (float)atof(p); if (!(swing >= 50 && swing <= 75)) die("swing must be 50-75"); }
        else if (!strcmp(w, "seed")) seed = atoi(p);
        else if (!strcmp(w, "groove") || !strcmp(w, "accent")) { float *g = *w == 'g' ? groove : accent; int n = 0; for (char *t = strtok(p, " \t|"); t; t = strtok(0, " \t|")) { if (n == 16) die("%s takes 16 numbers", w); g[n++] = (float)atof(t); } if (n != 16) die("%s takes 16 numbers, one per step", w); }
        else if (!strcmp(w, "master")) {
            Opts o = {0}; for (char *t = strtok(p, " \t"); t; t = strtok(0, " \t")) addkv(&o, t);
            known(&o, " loud drive tone punch ceil "); loud = num(&o, "loud", loud); mpunch = num(&o, "punch", mpunch); if (!(mpunch >= 0 && mpunch <= 1)) die("punch must be 0-1"); { float c = num(&o, "ceil", 1); if (c != 1) { if (!(c >= -3 && c <= 0)) die("ceil must be -3 to 0"); mceil = powf(10, c / 20); } } /* ceil: the highest peak, between the samples too, in dB under full scale: -1.3 unless given */ { const char *q = get(&o, "tone"); tone = -1; if (q) { for (int i = 0; i < NTONE; i++) if (!strcmp(q, TONES[i].name)) tone = i; if (tone < 0) die("tone is house, techno, melodic or heavy"); } } mdrive = num(&o, "drive", mdrive);
            if (!(loud >= -24 && loud <= -5)) die("loud must be -24 to -5"); if (!(mdrive >= .1f && mdrive <= 6)) die("drive must be 0.1-6");
        } else if (!strcmp(w, "voice") || !strcmp(w, "sing") || !strcmp(w, "chant")) { // a recording of a person, or a line sung or chanted from the text after the | (the command file makes all three into vox_dir/NAME.wav before the render)
            char *t = strtok(p, " \t"); if (!t) die("%s needs a name", w); if (findv(t) >= 0) die("duplicate voice '%s'", t); loadvox(t); }
        else if (!strcmp(w, "track")) {
            if (nT == MAXT) die("too many tracks");
            Track *t = &T[nT]; t->line = lineno; name(t->name, strtok(p, " \t")); if (findt(t->name) >= 0) die("duplicate track '%s'", t->name);
            char *k = strtok(0, " \t"); if (!k || strlen(k) > 15) die("track needs a kind"); strcpy(t->kind, k);
            char kb[24]; snprintf(kb, sizeof kb, " %s ", k);
            if (!strstr(" kick hat clap snare perc shaker ride crash riser down impact synth vox kit keys ", kb)) die("unknown track kind '%s'", k);
            for (char *q = strtok(0, " \t"); q; q = strtok(0, " \t")) addkv(&t->o, q);
            known(&t->o, TK); if (!strcmp(k, "kit") || !strcmp(k, "keys")) { const char *z = get(&t->o, "set"); if (!z) die("%s tracks need set=NAME", k); loadset(z); if (*k == 'k' && k[1] == 'e' && !haskeys(z)) die("'%s' is not a playable instrument", z); } nT++;
        } else if (!strcmp(w, "pattern")) {
            if (nP == MAXP) die("too many patterns");
            Pat *q = &P[nP]; char *t = p + strcspn(p, " \t"); if (*t) *t++ = 0; t += strspn(t, " \t");
            char *b = t + strcspn(t, " \t"); if (*b) *b++ = 0;
            name(q->name, p); if (findp(p) >= 0) die("duplicate pattern '%s'", p);
            q->tr = findt(t); if (q->tr < 0) die("no track called '%s'", t);
            pattern(b, q); nP++;
        } else if (!strcmp(w, "section")) {
            if (nS == MAXS) die("too many sections");
            Sect *s = &S[nS]; char *b = p + strcspn(p, " \t"); if (*b) *b++ = 0; name(s->name, p);
            s->bars = (int)strtol(b, &b, 10); if (s->bars < 1 || s->bars > 256) die("section needs a length in bars");
            s->bar = bars; bars += s->bars; section(b, s); nS++;
        } else if (!strcmp(w, "story")) { // story SECTION | what happens here
            char *b = strchr(p, '|'); if (!b) die("write it as: story SECTION | what happens"); *b++ = 0; p[strcspn(p, " \t")] = 0; if (nst == MAXS) die("too many story lines");
            name(stn[nst], p); b += strspn(b, " \t"); stt[nst++] = strdup(b);
        } else die("unknown command '%s'", w);
    }
    fclose(f);
    if (!nS) die("the song has no sections");
    for (int k = 0; k < nst; k++) { int hit = 0; for (int i = 0; i < nS; i++) if (!strcmp(S[i].name, stn[k])) { S[i].story = stt[k]; hit = 1; } if (!hit) die("story for '%s', but there is no such section", stn[k]); }
}

// ---------- dsp ----------
typedef struct { float a, b; } Svf;
typedef struct { float g, k, a1, a2, a3; } Cf;
static Cf cf(float hz, float q) {
    Cf c; if (hz > 20000) hz = 20000; if (hz < 10) hz = 10;
    c.g = tanf((float)(PI2 / 2) * hz / SR); c.k = 1 / q; c.a1 = 1 / (1 + c.g * (c.g + c.k)); c.a2 = c.g * c.a1; c.a3 = c.g * c.a2; return c;
}
// lp, bp and hp from one tick
static inline float svf(Svf *s, const Cf *c, float x, float *bp, float *hp) {
    float v3 = x - s->b, v1 = c->a1 * s->a + c->a2 * v3, v2 = s->b + c->a2 * s->a + c->a3 * v3;
    s->a = 2 * v1 - s->a; s->b = 2 * v2 - s->b;
    if (bp) *bp = v1; if (hp) *hp = x - c->k * v1 - v2;
    return v2;
}
static inline float rnd(uint32_t *s) { *s ^= *s << 13; *s ^= *s >> 17; *s ^= *s << 5; return (float)(int32_t)*s * 4.6566e-10f; }
static inline float blep(float t, float dt) {
    if (t < dt) { t /= dt; return t + t - t * t - 1; }
    if (t > 1 - dt) { t = (t - 1) / dt; return t * t + t + t + 1; }
    return 0;
}
typedef struct { float *L, *R, *g, *lp, *hp, *cut, *rev, *dly; } Bus;
static inline void put(Bus *b, int i, float l, float r) { if (i >= 0 && i < N) { b->L[i] += l; b->R[i] += r; } }

static void drum(const Track *t, Bus *b, const Ev *e, uint32_t *rs) {
    const Opts *o = &t->o; const char *k = t->kind; int at = e->at; float v = e->st.vel;
    float tune = e->st.nn ? e->st.hz[0] : num(o, "tune", 0), hum = num(o, "hum", .12f), va = num(o, "vary", *k == 'k' && k[1] == 'i' ? 0 : .2f); v *= 1 + hum * rnd(rs);
    float vd = powf(2, va * rnd(rs) * .5f), vt = powf(2, va * rnd(rs) * .35f); if (tune > 0) tune *= powf(2, va * rnd(rs) * .06f);
    if (!strcmp(k, "kick")) {
        float f0 = tune > 0 ? tune : 50, dec = num(o, "decay", .28f), pu = num(o, "punch", 1), cl = num(o, "click", .3f), sn = num(o, "snap", .028f);
        int n = (int)((dec * 5 + .05f) * SR); double ph = 0; Svf z = {0}; Cf c = cf(3500, .7f);
        for (int i = 0; i < n; i++) {
            float x = (float)i / SR; ph += (f0 + pu * (150 * expf(-x / sn) + 900 * expf(-x / .0035f))) / SR;
            float am = x < .06f ? 1 : expf(-(x - .06f) / dec), h; svf(&z, &c, rnd(rs), 0, &h);
            float y = sinf((float)(PI2 * (ph - floor(ph)))) * am + h * cl * expf(-x / .004f);
            float fade = i < 20 ? i / 20.f : i > n - 400 ? (n - i) / 400.f : 1; y = tanhf(1.5f * y) * v * fade * .9f; put(b, at + i, y, y);
        }
    } else if (!strcmp(k, "hat") || !strcmp(k, "ride") || !strcmp(k, "crash") || !strcmp(k, "shaker")) {
        static const float ra[6] = {205.3f, 304.4f, 369.6f, 522.7f, 540, 800};
        int hat = *k == 'h', sh = *k == 's', cr = *k == 'c';
        float dec = e->st.open ? num(o, "open", .16f) : num(o, "decay", hat ? .028f : sh ? .035f : cr ? .9f : .3f); dec *= vd;
        float tone = num(o, "tone", hat ? 8000 : sh ? 6000 : cr ? 4500 : 5500) * vt, mt = num(o, "snap", sh ? 0 : hat ? .45f : .5f), tr = tune > 0 ? tune : 1, w = num(o, "width", .3f);
        int n = (int)(dec * 6 * SR); float p[6]; Svf z1 = {0}, z2 = {0}, y1 = {0}, y2 = {0}; Cf c = cf(tone, .8f); for (int j = 0; j < 6; j++) p[j] = fabsf(rnd(rs));
        for (int i = 0; i < n; i++) {
            float x = (float)i / SR, m = 0; for (int j = 0; j < 6; j++) { p[j] += ra[j] * tr * 8 / SR; p[j] -= floorf(p[j]); m += p[j] < .5f ? 1 : -1; }
            float c0 = rnd(rs), sd = rnd(rs) * w, h1, h2, l;
            float am = (sh ? fminf(1, x / .012f) : fminf(1, x * 3000)) * expf(-x / dec) * (i > n - 300 ? (n - i) / 300.f : 1) * v * .42f;
            svf(&z1, &c, m * mt * .4f + (c0 + sd) * (1 - mt * .5f), 0, &h1); svf(&z2, &c, h1, 0, &l);
            svf(&y1, &c, m * mt * .4f + (c0 - sd) * (1 - mt * .5f), 0, &h2); svf(&y2, &c, h2, 0, &h2); put(b, at + i, l * am, h2 * am);
        }
    } else if (!strcmp(k, "clap") || !strcmp(k, "snare")) {
        int cl = *k == 'c'; float dec = num(o, "decay", cl ? .11f : .13f) * vd, tone = num(o, "tone", cl ? 1500 : 2600) * vt, w = num(o, "width", .5f), f = tune > 0 ? tune : 185, pn = num(o, "punch", 1);
        int n = (int)((dec * 6 + .04f) * SR); Svf a1 = {0}, a2 = {0}, h1 = {0}, h2 = {0}; Cf c = cf(tone, cl ? 1.1f : .6f), hc = cf(cl ? 600 : 300, .7f); double ph = 0;
        for (int i = 0; i < n; i++) {
            float x = (float)i / SR, am;
            if (cl) am = x < .010f ? expf(-x / .003f) : x < .021f ? expf(-(x - .010f) / .003f) : x < .031f ? expf(-(x - .021f) / .003f) : expf(-(x - .031f) / dec) * .9f;
            else am = expf(-x / dec);
            float c0 = rnd(rs), sd = rnd(rs) * w, bl, br, l = svf(&a1, &c, c0 + sd, &bl, 0), r = svf(&a2, &c, c0 - sd, &br, 0);
            l = bl * 1.2f + (c0 + sd - l) * .22f; r = br * 1.2f + (c0 - sd - r) * .22f; svf(&h1, &hc, l, 0, &l); svf(&h2, &hc, r, 0, &r);
            float tn = 0; if (!cl) { ph += f * (1 + .9f * expf(-x / .012f)) / SR; tn = (sinf((float)(PI2 * ph)) + .4f * sinf((float)(PI2 * ph * 1.78))) * expf(-x / .075f) * .75f * pn; }
            float g = v * .7f * (i > n - 300 ? (n - i) / 300.f : 1); put(b, at + i, tanhf(l * am + tn) * g, tanhf(r * am + tn) * g);
        }
    } else if (!strcmp(k, "perc")) {
        float f = tune > 0 ? tune : 320, dec = num(o, "decay", .07f) * vd, pu = num(o, "punch", .5f), nz = num(o, "noise", .15f), ra = num(o, "ratio", 1.5f), fm = num(o, "fm", .6f);
        int n = (int)(dec * 6 * SR); double ph = 0;
        for (int i = 0; i < n; i++) {
            float x = (float)i / SR; ph += f * (1 + pu * expf(-x / .009f)) / SR; float en = expf(-x / dec);
            float y = sinf((float)(PI2 * ph) + fm * en * sinf((float)(PI2 * ph * ra))) * en + rnd(rs) * nz * expf(-x / .006f);
            y *= v * .7f * fminf(1, i / 30.f) * (i > n - 200 ? (n - i) / 200.f : 1); put(b, at + i, y, y);
        }
    } else { // riser, down, impact: len is in bars
        int up = *k == 'r', im = *k == 'i'; float len = num(o, "len", im ? 2 : 4); int n = (int)(len * 16 * spstep); if (at + n > N) n = N - at;
        Svf z1 = {0}, z2 = {0}; Cf c = cf(400, 1.5f); double ph = 0; float mt = num(o, "tone", 1);
        for (int i = 0; i < n; i++) {
            float x = (float)i / n, q = up ? x : 1 - x, l, r; if (!(i % BLK)) c = cf((im ? 180 : 300) * powf(im ? 12 : 36, q * mt), 1.4f);
            float nl = rnd(rs), nr = rnd(rs); svf(&z1, &c, nl, &l, 0); svf(&z2, &c, nr, &r, 0);
            float am = up ? x * x * (i > n - 600 ? (n - i) / 600.f : 1) : q * q * q * fminf(1, i / 60.f), bo = 0;
            if (im) { ph += (38 + 60 * expf(-(float)i / SR / .05f)) / SR; bo = sinf((float)(PI2 * (ph - floor(ph)))) * expf(-(float)i / SR / .5f) * 1.1f; }
            put(b, at + i, (l * am * .5f + bo) * v, (r * am * .5f + bo) * v);
        }
    }
}

static void synth(const Track *t, Bus *b, const Ev *e, uint32_t *rs) {
    const Opts *o = &t->o; const char *wv = get(o, "wave"); if (!wv) wv = "saw";
    int w = !strcmp(wv, "saw") ? 0 : !strcmp(wv, "square") ? 1 : !strcmp(wv, "sine") ? 2 : !strcmp(wv, "tri") ? 3 : !strcmp(wv, "fm") ? 4 : -1;
    lineno = t->line; if (w < 0) die("wave must be saw, square, sine, tri or fm");
    int uni = (int)num(o, "uni", 1); if (uni < 1) uni = 1; if (uni > 7) uni = 7;
    float det = num(o, "det", 12), sub = num(o, "sub", 0), cut = num(o, "cut", 2000) * powf(2, num(o, "vary", .12f) * rnd(rs)), res = num(o, "res", .2f), env = num(o, "env", 2), fd = num(o, "fd", .12f);
    float A = num(o, "a", .003f), D = num(o, "d", .2f), Su = num(o, "s", .7f), R = num(o, "r", .06f), fm = num(o, "fm", 1.5f), ra = num(o, "ratio", 1), gl = num(o, "glide", .05f), wd = num(o, "width", .6f), nz = num(o, "noise", 0);
    float lr = e->lfo > 0 ? e->lfo : num(o, "lfo", 0), la = num(o, "lfoamt", 2); if (res > .97f) res = .97f; if (A < .0005f) A = .0005f; if (D < .001f) D = .001f; if (R < .002f) R = .002f; if (fd < .001f) fd = .001f;
    int on = (int)(e->len * num(o, "gate", .92f)), n = on + (int)(R * 5 * SR); float q = .6f / (1 - res);
    for (int m = 0; m < e->st.nn; m++) {
        float p[7], pp[7][2], hz = e->st.hz[m], from = e->from > 0 ? e->from : hz, sp = 0, f[7], lv = 0; Svf z[4] = {{0}}; Cf c = {0}; double mp = 0;
        for (int u = 0; u < uni; u++) { p[u] = uni > 1 ? fabsf(rnd(rs)) : 0; float s = uni > 1 ? 2.f * u / (uni - 1) - 1 : 0, a = (.5f + .5f * s * wd) * (float)(PI2 / 4); pp[u][0] = cosf(a); pp[u][1] = sinf(a); f[u] = powf(2, s * det / 1200); }
        float am = e->st.vel * .5f / sqrtf((float)uni) / sqrtf((float)e->st.nn);
        for (int i = 0; i < n && e->at + i < N; i++) {
            float x = (float)i / SR;
            if (!(i % 16)) { hz = e->st.hz[m] * powf(from / e->st.hz[m], expf(-x / gl * 3));
                float oc = env * expf(-x / fd) * (.6f + .4f * e->st.vel); if (lr > 0) oc += la * (-.5f - .5f * cosf((float)(PI2 * i / (lr * spstep))));
                c = cf(cut * powf(2, oc) * b->cut[(e->at + i) / BLK], q); }
            float l = 0, r = 0;
            for (int u = 0; u < uni; u++) {
                float dt = hz * f[u] / SR, y; p[u] += dt; if (p[u] >= 1) p[u] -= 1;
                if (w == 0) y = 2 * p[u] - 1 - blep(p[u], dt);
                else if (w == 1) { float h = p[u] + .5f; if (h >= 1) h -= 1; y = (p[u] < .5f ? 1 : -1) + blep(p[u], dt) - blep(h, dt); }
                else if (w == 2) y = sinf((float)PI2 * p[u]);
                else if (w == 3) y = 4 * fabsf(p[u] - .5f) - 1;
                else { if (!u) { mp += hz * ra / SR; mp -= floor(mp); } y = sinf((float)PI2 * p[u] + fm * (.25f + .75f * expf(-x / fd)) * sinf((float)(PI2 * mp))); }
                l += y * pp[u][0]; r += y * pp[u][1];
            }
            if (nz > 0) { float k = rnd(rs) * nz; l += k; r += k; }
            float d; l = svf(&z[0], &c, l, 0, 0); l = svf(&z[1], &c, l, &d, 0); r = svf(&z[2], &c, r, 0, 0); r = svf(&z[3], &c, r, &d, 0);
            if (sub > 0) { sp += hz / SR; if (sp >= 1) sp -= 1; float y = sinf((float)PI2 * sp) * sub * sqrtf((float)uni); l += y; r += y; }
            float g = i < on ? (x < A ? x / A : Su + (1 - Su) * expf(-(x - A) / D)) : lv * expf(-(float)(i - on) / SR / R); if (i < on) lv = g;
            if (i > n - 200) g *= (n - i) / 200.f;
            put(b, e->at + i, l * g * am, r * g * am);
        }
    }
}

static void voxhit(const Track *t, Bus *b, const Ev *e) {
    const Vox *v = &V[e->st.vox]; int s0 = (int)(e->st.off * spstep), n = v->n - s0, st = e->st.len > 1 || e->st.roll > 1 || e->st.off > 0 ? e->len : 0; if (n <= 0) return; if (st && st < n) n = st;
    float w = num(&t->o, "width", 0), r = powf(2, num(&t->o, "pitch", 0) / 12); int m = (int)(n / r);
    if (v->ch == 2) { // already stereo: played as it is
        for (int i = 0; i < m; i++) {
            float g = e->st.vel * fminf(1, i / 90.f) * (i > m - 500 ? (m - i) / 500.f : 1), q = i * r, l = 0, rr = 0; if (e->st.back) q = n - 1 - q; q += s0; int j = (int)floorf(q); float f = q - j;
            if (j >= s0 && j + 1 < v->n && j < s0 + n) { l = v->d[2 * j] + f * (v->d[2 * j + 2] - v->d[2 * j]); rr = v->d[2 * j + 1] + f * (v->d[2 * j + 3] - v->d[2 * j + 1]); }
            put(b, e->at - (e->st.off > 0 ? 0 : (int)(v->lead / r)) + i, l * g, rr * g);
        }
        return;
    }
    for (int i = 0; i < m; i++) {
        float x[3], g = e->st.vel * fminf(1, i / 90.f) * (i > m - 500 ? (m - i) / 500.f : 1); double w0 = sin(PI2 * .7 * i / SR) * 90; int lag[3] = {0, (int)(800 + w0), (int)(1150 - w0)};
        for (int k = 0; k < (w > 0 ? 3 : 1); k++) { float q = (i - lag[k]) * r; if (e->st.back) q = n - 1 - q; q += s0; int j = (int)floorf(q); x[k] = j >= s0 && j + 1 < v->n && j < s0 + n ? v->d[j] + (q - j) * (v->d[j + 1] - v->d[j]) : 0; }
        put(b, e->at - (e->st.off > 0 ? 0 : (int)(v->lead / r)) + i, (x[0] + (w > 0 ? x[1] * w : 0)) * g, (x[0] + (w > 0 ? x[2] * w : 0)) * g);
    }
}
// recordings: pick the take whose loudness fits the hit, and never the same one twice in a row
static void kithit(const Track *t, Bus *b, const Ev *e, uint32_t *rs, int *last) {
    const Opts *o = &t->o; const char *set = get(o, "set"); float v = e->st.vel * (1 + num(o, "hum", .12f) * rnd(rs)); int lo = -1, hi = -1, mx = 0;
    for (int i = 0; i < nM; i++) if (!strcmp(M[i].set, set) && !strcmp(M[i].art, e->st.art)) { if (lo < 0) lo = i; hi = i; if (M[i].vel > mx) mx = M[i].vel; }
    if (lo < 0) return; int want = (int)ceilf(fminf(1, v / 1.05f) * mx), c[64], nc = 0, bd = 99; if (want < 1) want = 1;
    for (int i = lo; i <= hi; i++) if (abs(M[i].vel - want) < bd) bd = abs(M[i].vel - want);
    for (int i = lo; i <= hi && nc < 64; i++) if (abs(M[i].vel - want) == bd && (i != *last || lo == hi)) c[nc++] = i;
    if (!nc) c[nc++] = lo; int k = c[(int)(fabsf(rnd(rs)) * .999f * nc)]; *last = k; const Smp *m = &M[k];
    float va = num(o, "vary", .2f), dec = num(o, "decay", 0) * powf(2, va * rnd(rs) * .4f); double r = pow(2, (num(o, "pitch", 0) + va * rnd(rs) * .5) / 12), q = e->st.off * spstep; int loop = num(o, "loop", 0) > 0, back = e->st.back || num(o, "back", 0) > 0;
    int n = loop ? e->len : (int)((m->n - q) / r); if (!loop && (e->st.len > 1 || e->st.roll > 1 || e->st.off > 0) && e->len < n) n = e->len; if (dec > 0 && dec * 7 * SR < n) n = (int)(dec * 7 * SR); if (n < 2) return;
    int f = n < 1000 ? n / 4 : loop ? n / 8 : 300, a = loop ? f : e->st.off > 0 ? 60 : 8;
    for (int i = 0; i < n; i++) {
        double z = q + i * r; if (loop) z = fmod(z, m->n - 2.0); if (back) z = m->n - 2 - z; int j = (int)z; if (j < 0 || j + 1 >= m->n) continue; float u = (float)(z - j), g = v * (dec > 0 ? expf(-(float)i / SR / dec) : 1) * fminf(1, (float)i / a) * (i > n - f ? (float)(n - i) / f : 1);
        put(b, e->at + i, (m->L[j] + u * (m->L[j + 1] - m->L[j])) * g, (m->R[j] + u * (m->R[j + 1] - m->R[j])) * g);
    }
}

// a recorded instrument: nearest note, the layer that fits the touch, fingers that never land quite together
static void keyhit(const Track *t, Bus *b, const Ev *e, uint32_t *rs) {
    const Opts *o = &t->o; const char *set = get(o, "set"); float rel = num(o, "r", .3f) * SR, st = num(o, "strum", 9) * .001f * SR, va = num(o, "vary", .2f);
    for (int k = 0; k < e->st.nn; k++) {
        float hz = e->st.hz[k] * powf(2, num(o, "pitch", 0) / 12), nt = 69 + 12 * log2f(hz / 440), best = 999, v = e->st.vel * (1 + num(o, "hum", .12f) * rnd(rs)); int mx = 0, at = e->at + (k ? (int)(st * (k * .5f + fabsf(rnd(rs)))) : 0); const Smp *m = 0;
        for (int i = 0; i < nM; i++) if (!strcmp(M[i].set, set) && M[i].vel > mx) mx = M[i].vel;
        int want = (int)ceilf(fminf(1, v / 1.05f) * mx); if (want < 1) want = 1;
        for (int i = 0; i < nM; i++) if (!strcmp(M[i].set, set) && keyof_(&M[i])) { float d = fabsf(keyof_(&M[i]) - nt) + 20.f * abs(M[i].vel - want); if (d < best) { best = d; m = &M[i]; } }
        if (!m) return; double r = pow(2, (nt - keyof_(m)) / 12); int on = e->len, n = (int)((m->n - 2) / r); if (on + rel * 5 < n) n = (int)(on + rel * 5); float lz = 0, rz = 0, a = 1 - expf(-(float)PI2 * 9000 * powf(2, va * rnd(rs)) * (.5f + v * .5f) / SR);
        for (int i = 0; i < n; i++) {
            double z = i * r; int j = (int)z; float u = (float)(z - j), g = v * (i < on ? 1 : expf(-(i - on) / rel)) * (i > n - 400 ? (n - i) / 400.f : 1);
            lz += a * (m->L[j] + u * (m->L[j + 1] - m->L[j]) - lz); rz += a * (m->R[j] + u * (m->R[j + 1] - m->R[j]) - rz); put(b, at + i, lz * g, rz * g);
        }
    }
}

static void reverb(Bus *b, float size) {
    static const int d0[8] = {1557, 1867, 2153, 2467, 2797, 3109, 3371, 3739};
    float *ln[8], z[8] = {0}, fb[8]; int d[8], q[8] = {0}; float pd[2048] = {0}, hl = 0, hr = 0;
    for (int j = 0; j < 8; j++) { d[j] = (int)(d0[j] * (.6f + .5f * size)); ln[j] = calloc((size_t)d[j], 4); fb[j] = powf(10, -3.f * d[j] / SR / (.35f + 1.6f * size)); }
    for (int i = 0; i < N; i++) {
        float s = b->rev[i / BLK], in = (b->L[i] + b->R[i]) * .5f * s; float x = pd[i & 1023]; pd[i & 1023] = in;
        float o[8], sum = 0; for (int j = 0; j < 8; j++) { float y = ln[j][q[j]]; z[j] += .55f * (y - z[j]); o[j] = z[j] * fb[j]; sum += o[j]; }
        for (int j = 0; j < 8; j++) { ln[j][q[j]] = o[j] - sum * .25f + (j & 1 ? -x : x) + 1e-18f; if (++q[j] == d[j]) q[j] = 0; }
        float l = (o[0] - o[2] + o[4] - o[6]) * .7f, r = (o[1] - o[3] + o[5] - o[7]) * .7f;
        hl += .03f * (l - hl); hr += .03f * (r - hr); b->L[i] += l - hl; b->R[i] += r - hr;
    }
    for (int j = 0; j < 8; j++) free(ln[j]);
}
static void echo(Bus *b, float steps, float fb) {
    int d = (int)(steps * spstep), q = 0; if (d < 64) d = 64; float *l = calloc((size_t)d, 4), *r = calloc((size_t)d, 4), lz = 0, rz = 0, lh = 0, rh = 0; if (fb > .9f) fb = .9f;
    for (int i = 0; i < N; i++) {
        float s = b->dly[i / BLK], x = (b->L[i] + b->R[i]) * .5f * s, a = l[q], c = r[q];
        lz += .35f * (a - lz); rz += .35f * (c - rz); lh += .04f * (lz - lh); rh += .04f * (rz - rh);
        l[q] = x + (rz - rh) * fb + 1e-18f; r[q] = (lz - lh) * (fb > 0 ? 1 : 0); if (++q == d) q = 0;
        b->L[i] += lz - lh; b->R[i] += rz - rh;
    }
    free(l); free(r);
}

static void range(const char *v, float *a, float *z) { char *e; *a = *z = strtof(v, &e); if (*e == '>') *z = strtof(e + 1, 0); }
static int listed(const char *l, const char *n) { char a[2100], b[40]; snprintf(a, sizeof a, ",%s,", l); snprintf(b, sizeof b, ",%s,", n); return strstr(a, b) != 0; }
static int inbar(const Opts *o, int bar) { // bar is zero-based in the section
    const char *v = get(o, "on"); if (v) { int a = atoi(v), m = 0; const char *s = strchr(v, '/'); if (s) m = atoi(s + 1); if (m < 1 || a < 1) return 0; if (bar % m != a - 1) return 0; }
    return bar + 1 >= (int)num(o, "from", 1) && bar + 1 <= (int)num(o, "to", 100000);
}
static uint32_t hash(uint32_t a, uint32_t b, uint32_t c) { uint32_t h = a * 374761393u + b * 668265263u + c * 2246822519u + (uint32_t)seed * 3266489917u; h = (h ^ h >> 13) * 1274126177u; h ^= h >> 16; h *= 2654435761u; return h ^ h >> 15; }
static float unit(uint32_t h) { return (float)(h >> 8) / 16777216.f; }
static double steppos(int s);
// where a hit lands: grid, swing, groove, then the player's own push and looseness
static int hitpos(int ti, int g) {
    const Opts *o = &T[ti].o; float j = (unit(hash((uint32_t)ti, (uint32_t)g, 1)) + unit(hash((uint32_t)ti, (uint32_t)g, 2)) - 1) * num(o, "loose", 0);
    double a = steppos(g) + (groove[g % 16] + num(o, "push", 0) + j) * .001 * SR; return a > 0 ? (int)a : 0;
}
static int gap(const Opts *o, int s) { const char *v = get(o, "gap"); if (!v) return 0; int b = atoi(v), l = 4; const char *q = strchr(v, '/'); if (q) l = atoi(q + 1); return b > 0 && s % (b * 16) >= b * 16 - l; }
static double steppos(int s) { return (s + (s & 1 ? (swing - 50) / 50 : 0)) * spstep; }

static void wav(const char *fn, float *L, float *R, int n) {
    FILE *f = fopen(fn, "wb"); if (!f) { fprintf(stderr, "cannot write %s\n", fn); exit(1); }
    uint32_t h[11] = {0x46464952, 36 + (uint32_t)n * 6, 0x45564157, 0x20746d66, 16, 1 | 2 << 16, SR, SR * 6, 6 | 24 << 16, 0x61746164, (uint32_t)n * 6}; fwrite(h, 4, 11, f);
    unsigned char *b = malloc((size_t)n * 6); uint32_t rs = 77;
    for (int i = 0; i < n; i++) for (int c = 0; c < 2; c++) {
        float x = c ? R[i] : L[i]; x = x > 1 ? 1 : x < -1 ? -1 : x; int v = (int)lrintf(x * 8388600 + rnd(&rs)); unsigned char *p = b + i * 6 + c * 3; p[0] = v & 255; p[1] = v >> 8 & 255; p[2] = v >> 16 & 255;
    }
    if (fwrite(b, 6, (size_t)n, f) != (size_t)n || fclose(f)) { fprintf(stderr, "disk write failed: %s\n", fn); exit(1); }
    free(b);
}

static void *render(void *arg) {
    int ti = (int)(intptr_t)arg; const Track *t = &T[ti]; const Opts *o = &t->o; int nb = N / BLK + 2;
    Bus b; b.L = calloc((size_t)N, 4); b.R = calloc((size_t)N, 4); float **au[6] = {&b.g, &b.lp, &b.hp, &b.cut, &b.rev, &b.dly};
    const char *an[6] = {"gain", "lp", "hp", "cut", "rev", "dly"}; float df[6] = {0, num(o, "lp", 20000), num(o, "hp", 15), 1, num(o, "rev", 0), num(o, "dly", 0)};
    for (int k = 0; k < 6; k++) { *au[k] = malloc(4 * (size_t)nb); for (int i = 0; i < nb; i++) (*au[k])[i] = df[k]; }
    Ev *ev = malloc(sizeof(Ev) * MAXE); int ne = 0; double sb = 16 * spstep;
    for (int si = 0; si < nS; si++) for (int ui = 0; ui < S[si].nu; ui++) {
        const Use *u = &S[si].u[ui]; const Pat *p = &P[u->pat]; if (p->tr != ti) continue;
        int i0 = (int)(S[si].bar * sb / BLK), i1 = (int)((S[si].bar + S[si].bars) * sb / BLK); int fb = (int)num(&u->o, "from", 1) - 1, tb = (int)num(&u->o, "to", (float)S[si].bars);
        if (fb > 0) i0 += (int)(fb * sb / BLK); if (tb < S[si].bars) i1 = (int)((S[si].bar + tb) * sb / BLK);
        for (int k = 0; k < 6; k++) { const char *v = get(&u->o, an[k]); if (!v) continue; float a, z; range(v, &a, &z); int ex = k >= 1 && k <= 3 && a > 0 && z > 0;
            for (int i = i0; i < i1 && i < nb; i++) { float x = (float)(i - i0) / (float)(i1 - i0); (*au[k])[i] = ex ? a * powf(z / a, x) : a + (z - a) * x; } }
        float prev = 0; int ps = 0;
        for (int s = 0; s < S[si].bars * 16; s++) {
            const Step *st = &p->s[s % p->n]; if (!st->on || !inbar(&u->o, s / 16)) continue; if (ne == MAXE) break;
            int g = S[si].bar * 16 + s, pass = s / p->n; if (gap(&u->o, s)) continue; float vel = st->vel * powf(10, accent[g % 16] / 20);
            if (st->every > 1 && pass % st->every != st->every - 1) continue;
            if (st->prob && unit(hash((uint32_t)ti, (uint32_t)g, 3)) * 100 >= st->prob) continue;
            float sw = num(&u->o, "swap", 0); if (sw > 0 && s % 4) { float r = unit(hash((uint32_t)ti, (uint32_t)g, 4)); if (r < sw * .4f) continue; if (r < sw) vel *= r < sw * .7f ? .5f : 1.25f; }
            int at = hitpos(ti, g), len = (int)steppos(g + st->len) - (int)steppos(g), n = st->roll > 1 ? st->roll : 1; if (len < 1) len = 1;
            for (int k = 0; k < n && ne < MAXE; k++) { Ev *e = &ev[ne++]; e->at = at + len * k / n; e->len = len / n; e->st = *st; e->st.vel = vel * (n > 1 ? .7f + .3f * (float)(k + 1) / n : 1); e->from = ps ? prev : 0; e->lfo = num(&u->o, "lfo", 0); }
            if (st->throw_) { int z = (int)((at + len) / BLK); for (int i = at / BLK; i <= z && i < nb; i++) b.dly[i] = fmaxf(b.dly[i], .75f); }
            prev = st->hz[0]; ps = st->slide;
        }
    }
    FILE *evf = stems ? open_memstream(&evb[ti], &evn[ti]) : 0;
    if (evf) { for (int i = 0; i < ne; i++) { const Step *q = &ev[i].st; fprintf(evf, "%s\t%.4f\t%.4f\t%.3f\t", t->name, ev[i].at / spstep, ev[i].len / spstep, q->vel); if (q->nn) for (int k = 0; k < q->nn; k++) fprintf(evf, "%s%.3f", k ? "+" : "", q->hz[k]); else fprintf(evf, "%s", !strcmp(t->kind, "vox") ? V[q->vox].id : q->art[0] ? q->art : q->open ? "open" : "hit"); fputc('\n', evf); } fclose(evf); }
    uint32_t rs = 2463534242u + (uint32_t)ti * 7919u; int sy = !strcmp(t->kind, "synth"), vx = !strcmp(t->kind, "vox"), kt = !strcmp(t->kind, "kit"), last = -1; rs ^= (uint32_t)seed * 977u; if (!rs) rs = 1;
    float dfv = num(o, "drift", 0); if (dfv > 0) { double p1 = unit(hash((uint32_t)ti, 0, 7)) * PI2, p2 = unit(hash((uint32_t)ti, 0, 8)) * PI2; for (int i = 0; i < nb; i++) { double q = (double)i * BLK / SR; float x = (float)(sin(q * .43 + p1) * .55 + sin(q * .161 + p2) * .45); b.cut[i] *= powf(2, x * dfv); b.g[i] += x * dfv * 1.2f; } }
    for (int i = 0; i < ne; i++) { if (sy) synth(t, &b, &ev[i], &rs); else if (vx) voxhit(t, &b, &ev[i]); else if (kt) kithit(t, &b, &ev[i], &rs, &last); else if (!strcmp(t->kind, "keys")) keyhit(t, &b, &ev[i], &rs); else drum(t, &b, &ev[i], &rs); }
    float wow = num(o, "wow", 0) * .001f * SR; if (wow > 0) { // tape speed wobble
        enum { WN = 4096 }; float wl[WN] = {0}, wr[WN] = {0}; if (wow > 900) wow = 900; double q1 = unit(hash((uint32_t)ti, 1, 9)) * PI2;
        for (int i = 0; i < N; i++) { wl[i % WN] = b.L[i]; wr[i % WN] = b.R[i]; double q = (double)i / SR, d = 2 + wow * (1 + .7 * sin(q * 4.1 + q1) + .3 * sin(q * 11.7)); int k = (int)d; float u = (float)(d - k); int j = (i - k + 2 * WN) % WN, m = (j + WN - 1) % WN; b.L[i] = wl[j] + u * (wl[m] - wl[j]); b.R[i] = wr[j] + u * (wr[m] - wr[j]); }
    }
    float cr = num(o, "crush", 0); if (cr >= 1000) { double ph = 1; float hl = 0, hr = 0; for (int i = 0; i < N; i++) { ph += cr / SR; if (ph >= 1) { ph -= 1; hl = roundf(b.L[i] * 1024) / 1024; hr = roundf(b.R[i] * 1024) / 1024; } b.L[i] = hl; b.R[i] = hr; } } // old sampler
    float dr = num(o, "drive", 0), pan = num(o, "pan", 0), pl = pan > 0 ? 1 - pan : 1, pr = pan < 0 ? 1 + pan : 1; Svf z[4] = {{0}}; Cf lc = cf(20000, .7f), hc = cf(15, .7f); float g = 1, gt = powf(10, num(o, "gain", 0) / 20);
    for (int i = 0; i < N; i++) {
        int k = i / BLK; if (!(i % BLK)) { lc = cf(b.lp[k], .75f); hc = cf(b.hp[k], .75f); }
        g += .003f * (gt * powf(10, b.g[k] / 20) - g); if (i == 0) g = gt * powf(10, b.g[0] / 20);
        float l = b.L[i], r = b.R[i]; if (dr > 0) { float m = 1 / tanhf(1 + dr) * .8f; l = tanhf(l * (1 + dr * 3)) * m; r = tanhf(r * (1 + dr * 3)) * m; }
        if (b.lp[k] < 19500) { l = svf(&z[0], &lc, l, 0, 0); r = svf(&z[1], &lc, r, 0, 0); }
        if (b.hp[k] > 16) { svf(&z[2], &hc, l, 0, &l); svf(&z[3], &hc, r, 0, &r); }
        b.L[i] = l * g * pl; b.R[i] = r * g * pr;
    }
    int hd = 0, hr = 0; for (int i = 0; i < nb; i++) { hd |= b.dly[i] > 0; hr |= b.rev[i] > 0; }
    if (hd) echo(&b, num(o, "dtime", 3), num(o, "dfb", .4f)); if (hr) reverb(&b, num(o, "size", .5f));
    float du = num(o, "duck", 0), rel = num(o, "rel", .18f) * SR;
    if (du > 0) for (int j = 0; j < nk; j++) { // short dip ahead of the kick avoids clicks
        int a = kicks[j], nx = j + 1 < nk ? kicks[j + 1] : N; for (int i = a > 88 ? a - 88 : 0; i < a; i++) { float y = 1 - du * (float)(i - a + 88) / 88; b.L[i] *= y; b.R[i] *= y; }
        for (int i = a; i < nx - 88 && i - a < rel; i++) { float x = (i - a) / rel, y = 1 - du * (1 - x * x * (3 - 2 * x)); b.L[i] *= y; b.R[i] *= y; }
    }
    { // how loud its loud moments are, and level=, which sets exactly that whatever the sound, filter or drive did
        int w = SR * 2 / 5, n = N / w; float *q = malloc(4 * (size_t)(n + 1)), top = 0; for (int k = 0; k < n; k++) { double e = 0; for (int i = k * w; i < (k + 1) * w; i++) e += .5 * (b.L[i] * b.L[i] + b.R[i] * b.R[i]); q[k] = (float)(e / w); if (q[k] > top) top = q[k]; }
        double e = 0; int m = 0; for (int k = 0; k < n; k++) if (q[k] > top * .25f) e += q[k], m++; float now = m ? (float)(10 * log10(e / m + 1e-12)) : -99; free(q);
        if (get(o, "level") && now > -90) { float want = num(o, "level", -20), a = powf(10, (want - now) / 20); for (int i = 0; i < N; i++) { b.L[i] *= a; b.R[i] *= a; } now = want; }
        loudest[ti] = now;
    }
    double e2 = 0; int act = 0; for (int i = 0; i < N; i++) { float a = fmaxf(fabsf(b.L[i]), fabsf(b.R[i])); int k = (int)((int64_t)i * 1000 / N); if (a > peaks[ti][k]) peaks[ti][k] = a; if (a > .001f) { act++; e2 += .5 * (b.L[i] * b.L[i] + b.R[i] * b.R[i]); } }
    rmsdb[ti] = act ? (float)(10 * log10(e2 / act)) : -99;
    if (live) { // what the studio page needs to mute and solo at once: quiet blocks are left out
        char fn[1200]; snprintf(fn, sizeof fn, "%s/live/%s.pcm", outdir, t->name); FILE *f = fopen(fn, "wb"); if (!f) { fprintf(stderr, "cannot write %s\n", fn); exit(1); }
        enum { LB = 4096 }; uint32_t n = (uint32_t)((N + LB - 1) / LB); fwrite(&n, 4, 1, f); unsigned char *fl = calloc(n + 4, 1); int16_t *q = malloc(LB * 4);
        for (uint32_t k = 0; k < n; k++) for (int i = (int)k * LB; i < N && i < (int)(k + 1) * LB; i++) if (fabsf(b.L[i]) > .00012f || fabsf(b.R[i]) > .00012f) { fl[k] = 1; break; }
        fwrite(fl, 1, (n + 3) & ~3u, f);
        for (uint32_t k = 0; k < n; k++) if (fl[k]) { memset(q, 0, LB * 4); for (int i = 0; i < LB && (int)k * LB + i < N; i++) { float x = b.L[k * LB + i] * 8192, y = b.R[k * LB + i] * 8192; q[i * 2] = (int16_t)fmaxf(-32768, fminf(32767, x)); q[i * 2 + 1] = (int16_t)fmaxf(-32768, fminf(32767, y)); } fwrite(q, 4, LB, f); }
        free(fl); free(q); if (fclose(f)) { fprintf(stderr, "disk write failed: %s\n", fn); exit(1); }
    }
    if (stems) { char fn[1200]; snprintf(fn, sizeof fn, "%s/stems/%s.wav", outdir, t->name); for (int i = 0; i < N; i++) { b.L[i] *= .5f; b.R[i] *= .5f; } wav(fn, b.L, b.R, N); for (int i = 0; i < N; i++) { b.L[i] *= 2; b.R[i] *= 2; } }
    pthread_mutex_lock(&mu); heldL[ti] = b.L; heldR[ti] = b.R; held[ti] = 1; // into the mix in track order, whichever finishes first, so the sum is the same on every run
    for (; inmix < nT && held[inmix]; inmix++) { const Track *q = &T[inmix]; float *l = heldL[inmix], *r = heldR[inmix];
        if ((!*solo || listed(solo, q->name)) && !listed(mute, q->name)) { for (int i = 0; i < N; i++) { mixL[i] += l[i]; mixR[i] += r[i]; } if (num(&q->o, "lead", 0) > 0) { nlead++; for (int i = 0; i < N; i++) { leadL[i] += l[i]; leadR[i] += r[i]; }
                int W = SR / 20, nw = N / W; lfe[inmix] = malloc(4 * (size_t)(nw + 1)); for (int k = 0; k < nw; k++) { double e = 0; for (int i = k * W; i < (k + 1) * W; i++) e += (double)l[i] * l[i] + (double)r[i] * r[i]; lfe[inmix][k] = (float)e; } } }
        free(l); free(r); }
    pthread_mutex_unlock(&mu);
    for (int k = 0; k < 6; k++) free(*au[k]); free(ev); return 0;
}

// one worker per core takes the next track: quick on big machines, light on memory on small ones
static atomic_int nextT;
static void *worker(void *arg) { (void)arg; for (int i; (i = atomic_fetch_add(&nextT, 1)) < nT;) render((void *)(intptr_t)i); return 0; }

// ---------- every core ----------
// The master works on the song in pieces of 3 s, each on whichever core is free. A filter forgets where it began, so a piece
// starts its filters WARM samples early and by its own first sample is where a run from the top of the song would be. Only the
// rumble filter and the tone controls take the pieces in order, at a gate: they sit so low that they never quite forget.
// Sums in the master are written out one operation at a time (fmaf where two are rounded as one), so that any compiler and any
// arrangement of the loops gives the same numbers to the last bit: nought turns a product into one that is rounded by itself.
enum { PIECE = 1 << 17, WARM = 16384 }; // the limiter adds its window up afresh every 65536 samples, so a piece starts on one of those
static volatile float nought = -0.f; // the compiler cannot know that it is nothing
typedef struct { pthread_mutex_t m; pthread_cond_t c; int turn; } Gate;
typedef struct { void (*f)(void *, int); void *x; int n; atomic_int next; } Job;
static int ncore = 1, npiece; static float *wk[6]; // work space, each as long as the song
// The band without its voice goes through the same master, so that its balance can be measured. Where the voice is silent that
// is the full mix over again, so a piece is worked out only when the voice sounds in it or something before it still differs:
// hush marks the pieces with no voice in them, same the pieces whose tone controls (0) and whose glued result (1) are the full
// mix's to the last bit. Nothing is assumed to have settled: every store that carries over is compared, and must be equal.
static char *hush, *same[2];
static void *crew(void *p) { Job *j = p; for (int c; (c = atomic_fetch_add(&j->next, 1)) < j->n;) j->f(j->x, c); return 0; }
static void each(void (*f)(void *, int), void *x, int n) { // f(x, 0) to f(x, n - 1), on every core
    Job j = {f, x, n, 0}; pthread_t th[64]; int k = 0; while (k < ncore - 1 && k < n - 1 && !pthread_create(&th[k], 0, crew, &j)) k++;
    crew(&j); while (k--) pthread_join(th[k], 0);
}
static void enter(Gate *g, int p) { pthread_mutex_lock(&g->m); while (g->turn != p) pthread_cond_wait(&g->c, &g->m); pthread_mutex_unlock(&g->m); }
static void leave(Gate *g) { pthread_mutex_lock(&g->m); g->turn++; pthread_cond_broadcast(&g->c); pthread_mutex_unlock(&g->m); }
static int span(int p, int *lo, int *hi) { *lo = p * PIECE; *hi = *lo + PIECE < N ? *lo + PIECE : N; return *lo > WARM ? *lo - WARM : 0; } // a piece, and where its filters start
static void silent(void *arg, int p) { int lo, hi; span(p, &lo, &hi); (void)arg; hush[p] = 1; for (int i = lo; i < hi && hush[p]; i++) hush[p] = leadL[i] == 0 && leadR[i] == 0; }

// integrated loudness, ITU-R BS.1770 with gating
typedef struct { const float *L, *R; double *e; } Meter;
static void meter(void *arg, int p) {
    static const double c[2][5] = {{1.5308412300, -2.6509799952, 1.1690790799, -1.6636551132, .7125954281}, {1, -2, 1, -1.9891696736, .9891990357}};
    Meter *s = arg; int hop = SR / 10, lo, hi; span(p, &lo, &hi); lo = (lo + hop - 1) / hop * hop; hi = (hi + hop - 1) / hop * hop; if (hi > N / hop * hop) hi = N / hop * hop; double z[2][2][2] = {{{0}}}; // the tenths of a second that start in this piece
    for (int i = lo > WARM ? lo - WARM : 0; i < hi; i++) { double y[2] = {s->L[i], s->R[i]};
        for (int ch = 0; ch < 2; ch++) for (int k = 0; k < 2; k++) { double u = c[k][0] * y[ch] + z[ch][k][0]; z[ch][k][0] = c[k][1] * y[ch] - c[k][3] * u + z[ch][k][1]; z[ch][k][1] = c[k][2] * y[ch] - c[k][4] * u; y[ch] = u; }
        if (i >= lo) s->e[i / hop] += (y[0] * y[0] + y[1] * y[1]) / hop; }
}
static double lufs(const float *L, const float *R) {
    int nb = N / (SR / 10); Meter s = {L, R, calloc((size_t)nb + 1, sizeof(double))}; double *e = s.e; each(meter, &s, npiece);
    double th = 1e-7, r = 0; for (int pass = 0; pass < 2; pass++) { double s = 0; int n = 0; for (int i = 0; i + 4 <= nb; i++) { double m = (e[i] + e[i + 1] + e[i + 2] + e[i + 3]) / 4; if (m > th) s += m, n++; } if (!n) { free(e); return -99; } r = s / n; th = r * .1; if (th < 1e-7) th = 1e-7; }
    free(e); return -.691 + 10 * log10(r);
}
static float tp[3][24];
static inline float truepeak(const float *x, int i) {
    float m = fabsf(x[i]); if (m < .3f || i < 12 || i + 13 > N) return m;
    for (int k = 0; k < 3; k++) { float y = 0; for (int j = 0; j < 24; j++) y += tp[k][j] * x[i - 11 + j]; y = fabsf(y); if (y > m) m = y; }
    return m;
}
// one tick of a filter: v3 is the input less the second store. deep: the way the limiter has always rounded it
static inline float tick(Svf *s, const Cf *c, float v3, float nz, int deep, float *bp) {
#pragma clang fp reassociate(off)
    float v1 = fmaf(v3, c->a2, fmaf(c->a1, s->a, nz)), v2 = fmaf(v3, c->a3, deep ? s->b + fmaf(c->a2, s->a, nz) : fmaf(s->a, c->a2, s->b)); s->a = (v1 + v1) - s->a; s->b = (v2 + v2) - s->b; if (bp) *bp = v1; return v2;
}
// soft clip in two bands, then 2 ms look-ahead limiter
enum { W = 88 };
typedef struct { const float *iL, *iR; float *L, *R, *gr, *mn, gain, r, *st, *tail; int *at; char *todo; } Lim; // todo, for each piece: 1 clip it, 2 work out its gains, 4 its result differs
static Lim full; // the last round on the full mix: the band without its voice takes from it every piece where nothing differs
static void clip(void *arg, int p) {
#pragma clang fp reassociate(off)
    Lim *s = arg; const float *iL = s->iL, *iR = s->iR, gain = s->gain, lc = mpunch > 0 ? .42f + .78f * mpunch : .42f, nz = nought; float *L = s->L, *R = s->R; int lo, hi, i = span(p, &lo, &hi); if (!(s->todo[p] & 1)) return; // the bass is rounded off by itself, so the limiter rarely has to turn everything down
    Svf zl = {0}, zr = {0}; Cf xc = cf(320, .5f); for (; i < lo; i++) { float a = fmaf(iL[i], gain, nz), c = fmaf(iR[i], gain, nz); tick(&zl, &xc, a - zl.b, nz, 1, 0); tick(&zr, &xc, c - zr.b, nz, 1, 0); }
    for (; i < hi; i++) { float a = fmaf(iL[i], gain, nz), c = fmaf(iR[i], gain, nz), la = tick(&zl, &xc, a - zl.b, nz, 1, 0), lb = tick(&zr, &xc, c - zr.b, nz, 1, 0);
        a = fmaf(tanhf((a - la) * (1 / .9f)), .9f, fmaf(lc, tanhf(la * (1 / lc)), nz)); c = fmaf(tanhf((c - lb) * (1 / .9f)), .9f, fmaf(lc, tanhf(lb * (1 / lc)), nz)); L[i] = 1.25f * tanhf(a * (1 / 1.25f)); R[i] = 1.25f * tanhf(c * (1 / 1.25f)); }
}
static void duck(void *arg, int p) { // how far each sample must come down for the peaks between the samples to stay under the ceiling
    Lim *s = arg; float *gr = s->gr; const float ceil = mceil; int lo, hi; span(p, &lo, &hi); if (!(s->todo[p] & 2)) return;
    for (int i = lo; i <= hi && i < N; i++) { float q = fmaxf(truepeak(s->L, i), truepeak(s->R, i)), x = q > ceil ? ceil / q : 1; if (i < hi) gr[i] = x; if (i > lo && x < gr[i - 1]) gr[i - 1] = x; }
}
// The gain falls at once and comes back slowly, and where it rests depends on everything before. So each piece first works out
// the lowest gain of the 2 ms up to each sample, and where the release would end the piece had it begun at 0 or at 1. When both
// end at the same number, as they do wherever the limiter has work, the piece ends there whatever came before it.
static inline float ease(float env, float m, float r) {
#pragma clang fp reassociate(off)
    return m < env ? m : fmaf(r, m - env, env);
}
static void lows(void *arg, int p) {
    Lim *s = arg; if (!(s->todo[p] & 2)) return; const float *gr = s->gr, r = s->r; float *mn = s->mn, e0 = 0, e1 = 1, *tail = s->tail + p * W; int lo, hi; span(p, &lo, &hi); int i0 = lo > W - 1 ? lo - W + 1 : 0, *dq = malloc(sizeof(int) * (size_t)(hi - i0)), h = 0, tl = 0; s->at[p] = hi;
    for (int i = i0; i < hi; i++) { float x = gr[i]; while (tl > h && gr[dq[tl - 1]] >= x) tl--; dq[tl++] = i; while (dq[h] <= i - W) h++; if (i < lo) continue;
        float m = mn[i] = gr[dq[h]]; e0 = ease(e0, m, r); e1 = ease(e1, m, r); if (e0 == e1 && s->at[p] == hi) s->at[p] = i; if (i >= hi - W) tail[i - (hi - W)] = e0; }
    free(dq);
}
static void ride(void *arg, int p) { // release, then a box average so gain never steps
#pragma clang fp reassociate(off)
    Lim *s = arg; const float *gr = s->gr, *mn = s->mn, ceil = mceil, r = s->r; float *L = s->L, *R = s->R, env = s->st[p], box[W], sum = 0; int lo, hi; span(p, &lo, &hi);
    if (!(s->todo[p] & 4)) { memcpy(L + lo, full.L + lo, 4 * (size_t)(hi - lo)); memcpy(R + lo, full.R + lo, 4 * (size_t)(hi - lo)); return; } // the full mix's piece
    if (!(s->todo[p] & 1)) { s->todo[p] |= 1; clip(arg, p); }
    for (int k = 0; k < W; k++) box[(lo + k) % W] = p ? s->tail[(p - 1) * W + k] : 1; // the 2 ms before the piece
    for (int i = lo; i < hi + W - 1; i++) {
        float m = 1; if (i < N) m = mn[i]; else for (int j = i - W + 1; j < N; j++) m = fminf(m, gr[j]);
        env = ease(env, m, r); sum = (env - box[i % W]) + sum; box[i % W] = env; if (i >= lo + W - 1) { int j = i - W + 1; float g = fminf(sum * (1.f / W), 1); L[j] = fmaxf(-ceil, fminf(ceil, L[j] * g)); R[j] = fmaxf(-ceil, fminf(ceil, R[j] * g)); }
        if (i % 65536 == 0) { sum = 0; for (int q = 0, n = 1; q < W; n++) { float t = 0; for (int j = 0; j < (n < 2 ? 2 : n) && q < W; j++) t += box[q++]; sum += t; } } // the window added up afresh, in the groups it always has been
    }
}
static void limit(const float *iL, const float *iR, float *L, float *R, float gain) {
    Lim s = {iL, iR, L, R, wk[2], wk[3], gain, 1 - expf(-1.f / (.06f * SR)), malloc(4 * (size_t)npiece), malloc(4 * (size_t)npiece * W), malloc(sizeof(int) * (size_t)npiece), malloc((size_t)npiece)};
    int part = backing && gain == full.gain; // the band without its voice, straight after a round on the full mix at this same gain
    for (int p = 0; p < npiece; p++) { int near = !part, far = !part; // a glued piece that differs reaches two pieces either way in the gains, and its clipped edge one more
        for (int k = p - 3; part && k <= p + 3; k++) if (k >= 0 && k < npiece && !same[1][k]) { far = 1; if (k >= p - 2 && k <= p + 2) near = 1; } s.todo[p] = (char)(far + near * 6); }
    each(clip, &s, npiece); each(duck, &s, npiece); each(lows, &s, npiece);
    float env = 1; for (int p = 0, lo, hi; p < npiece; p++) { float *tail = s.tail + p * W; s.st[p] = env; span(p, &lo, &hi); // where each piece starts: known when both ways met, worked through when they did not
        if (!(s.todo[p] & 2)) { // its gains are the full mix's. So is its result if it starts as that did, and so is its end if that had settled or started the same
            if (env != full.st[p] || (p && memcmp(tail - W, full.tail + (p - 1) * W, 4 * W))) s.todo[p] |= 4;
            s.at[p] = hi; if (full.at[p] <= hi - W || env == full.st[p]) { memcpy(tail, full.tail + p * W, 4 * W); s.at[p] = lo; } }
        if (s.at[p] <= hi - W) env = tail[W - 1]; else for (int i = lo; i < hi; i++) { env = ease(env, s.mn[i], s.r); if (i >= hi - W) tail[i - (hi - W)] = env; } }
    each(ride, &s, npiece); free(s.todo);
    if (backing) { free(s.st); free(s.tail); free(s.at); } else { free(full.st); free(full.tail); free(full.at); full = s; }
}
static void jstr(FILE *f, const char *s) { fputc('"', f); for (; *s; s++) { if (*s == '"' || *s == '\\') fputc('\\', f); if ((unsigned char)*s >= 32) fputc(*s, f); } fputc('"', f); }

// how the energy is spread in the loud parts, in the six bands of TONES
enum { F = 16384 };
static float fc[F], fs[F]; // the turns of the transform, worked out once
static void fft(float *re, float *im, int n) {
    for (int i = 1, j = 0; i < n; i++) { int k = n >> 1; for (; j & k; k >>= 1) j ^= k; j ^= k; if (i < j) { float t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; } }
    for (int l = 2; l <= n; l <<= 1) for (int k = 0; k < l / 2; k++) { float c = fc[l / 2 + k], s = fs[l / 2 + k]; for (int i = k; i < n; i += l) { int j = i + l / 2; float x = re[j] * c - im[j] * s, y = re[j] * s + im[j] * c; re[j] = re[i] - x; im[j] = im[i] - y; re[i] += x; im[i] += y; } }
}
typedef struct { const float *L, *R; float *e, *w, top; int i0, i1; } Bal;
static void energy(void *arg, int k) { Bal *s = arg; const float *L = s->L, *R = s->R; float *e = s->e; for (int i = k * F; i < (k + 1) * F; i++) { float x = (L[i] + R[i]) * .5f; e[k] += x * x; } }
static void spectrum(void *arg, int k) {
    Bal *s = arg; const float *L = s->L, *R = s->R; if (!(s->e[k] > s->top * .3f)) return; float *re = malloc(F * 4), *im = malloc(F * 4), *w = s->w + (size_t)k * (size_t)(s->i1 - s->i0);
    for (int i = 0; i < F; i++) { re[i] = (L[k * F + i] + R[k * F + i]) * .5f * (.5f - .5f * cosf((float)PI2 * i / F)); im[i] = 0; } fft(re, im, F);
    for (int i = s->i0; i < s->i1; i++) w[i - s->i0] = re[i] * re[i] + im[i] * im[i]; free(re); free(im);
}
static void balance(const float *L, const float *R, float *out) {
    int n = N / F; static const float ed[7] = {20, 60, 120, 500, 2000, 8000, 16000}; double p[6] = {0}, t = 1e-12;
    if (!fc[1]) for (int l = 2; l <= F; l <<= 1) for (int k = 0; k < l / 2; k++) { fc[l / 2 + k] = cosf(-(float)PI2 * k / l); fs[l / 2 + k] = sinf(-(float)PI2 * k / l); }
    Bal s = {L, R, calloc((size_t)n + 1, 4), 0, 0, (int)(20.f * F / SR) + 1, (int)(16000.f * F / SR)}; s.w = malloc(4 * ((size_t)n + 1) * (size_t)(s.i1 - s.i0)); float *e = s.e, top = 0;
    each(energy, &s, n); for (int k = 0; k < n; k++) if (e[k] > top) top = e[k]; s.top = top; each(spectrum, &s, n);
    for (int k = 0; k < n; k++) if (e[k] > top * .3f) for (int q = 0, i = s.i0; i < s.i1; i++) { while (i * (float)SR / F >= ed[q + 1]) q++; double w = s.w[(size_t)k * (size_t)(s.i1 - s.i0) + (size_t)(i - s.i0)]; p[q] += w; t += w; } // added up in song order, as always
    for (int q = 0; q < 6; q++) out[q] = (float)(10 * log10(p[q] / t + 1e-9)); free(e); free(s.w);
}
// six wide tone controls, then two-band levelling, so a bass hit never pulls the hats, voice and piano down with it
typedef struct { float b0, b1, b2, a1, a2, x1, x2, y1, y2; } Bq;
static Bq bell(float f, float q, float d) { float A = powf(10, d / 40), w = (float)PI2 * f / SR, al = sinf(w) / 2 / q, c = cosf(w), n = 1 + al / A; Bq z = {(1 + al * A) / n, -2 * c / n, (1 - al * A) / n, -2 * c / n, (1 - al / A) / n, 0, 0, 0, 0}; return z; }
static inline float bq(Bq *z, float x, float nz) {
#pragma clang fp reassociate(off)
    float y = (fmaf(z->b0, x, fmaf(z->b1, z->x1, nz)) + fmaf(z->b2, z->x2, nz)) - (fmaf(z->a1, z->y1, nz) + fmaf(z->a2, z->y2, nz)); z->x2 = z->x1; z->x1 = x; z->y2 = z->y1; z->y1 = y; return y;
}
#define TONE(k) l = bq(&ql[k], l, nz), r = bq(&qr[k], r, nz)
typedef struct { Svf z[2]; Bq ql[6], qr[6]; } Tone; // all that the rumble filter and the tone controls remember
typedef struct { float *a, *b; int tone; Tone t; Gate g[2]; } Glue;
static Tone *kept; static float *whole[2]; // from the full mix: where those filters stood at the start of each piece, and the glued result
static void gluepiece(void *arg, int pc) {
#pragma clang fp reassociate(off)
    enum { BACK = SR * 6 }; Glue *s = arg; float *a = s->a, *b = s->b, *el = wk[0], *er = wk[1], *hl = wk[2], *hr = wk[3], *pw = wk[4], *qw = wk[5], v1; const float nz = nought, dr = mdrive, cx = mpunch > 0 ? -.22f * (1 - mpunch) : -.22f; int lo, hi, w = span(pc, &lo, &hi), i, back = backing, skip = back;
    enter(&s->g[0], pc); // rumble out, then the tone controls
    if (back && hush[pc] && !memcmp(&s->t, &kept[pc], sizeof s->t)) { s->t = kept[pc + 1]; same[0][pc] = 1; } // no voice here, and the filters stand where the full mix had them: its piece is this one
    else { Svf z0 = s->t.z[0], z1 = s->t.z[1]; Cf hc = cf(24, .7f); Bq ql[6], qr[6]; memcpy(ql, s->t.ql, sizeof ql); memcpy(qr, s->t.qr, sizeof qr); if (back) same[0][pc] = 0;
        for (i = lo; i < hi; i++) { float l = (float)(back ? mixL[i] - leadL[i] : mixL[i]), r = (float)(back ? mixR[i] - leadR[i] : mixR[i]), v2 = tick(&z0, &hc, l - z0.b, nz, 0, &v1); l = fmaf(-hc.k, v1, l - v2); v2 = tick(&z1, &hc, r - z1.b, nz, 0, &v1); r = fmaf(-hc.k, v1, r - v2);
            if (s->tone) { TONE(0); TONE(1); TONE(2); TONE(3); TONE(4); TONE(5); } el[i] = l; er[i] = r; }
        s->t.z[0] = z0; s->t.z[1] = z1; memcpy(s->t.ql, ql, sizeof ql); memcpy(s->t.qr, qr, sizeof qr); if (!back) kept[pc + 1] = s->t; }
    for (int k = pc > 4 ? pc - 4 : 0; skip && k <= pc; k++) skip = same[0][k]; if (back) same[1][pc] = (char)skip; // the levels look six seconds back, which is into the fourth piece before
    leave(&s->g[0]);
    if (skip) { memcpy(a + lo, whole[0] + lo, 4 * (size_t)(hi - lo)); memcpy(b + lo, whole[1] + lo, 4 * (size_t)(hi - lo)); enter(&s->g[1], pc); leave(&s->g[1]); return; } // the full mix's glued piece
    Svf z2 = {0}, zt[2] = {{0}}, xl = {0}, xr = {0}; Cf sc = cf(120, .7f), tc = cf(18800, .75f), xc = cf(170, .5f); // the lows made narrow, the very top taken off, then two bands and the power in each
    for (i = w; i < hi; i++) { float l = el[i], r = er[i], side = fmaf(l - r, .5f, nz), mid = fmaf(l + r, .5f, nz), v2 = tick(&z2, &sc, side - z2.b, nz, 0, &v1); side = fmaf(-sc.k, v1, side - v2);
        l = tick(&zt[0], &tc, (mid - zt[0].b) + side, nz, 0, 0); r = tick(&zt[1], &tc, mid - (zt[1].b + side), nz, 0, 0);
        float ll = tick(&xl, &xc, l - xl.b, nz, 0, 0), lr = tick(&xr, &xc, r - xr.b, nz, 0, 0); if (i >= lo) { float tl = l - ll, tr = r - lr; a[i] = ll; b[i] = lr; hl[i] = tl; hr[i] = tr; pw[i] = fmaf(ll, ll, nz) + fmaf(lr, lr, nz); qw[i] = fmaf(tl, tl, nz) + fmaf(tr, tr, nz); } }
    enter(&s->g[1], pc); leave(&s->g[1]); // every piece up to this one has its two bands
    float env = 0, eh = 0; for (i = lo > BACK ? lo - BACK : 0; i < lo; i++) { float p = pw[i], q = qw[i]; env = fmaf(p > env ? .0025f : .00018f, p - env, env); eh = fmaf(q > eh ? .0008f : .00006f, q - eh, eh); } // the levels move slowly: they start six seconds back
    for (; i < hi; i++) { float p = pw[i], q = qw[i]; env = fmaf(p > env ? .0025f : .00018f, p - env, env); eh = fmaf(q > eh ? .0008f : .00006f, q - eh, eh);
        float g = (env > .10f ? powf(env * 10, cx) : 1) * .6f, h = (eh > .05f ? powf(eh * 20, -.1f) : 1) * .5f, tl = tanhf(g * a[i] * dr), tr = tanhf(g * b[i] * dr), th = tanhf(h * hl[i] * dr), tk = tanhf(h * hr[i] * dr);
        a[i] = fmaf(tl, 1 / .6f, th + th); b[i] = fmaf(tr, 1 / .6f, tk + tk); }
}
static void glue(float *a, float *b, const float *eq) {
    static const float ef[6] = {36, 86, 245, 1000, 4000, 11500}, eqq[6] = {.8f, 1.2f, .7f, .7f, .7f, .9f}; static const Bq thru = {1, 0, 0, 0, 0, 0, 0, 0, 0}; Glue s = {a, b, 0, {{{0}}}, {{PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER, 0}, {PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER, 0}}};
    for (int k = 0; k < 6; k++) { s.t.ql[k] = s.t.qr[k] = eq[k] != 0 ? bell(ef[k], eqq[k], eq[k]) : thru; if (eq[k] != 0) s.tone = 1; }
    if (!backing) { kept[0] = s.t; whole[0] = a; whole[1] = b; }
    each(gluepiece, &s, npiece);
}
static void peak(void *arg, int p) { float **x = arg, m = 0; int lo, hi; span(p, &lo, &hi); for (int i = lo; i < hi; i++) m = fmaxf(m, fmaxf(truepeak(x[0], i), truepeak(x[1], i))); x[2][p] = m; }

int main(int c, char **v) {
    if (c < 4) { fprintf(stderr, "usage: tt song out_dir vox_dir [--stems] [--mute a,b] [--solo a,b]\n"); return 2; }
    outdir = v[2]; voxdir = v[3];
    for (int i = 4; i < c; i++) { if (!strcmp(v[i], "--stems")) stems = 1; else if (!strcmp(v[i], "--live")) live = 1; else if (!strcmp(v[i], "--mute") && i + 1 < c) mute = v[++i]; else if (!strcmp(v[i], "--solo") && i + 1 < c) solo = v[++i]; else { fprintf(stderr, "bad option %s\n", v[i]); return 2; } }
    parse(v[1]); spstep = 60.0 / bpm / 4 * SR; double len = bars * 16 * spstep; if (len > SR * 900.0) die("the song is over 15 minutes"); N = (int)len; npiece = (N + PIECE - 1) / PIECE;
    kicks = malloc(sizeof(int) * MAXE);
    for (int si = 0; si < nS; si++) for (int s = 0; s < S[si].bars * 16; s++) for (int u = 0; u < S[si].nu; u++) { const Pat *p = &P[S[si].u[u].pat]; if ((!strcmp(T[p->tr].kind, "kick") || num(&T[p->tr].o, "trigger", 0) > 0) && p->s[s % p->n].on && inbar(&S[si].u[u].o, s / 16) && !gap(&S[si].u[u].o, s) && nk < MAXE) { kicks[nk++] = hitpos(p->tr, S[si].bar * 16 + s); break; } }
    mixL = calloc((size_t)N, 8); mixR = calloc((size_t)N, 8); leadL = calloc((size_t)N, 8); leadR = calloc((size_t)N, 8); pthread_t th[MAXT];
    long nc = sysconf(_SC_NPROCESSORS_ONLN); if (nc < 1) nc = 1; if (nc > 64) nc = 64; ncore = (int)nc; if (nc > nT) nc = nT; if (nc > MAXT) nc = MAXT;
    for (int i = 0; i < nc; i++) if (pthread_create(&th[i], 0, worker, 0)) { if (!i) { fprintf(stderr, "cannot start a thread\n"); return 1; } nc = i; }
    for (int i = 0; i < nc; i++) pthread_join(th[i], 0);
    if (stems) { char fn[1200]; snprintf(fn, sizeof fn, "%s/events.tsv", outdir); FILE *f = fopen(fn, "w"); if (f) { for (int i = 0; i < nT; i++) fwrite(evb[i], 1, evn[i], f); fclose(f); } }
    // a track in front (lead=1, usually the voice) against the band while it sounds: how loud it is next to everything else, and how much it has of 2-8 kHz and of the top
    // next to the band's. Measured before the master, which treats both alike. Printed after every render, with a `!` when the voice is quieter or duller than released records keep it
    float lb[3] = {0, 0, 0}; int lbon = 0; for (int t = 0; t < MAXT; t++) frontdb[t] = 99;
    if (nlead) {
        int W = SR / 20, nw = N / W; float *en = malloc(4 * (size_t)(nw + 1)), top = 0; double P[2][3] = {{0}}, z[2][2][2][4] = {{{{0}}}}, c[2][5];
        for (int k = 0; k < nw; k++) { double q = 0; for (int i = k * W; i < (k + 1) * W; i++) q += leadL[i] * leadL[i] + leadR[i] * leadR[i]; en[k] = (float)q; if (en[k] > top) top = en[k]; }
        for (int q = 0; q < 2; q++) { double w0 = PI2 * (q ? 8000. : 2000.) / SR, al = sin(w0) / 1.4142, cs = cos(w0), a0 = 1 + al; c[q][0] = (1 + cs) / 2 / a0; c[q][1] = -(1 + cs) / a0; c[q][2] = c[q][0]; c[q][3] = -2 * cs / a0; c[q][4] = (1 - al) / a0; } // high-pass at 2 and at 8 kHz
        for (int i = 0; i < nw * W; i++) {
            double x[2][2] = {{leadL[i], leadR[i]}, {mixL[i] - leadL[i], mixR[i] - leadR[i]}}; int on = top > 0 && en[i / W] > top * 1e-3f; if (!on) continue; lbon++; // only while it sounds: within 30 dB of its loudest twentieth of a second
            for (int w = 0; w < 2; w++) for (int ch = 0; ch < 2; ch++) {
                double y[2]; for (int q = 0; q < 2; q++) { double *u = z[w][ch][q]; y[q] = c[q][0] * x[w][ch] + c[q][1] * u[0] + c[q][2] * u[1] - c[q][3] * u[2] - c[q][4] * u[3]; u[1] = u[0]; u[0] = x[w][ch]; u[3] = u[2]; u[2] = y[q]; }
                P[w][0] += x[w][ch] * x[w][ch]; P[w][1] += y[0] * y[0] - y[1] * y[1]; P[w][2] += y[1] * y[1];
            }
        }
        for (int k = 0; k < 3; k++) lb[k] = P[1][k] > 1e-12 && P[0][k] > 1e-12 ? (float)(10 * log10(P[0][k] / P[1][k])) : 0; if (P[1][0] <= 1e-9) lbon = 0; free(en);
        // each track in front by itself, against the band (everything that is not in front) in the twentieths of a second where that track sounds: what `./nightingale sing` sets a new line's level by
        float *be = malloc(4 * (size_t)(nw + 1)); for (int k = 0; k < nw; k++) { double q = 0; for (int i = k * W; i < (k + 1) * W; i++) { double x = mixL[i] - leadL[i], y = mixR[i] - leadR[i]; q += x * x + y * y; } be[k] = (float)q; }
        for (int t = 0; t < nT; t++) { if (!lfe[t]) continue; float mx = 0; double sa = 0, sb = 0; for (int k = 0; k < nw; k++) mx = fmaxf(mx, lfe[t][k]);
            for (int k = 0; k < nw; k++) if (mx > 0 && lfe[t][k] > mx * 1e-3f) { sa += lfe[t][k]; sb += be[k]; }
            if (sa > 1e-12 && sb > 1e-12) frontdb[t] = (float)(10 * log10(sa / sb)); free(lfe[t]); lfe[t] = 0; }
        free(be);
    }
    float *a = malloc(4 * (size_t)N), *b = malloc(4 * (size_t)N), *L = malloc(4 * (size_t)N), *R = malloc(4 * (size_t)N), eq[6] = {0}, got6[6] = {0}; for (int k = 0; k < 6; k++) wk[k] = malloc(4 * (size_t)N);
    kept = malloc(sizeof(Tone) * (size_t)(npiece + 1)); hush = calloc(3, (size_t)npiece); same[0] = hush + npiece; same[1] = same[0] + npiece; if (nlead) each(silent, 0, npiece);
    for (int k = 0; k < 3; k++) for (int j = 0; j < 24; j++) { double d = j - 11 - (k + 1) * .25, w = .5 + .5 * cos(PI2 / 2 * d / 12.5); tp[k][j] = (float)(sin(PI2 / 2 * d) / (PI2 / 2 * d) * w); }
    double g = 1, m = -99;
    for (int pass = 0; pass < (tone >= 0 ? 3 : 1); pass++) { // master, measure the balance, correct it, and again
        if (pass) { float far = 0; for (int k = 0; k < 6; k++) far = fmaxf(far, fabsf(TONES[tone].b[k] - got6[k])); if (far < .7f) break; }
        if (pass) for (int k = 0; k < 6; k++) { eq[k] += .8f * (TONES[tone].b[k] - got6[k]); eq[k] = fmaxf(-7, fminf(7, eq[k])); }
        glue(a, b, eq); m = lufs(a, b); if (m <= -80) { memset(L, 0, 4 * (size_t)N); memset(R, 0, 4 * (size_t)N); break; }
        for (int k = 0; k < 4; k++) { if (k == 0) g = pow(10, (loud - m) / 20); limit(a, b, L, R, (float)g); double got = lufs(L, R); if (fabs(got - loud) < .15 || k == 3) { m = got; break; } g *= pow(10, (loud - got) / 20 * 1.2); if (g > 40) g = 40; }
        if (nlead && tone >= 0) { float *q[4]; for (int k = 0; k < 4; k++) q[k] = malloc(4 * (size_t)N); backing = 1; glue(q[0], q[1], eq); limit(q[0], q[1], q[2], q[3], (float)g); backing = 0; balance(q[2], q[3], got6); for (int k = 0; k < 4; k++) free(q[k]); } // the band without its lead, through the same master
        else balance(L, R, got6);
    }
    float tpk = 0, *px[3] = {L, R, wk[0]}; each(peak, px, npiece); for (int i = 0; i < npiece; i++) tpk = fmaxf(tpk, wk[0][i]);
    char fn[1200]; snprintf(fn, sizeof fn, "%s/mix.wav", outdir); wav(fn, L, R, N);
    snprintf(fn, sizeof fn, "%s/info.json", outdir); FILE *f = fopen(fn, "w"); if (!f) { fprintf(stderr, "cannot write %s\n", fn); return 1; }
    fprintf(f, "{\"title\":"); jstr(f, title); fprintf(f, ",\"key\":"); jstr(f, key); fprintf(f, ",\"bpm\":%g,\"bars\":%d,\"seconds\":%.2f,\"lufs\":%.1f,\"true_peak\":%.2f,\"gain\":%.6g,\"drive\":%g,\"punch\":%g,\"ceil\":%.2f,\"tone\":\"%s\",\"eq\":[%.3f,%.3f,%.3f,%.3f,%.3f,%.3f],\"balance\":[%.1f,%.1f,%.1f,%.1f,%.1f,%.1f],\"lead\":[%.1f,%.1f,%.1f,%.1f],\"sections\":[", bpm, bars, (double)N / SR, m, 20 * log10(tpk + 1e-9), g, mdrive, mpunch, 20 * log10(mceil), tone >= 0 ? TONES[tone].name : "", eq[0], eq[1], eq[2], eq[3], eq[4], eq[5], got6[0], got6[1], got6[2], got6[3], got6[4], got6[5], lb[0], lb[1], lb[2], (double)lbon / SR);
    for (int i = 0; i < nS; i++) { fprintf(f, "%s{\"name\":", i ? "," : ""); jstr(f, S[i].name); fprintf(f, ",\"bar\":%d,\"bars\":%d,\"story\":", S[i].bar, S[i].bars); jstr(f, S[i].story ? S[i].story : ""); fputc('}', f); }
    fprintf(f, "],\"mix\":["); for (int k = 0; k < 1000; k++) { float x = 0; for (int i = (int)((int64_t)k * N / 1000); i < (int)((int64_t)(k + 1) * N / 1000); i++) x = fmaxf(x, fabsf(L[i])); fprintf(f, "%s%.2f", k ? "," : "", x); }
    fprintf(f, "],\"tracks\":["); for (int i = 0; i < nT; i++) { fprintf(f, "%s{\"name\":", i ? "," : ""); jstr(f, T[i].name); fprintf(f, ",\"kind\":\"%s\",\"gain\":%g,\"rms\":%.1f,\"level\":%.1f", T[i].kind, num(&T[i].o, "gain", 0), rmsdb[i], loudest[i]); if (frontdb[i] < 98) fprintf(f, ",\"front\":%.1f", frontdb[i]); fprintf(f, ",\"peaks\":["); for (int k = 0; k < 1000; k++) fprintf(f, "%s%.3g", k ? "," : "", peaks[i][k]); fprintf(f, "]}"); }
    fprintf(f, "]}\n"); fclose(f); printf("%s: %d bars, %d:%02d, %.1f LUFS\n", title, bars, N / SR / 60, N / SR % 60, m);
    // say what is off, so nobody has to go looking for it
    static const char *bn[6] = {"sub (20-60 Hz)", "bass body (60-120 Hz)", "low mids (120-500 Hz)", "mids (0.5-2 kHz)", "highs (2-8 kHz)", "fizz (8-16 kHz)"};
    for (int i = 0; i < nT; i++) if (loudest[i] < -60) printf("! %s is silent or unused\n", T[i].name); else if (loudest[i] < -44) printf("! %s is too quiet to hear in the mix: give it level=-30 or more\n", T[i].name);
    if (tone >= 0) for (int k = 0; k < 6; k++) { float d = got6[k] - TONES[tone].b[k]; if (fabsf(d) > 2.5f) printf("! %s %.1f dB %s for %s even after correction: change the sounds\n", bn[k], fabsf(d), d > 0 ? "too loud" : "short", TONES[tone].name); }
    if (tpk > fmaxf(.95f, mceil * 1.02f)) printf(mceil > .86f ? "! peaks over the ceiling of the master\n" : "! peaks over -0.5 dB\n");
    if (lbon > SR) { // 24 released mixes measured with their true vocal stems put the voice at -1.6 dB against the band (-6.7 to +0.1 for the middle four fifths), -2.1 at 2-8 kHz (-5.4 to +3.2), -1.6 above 8 kHz (-10.8 to +4.3).
        // The limits are set on takes the person rated: a voice 4.4 dB under the band was "drowned out" (1); 5.2 and 7.0 dB over the band at 2-8 kHz was "much lower quality than the track" (2, twice);
        // the take rated 4 in the same drop sat +0.9, -0.6 at 2-8 kHz and -12.2 above 8 kHz
        printf("front   while the voice in front sounds (%.0f s) it sits %+.1f dB against the band; 2-8 kHz %+.1f dB, above 8 kHz %+.1f dB (released records: -1.6, -2.1 and -1.6 in the middle)\n", (double)lbon / SR, lb[0], lb[1], lb[2]);
        if (lb[0] < LEADLOW) printf("! the voice in front is %.1f dB under the band while it sings: it will be drowned out (released records keep it about 2 dB under). Raise its level\n", -lb[0]);
        if (lb[1] > LEADHARSH) printf("! the voice in front pokes out of the track: %.1f dB over the band at 2-8 kHz, which is heard as a cheaper sound than the track (released records stay under 3). Use the vocal chain (no dry=1), lower its level, or cut its presence\n", lb[1]);
        if (lb[1] < LEADPRES) printf("! the voice in front is duller than the track: %.1f dB under the band at 2-8 kHz (released records stay within 5.4). Use the vocal chain (no dry=1) or raise its level\n", -lb[1]);
        if (lb[2] < LEADTOP) printf("! the voice in front has no top next to the track: %.1f dB under the band above 8 kHz (the take rated 4 here had 12.2). Use the vocal chain (no dry=1), or tame the hats\n", -lb[2]);
    }
    return 0;
}
