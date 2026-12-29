/* λM, standalone C11 implementation. No trained data in this file.
 * cc -std=c11 -Os -ffp-contract=off lambda-m.c -lm -o lambda-m
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

enum { PIXELS = 28 * 28, WEIGHTS = 47 };
static unsigned char image[PIXELS];

/* Compute 47 contrast features from 13 gradient histograms. */
static void features(const unsigned char *p, float *out) {
    float mass = 0, mx = 0, my = 0, xx = 0, xy = 0, yy = 0;
    for (int i = 0; i < PIXELS; ++i) {
        float x = i % 28, y = i / 28, v = p[i];
        mass += v;
        mx += v * x;
        my += v * y;
        xx += v * (x * x);
        xy += v * (x * y);
        yy += v * (y * y);
    }
    mass = fmaxf(mass, 1);
    float cx = mx / mass, cy = my / mass;
    float vy = fmaxf(yy / mass - cy * cy, 1);
    float slope = (xy / mass - cx * cy) / vy;
    float sx = sqrtf(fmaxf(xx / mass - cx * cx - slope * slope * vy, 5));
    float sy = sqrtf(vy), hist[13][4] = {0};
    for (int y = 1; y < 27; ++y) {
        for (int x = 1; x < 27; ++x) {
            int i = y * 28 + x;
            float dx = p[i + 1] - p[i - 1], dy = p[i + 28] - p[i - 28];
            if (dx == 0 && dy == 0) continue;
            float gx = dx * sx, gy = (dy + slope * dx) * sy;
            float d = fabsf(gx) - fabsf(gy);
            float vote[4] = {fmaxf(d, 0), 0, fmaxf(-d, 0), 0};
            vote[gx * gy > 0 ? 1 : 3] = fminf(fabsf(gx), fabsf(gy)) * sqrtf(2);
            float v = y - cy, u = (x - cx - slope * v) / sx;
            for (int j = 0; j < 13; ++j) {
                float a = 2 * j % 5 - 2, b = 2 * j / 5 - 2;
                float w = fmaxf(1 - fabsf(u - a * 0.7f), 0)
                        * fmaxf(1 - fabsf(v / sy - b * 0.7f), 0);
                for (int k = 0; k < 4; ++k) hist[j][k] += w * vote[k];
            }
        }
    }
    float norm = 0;
    for (int j = 0; j < 13; ++j)
        for (int k = 0; k < 4; ++k) norm += hist[j][k];
    norm = fmaxf(sqrtf(norm), 1e-4f);
    for (int j = 0; j < 13; ++j) {
        float *h = hist[j], sum = 0;
        for (int k = 0; k < 4; ++k) {
            h[k] = sqrtf(h[k]) / norm;
            sum += h[k];
        }
        for (int k = 0; k < 4; ++k) h[k] -= (3.0f / 16) * sum;
        if (j == 0 || j == 2 || j == 6 || j == 10 || j == 12) {
            *out++ = (h[0] - h[1] + h[2] - h[3]) * 0.5f;
            *out++ = (h[0] + h[1] - h[2] - h[3]) * 0.5f;
            *out++ = (h[0] - h[1] - h[2] + h[3]) * 0.5f;
        } else {
            for (int k = 0; k < 4; ++k) *out++ = h[k];
        }
    }
}

static int predict(const unsigned char *weights) {
    float x[WEIGHTS];
    double cost[10] = {0};
    features(image, x);
    for (int i = 0; i < WEIGHTS; ++i) {
        uint64_t base = weights[i], p = base;
        for (int n = 1; n < 11; ++n) p *= base;
        for (int k = 0; k < 10; ++k) {
            /* Unsigned arithmetic wraps; convert the signed magnitude without
             * signed overflow or an out-of-range unsigned-to-signed cast. */
            double coefficient = p >> 63 ? -(double)(0 - p) : (double)p;
            cost[k] += coefficient * x[i];
            p *= base;
        }
    }
    int best = 0;
    for (int k = 1; k < 10; ++k) if (cost[k] < cost[best]) best = k;
    return best;
}

/* Only indices, never pointers into nodes, survive an allocation. Slot zero
 * represents the image as a term, and nil as a stack or environment. */
typedef size_t Id;
typedef enum { IMAGE, VAR, LAM, APP, MODEL, LEVEL, LINK } Tag;
typedef struct {
    Tag tag;
    union {
        struct { Id a, b, next; };
        unsigned char weights[WEIGHTS];
    };
} Node;
static Node *nodes;
static size_t used, capacity;

static Id add(Tag tag, Id a, Id b, Id next) {
    if (used == capacity) {
        if (capacity > SIZE_MAX / sizeof(Node) / 2) exit(EXIT_FAILURE);
        capacity = capacity ? 2 * capacity : 64;
        Node *new_nodes = realloc(nodes, capacity * sizeof(Node));
        if (!new_nodes) exit(EXIT_FAILURE);
        nodes = new_nodes;
    }
    nodes[used] = (Node){.tag = tag, .a = a, .b = b, .next = next};
    return used++;
}

static int token(FILE *file) {
    int c;
    do c = fgetc(file);
    while (c == ' ' || c == '\n' || c == '\r' || c == '\t' || c == '\f');
    return c;
}

static Id parse(FILE *file, size_t depth) {
    int c = token(file);
    if (c == '\\') return add(LAM, parse(file, depth + 1), 0, 0);
    if (c == '@') {
        Id f = parse(file, depth);
        return add(APP, f, parse(file, depth), 0);
    }
    if (c == 'M') {
        Id t = add(MODEL, 0, 0, 0);
        unsigned char *w = nodes[t].weights;
        if (fread(w, 1, WEIGHTS, file) != WEIGHTS) exit(EXIT_FAILURE);
        for (int j = 0; j < WEIGHTS; ++j)
            if (w[j] < 32 || w[j] > 126) exit(EXIT_FAILURE);
        return t;
    }
    size_t i = 0;
    while (c == '+') {
        if (i > SIZE_MAX - 10) exit(EXIT_FAILURE);
        i += 10;
        c = token(file);
    }
    if (c < '0' || c > '9' || i >= depth || (size_t)(c - '0') >= depth - i)
        exit(EXIT_FAILURE);
    return add(VAR, i + (size_t)(c - '0'), 0, 0);
}

static Id church(int n) {
    Id f = add(VAR, 1, 0, 0);
    Id t = add(VAR, 0, 0, 0);
    while (n--) t = add(APP, f, t, 0);
    return add(LAM, add(LAM, t, 0, 0), 0, 0);
}

/* Krivine machine. A LINK holds a suspended (term, environment) and a tail.
 * Readback uses absolute levels to avoid capture beneath fresh binders. */
static Id eval(Id t, Id env, size_t depth) {
    Id stack = 0;
    for (;;) {
        switch (nodes[t].tag) {
        case APP:
            stack = add(LINK, nodes[t].b, env, stack);
            t = nodes[t].a;
            break;
        case VAR:
            for (Id i = nodes[t].a; i; --i) env = nodes[env].next;
            t = nodes[env].a;
            env = nodes[env].b;
            break;
        case LAM:
            t = nodes[t].a;
            if (!stack) {
                Id v = add(LEVEL, depth, 0, 0);
                env = add(LINK, v, 0, env);
                return add(LAM, eval(t, env, depth + 1), 0, 0);
            }
            env = add(LINK, nodes[stack].a, nodes[stack].b, env);
            stack = nodes[stack].next;
            break;
        case LINK:
            abort(); /* links never occur in term position */
        default:
            if (nodes[t].tag == LEVEL) t = add(VAR, depth - 1 - nodes[t].a, 0, 0);
            for (;;) {
                if (!stack) return t;
                Id arg = eval(nodes[stack].a, nodes[stack].b, depth);
                stack = nodes[stack].next;
                if (nodes[t].tag == MODEL && arg == 0) {
                    t = church(predict(nodes[t].weights));
                    env = 0;
                    break; /* resume with the remaining arguments */
                }
                t = add(APP, t, arg, 0);
            }
        }
    }
}

static void show(Id t) {
    switch (nodes[t].tag) {
    case VAR:
        for (Id i = nodes[t].a / 10; i; --i) putchar('+');
        putchar('0' + (int)(nodes[t].a % 10));
        break;
    case LAM: putchar('\\'); show(nodes[t].a); break;
    case APP: putchar('@'); show(nodes[t].a); show(nodes[t].b); break;
    case MODEL: fputs("<classifier>", stdout); break;
    case IMAGE: fputs("<image>", stdout); break;
    default: abort();
    }
}

static int numeral(Id t) {
    for (int i = 0; i < 2; ++i) {
        if (nodes[t].tag != LAM) return 0;
        t = nodes[t].a;
    }
    size_t n = 0;
    while (nodes[t].tag == APP) {
        Id f = nodes[t].a;
        if (nodes[f].tag != VAR || nodes[f].a != 1) return 0;
        t = nodes[t].b;
        ++n;
    }
    if (nodes[t].tag != VAR || nodes[t].a != 0) return 0;
    printf("%zu", n);
    return 1;
}

int main(int argc, char **argv) {
    int i = 1;
    int raw = i < argc && !strcmp(argv[i], "--term");
    i += raw;
    int batch = i < argc && !strcmp(argv[i], "--batch");
    i += batch;
    if (argc - i != 1 && (batch || argc - i != 2)) return EXIT_FAILURE;
    FILE *program = fopen(argv[i++], "rb");
    if (!program) return EXIT_FAILURE;
    add(IMAGE, 0, 0, 0);
    Id root = parse(program, 0);
    if (token(program) != EOF || ferror(program) || fclose(program)) return EXIT_FAILURE;
    FILE *input = NULL;
    if (batch || i < argc) {
        input = batch || !strcmp(argv[i], "-") ? stdin : fopen(argv[i], "rb");
        if (!input) return EXIT_FAILURE;
        root = add(APP, root, 0, 0);
    }
    do {
        if (input) {
            size_t n = fread(image, 1, PIXELS, input);
            if (batch && !n && !ferror(input)) break;
            if (n != PIXELS || (!batch && fgetc(input) != EOF) || ferror(input))
                return EXIT_FAILURE;
        }
        used = root + 1; /* discard the previous frame's scratch nodes */
        Id result = eval(root, 0, 0);
        if (raw || !numeral(result)) show(result);
        putchar('\n');
        if (ferror(stdout)) return EXIT_FAILURE;
    } while (batch);
    free(nodes);
    return fflush(stdout) ? EXIT_FAILURE : EXIT_SUCCESS;
}
