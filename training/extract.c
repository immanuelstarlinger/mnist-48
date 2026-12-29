/* Expose the original interpreter's features to the training script. */
#define main interpreter_main
#include "../upstream/lambda-m.c"
#undef main
void fea(const unsigned char *x, float *out, int n) {
    for (int i = 0; i < n; ++i) {
        features(x + PIXELS * i, out + WEIGHTS * i);
    }
}
