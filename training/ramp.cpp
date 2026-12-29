#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>
using namespace std;
// Each update evaluates every one of the 250 allowed bytes against all
// examples. Use a linearly smoothed classification error around the top
// competing score.
extern "C" int improve(int n, int d, int seed, int sweeps, float t0, float t1,
                       float noise, const float *__restrict__ X,
                       const int *__restrict__ y,
                       const float *__restrict__ table, int *__restrict__ codes,
                       int *__restrict__ history) {
  mt19937 gen(seed);
  vector<float> scores(n * 10);
  vector<int> order(d);
  iota(order.begin(), order.end(), 0);
  for (int k = 0; k < d; k++) {
    for (int i = 0; i < n; i++) {
      for (int j = 0; j < 10; j++)
        scores[i * 10 + j] += X[k * n + i] * table[codes[k] * 10 + j];
    }
  }
  alignas(64) float diff[10][10][256];
  for (int j = 0; j < 10; j++)
    for (int l = 0; l < 10; l++)
      for (int k = 0; k < 256; k++) {
        int ind = min(k, 249);
        diff[j][l][k] = table[ind * 10 + l] - table[ind * 10 + j];
      }
  int num_moves = 0;
  for (int epoch = 0; epoch < sweeps; epoch++) {
    float width = t0 * pow(t1 / t0, epoch / float(max(1, sweeps - 1)));
    float weight = 1 / width;
    shuffle(order.begin(), order.end(), gen);
    for (int coord : order) {
      alignas(64) float costs[256] = {};
      int old = codes[coord];
      for (int i = 0; i < n; i++) {
        const float *v = &scores[i * 10];
        float feat = X[coord * n + i];
        int label = y[i];
        float rival = -1e9;
        int other = -1;
        float second = -1e9;
        float upper = 2.001f * abs(feat);
        float bound = upper + width;
        float skip = 2 * upper + width;
        for (int k = 0; k < 10; k++) {
          if (k == label)
            continue;
          float m = v[k] - v[label];
          if (m > rival) {
            second = rival;
            rival = m;
            other = k;
          } else
            second = max(second, m);
        }
        if (abs(rival) > skip)
          continue;
        int active[10], count = 0;
        float margins[10], top = -1e9;
        for (int k = 0; k < 10; k++) {
          if (k == label)
            continue;
          float m = v[k] - v[label] - feat * diff[label][k][old];
          top = max(m, top);
          if (m >= -bound) {
            active[count] = k;
            margins[count++] = m;
          }
        }
        if (!count || top > bound)
          continue;
        float *a = diff[label][active[0]];
        float m = margins[0];
        if (count == 1) {
#pragma GCC ivdep
          for (int k = 0; k < 256; k++)
            costs[k] += min(1.f, max(0.f, .5f + weight * (m + feat * a[k])));
        } else {
          alignas(64) float mx[256];
          for (int k = 0; k < 256; k++)
            mx[k] = m + feat * a[k];
          for (int j = 1; j < count; j++) {
            float *b = diff[label][active[j]];
            float offset = margins[j];
#pragma GCC ivdep
            for (int k = 0; k < 256; k++)
              mx[k] = max(mx[k], offset + feat * b[k]);
          }
          for (int k = 0; k < 256; k++)
            costs[k] += min(1.f, max(0.f, .5f + weight * mx[k]));
        }
      }
      int next = old;
      float best = costs[old];
      for (int k = 0; k < 250; k++) {
        float cost = costs[k];
        if (noise > 0)
          cost += noise * log(-log((gen() + .5) / 4294967296.)) *
                  (1.f - epoch / float(sweeps));
        if (cost + 1e-4 < best) {
          next = k;
          best = cost;
        }
      }
      if (next != old) {
        num_moves++;
        codes[coord] = next;
        for (int i = 0; i < n; i++)
          for (int j = 0; j < 10; j++)
            scores[i * 10 + j] +=
                X[coord * n + i] * (table[next * 10 + j] - table[old * 10 + j]);
      }
    }
    copy(codes, codes + d, history + epoch * d);
  }
  return num_moves;
}
