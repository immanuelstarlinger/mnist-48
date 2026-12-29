#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>
using namespace std;

extern "C" float anneal(int d, int n, int seed, int epochs, float start,
                        float end, int fixed, const float *__restrict__ h,
                        const float *__restrict__ table,
                        const float *__restrict__ self,
                        const float *__restrict__ initial,
                        int *__restrict__ codes) {
  mt19937 gen(seed);
  int m = 10 * d;
  vector<float> grad(initial, initial + m);
  vector<int> selected(codes, codes + d), order(d);
  iota(order.begin(), order.end(), 0);
  vector<float> energy(n);
  auto recalc = [&](int i, int from, int to) {
    const float *v = table + to * 10;
    const float *u = table + from * 10;
    for (int a = 0; a < 10; a++) {
      float step = v[a] - u[a];
      const float *__restrict__ row = h + (i * 10 + a) * m;
      float *__restrict__ g = grad.data();
#pragma GCC ivdep
      for (int j = 0; j < m; j++)
        g[j] += step * row[j];
    }
  };
  float loss = 0, best = 0;
  for (int i = 0; i < d; i++)
    recalc(i, n, selected[i]);
  for (int epoch = 0; epoch < epochs; epoch++) {
    double t = start * pow(end / start, double(epoch) / epochs);
    if (epoch > epochs - 4)
      t = 1e-10;
    shuffle(order.begin() + fixed, order.end(), gen);
    for (int step = fixed; step < d; step++) {
      int i = order[step], prev = selected[i];
      float b[10];
      for (int a = 0; a < 10; a++) {
        const float *row = h + (i * 10 + a) * m + i * 10;
        float z = grad[i * 10 + a];
        for (int c = 0; c < 10; c++)
          z -= row[c] * table[prev * 10 + c];
        b[a] = z;
      }
      const float *__restrict__ e = self + n * i;
      const float *__restrict__ trans = table + (n + 1) * 10;
      float *__restrict__ u = energy.data();
#pragma GCC ivdep
      for (int k = 0; k < n; k++) {
        float cost = e[k];
        for (int j = 0; j < 10; j++)
          cost += trans[j * n + k] * b[j];
        u[k] = cost;
      }
      int next = 0;
      float low = u[0];
      for (int k = 1; k < n; k++)
        if (u[k] < low) {
          low = u[k];
          next = k;
        }
      if (t > 1e-9) {
        float cum = 0, inv = -1 / t;
        alignas(64) float masses[256];
#pragma GCC ivdep
        for (int k = 0; k < n; k++) {
          float a = max(0.f, 1.f + (u[k] - low) * (inv / 128.f));
          a *= a;
          a *= a;
          a *= a;
          a *= a;
          a *= a;
          a *= a;
          a *= a;
          masses[k] = a;
        }
        for (int k = 0; k < n; k++)
          cum += masses[k];
        float randprob = uniform_real_distribution<float>(0.f, cum)(gen);
        for (int k = 0; k < n; k++)
          if ((randprob -= masses[k]) <= 0) {
            next = k;
            break;
          }
      }
      if (next != prev) {
        loss += u[next] - u[prev];
        recalc(i, prev, next);
        selected[i] = next;
        if (loss < best) {
          best = loss;
          copy(selected.begin(), selected.end(), codes);
        }
      }
    }
  }
  copy(selected.begin(), selected.end(), codes);
  return best;
}
