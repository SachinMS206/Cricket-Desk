// The two recursions, in C++. Both walk back from the end of the match one ball at a time.
//   prices(): the chance of winning from every state. Same arithmetic as kernel.py, which tests it.
//   quotes(): the best bid and ask for every state and position, by dynamic programming.
#include <algorithm>
#include <cmath>
#include <vector>

namespace {
constexpr int MAX = 300, K = 9, WK = 10, SIZE = MAX + 8;
constexpr int RUNS[K] = {0, 0, 1, 2, 3, 4, 6, 1, 5};
constexpr int WICKET = 0, EXTRA = 7;

inline int chase(int need, int left, int w) { return (need * 121 + left) * 11 + w; }
inline int first(int runs, int left, int w) { return (runs * 121 + left) * 11 + w; }
inline int odds1(int runs, int left, int w) { return ((runs * 120 + left - 1) * WK + w) * K; }
inline int odds2(int need, int left, int w) { return (((need - 1) * 120 + left - 1) * WK + w) * K; }
double normal_cdf(double x) { return 0.5 * std::erfc(-x / std::sqrt(2.0)); }
}  // namespace

extern "C" {

// q1[301,120,10,9], q2[300,120,10,9] -> u[308,121,11], v[301,121,11]
void prices(const double* q1, const double* q2, double* u, double* v) {
    std::fill(v, v + (MAX + 1) * 121 * 11, 0.0);
    for (int b = 0; b <= 120; ++b)
        for (int w = 0; w <= 10; ++w) v[chase(0, b, w)] = 1.0;
    for (int w = 0; w <= 10; ++w) v[chase(1, 0, w)] = 0.5;  // scores level: a super over
    for (int b = 0; b <= 120; ++b) v[chase(1, b, 10)] = 0.5;
    for (int b = 1; b <= 120; ++b)
        for (int need = 1; need <= MAX; ++need)
            for (int w = 0; w < WK; ++w) {
                const double* p = q2 + odds2(need, b, w);
                double value = p[WICKET] * v[chase(need, b - 1, w + 1)];
                for (int k = 1; k < K; ++k)
                    value += p[k] * v[chase(std::max(0, need - RUNS[k]), b - (k < EXTRA), w)];
                v[chase(need, b, w)] = value;
            }
    for (int r = 0; r < SIZE; ++r) {
        const double settle = r > MAX ? 1.0 : 1.0 - v[chase(std::min(r + 1, MAX), 120, 0)];
        for (int b = 0; b <= 120; ++b)
            for (int w = 0; w <= 10; ++w) u[first(r, b, w)] = r > MAX ? 1.0 : (b == 0 || w == 10) ? settle : 0.0;
    }
    for (int b = 1; b <= 120; ++b)
        for (int r = MAX; r >= 0; --r)
            for (int w = 0; w < WK; ++w) {
                const double* p = q1 + odds1(r, b, w);
                double value = p[WICKET] * u[first(r, b - 1, w + 1)];
                for (int k = 1; k < K; ++k) value += p[k] * u[first(r + RUNS[k], b - (k < EXTRA), w)];
                u[first(r, b, w)] = value;
            }
}

// Best half-spreads either side of fair value, for positions -Q..Q in every state.
//
// The desk earns the spread and pays risk * (variance of the next move in its position) on every ball.
// Fair prices are a martingale, so those one-ball variances add up to the variance of the whole match.
// At most one customer is assumed per ball: an ordinary one, whose view of fair value has standard
// deviation `spread_of_views`, or a courtsider who already knows how the ball ended.
//
// ask, bid: [2 innings, 301, 120, 10, 2Q+1], as grid steps of `step` points.
void quotes(const double* q1, const double* q2, const double* u, const double* v, int Q, double risk,
            double arrival, double courtsider, double spread_of_views, double step, int steps,
            unsigned char* ask, unsigned char* bid) {
    const int P = 2 * Q + 1;
    std::vector<double> take(steps);
    for (int i = 0; i < steps; ++i) take[i] = arrival * (1 - normal_cdf(i * step / spread_of_views));
    const size_t states = size_t(SIZE) * 121 * 11;
    std::vector<float> chase_value(size_t(MAX + 1) * 121 * 11 * P, 0.f), first_value(states * P, 0.f);
    std::vector<double> hold(P), out(P);

    auto solve = [&](const double* p, const double mid, const double* z, const float* const* next, float* value,
                     unsigned char* a, unsigned char* b) {
        double variance = 0;
        for (int k = 0; k < K; ++k) variance += p[k] * (z[k] - mid) * (z[k] - mid);
        for (int j = 0; j < P; ++j) {
            const double q = j - Q;
            double x = -risk * q * q * variance;
            for (int k = 0; k < K; ++k) x += p[k] * next[k][j];
            hold[j] = x;
        }
        for (int j = 0; j < P; ++j) {
            double best_ask = -1e300, best_bid = -1e300;
            int ia = steps - 1, ib = steps - 1;
            for (int i = 0; i < steps; ++i) {
                const double d = i * step;
                if (j > 0) {  // sell one
                    double x = take[i] * (d + hold[j - 1] - hold[j]);
                    for (int k = 0; k < K; ++k)
                        if (z[k] > mid + d) x += courtsider * p[k] * (mid + d - z[k] + next[k][j - 1] - next[k][j]);
                    if (x > best_ask) best_ask = x, ia = i;
                }
                if (j < P - 1) {  // buy one
                    double x = take[i] * (d + hold[j + 1] - hold[j]);
                    for (int k = 0; k < K; ++k)
                        if (z[k] < mid - d) x += courtsider * p[k] * (z[k] - mid + d + next[k][j + 1] - next[k][j]);
                    if (x > best_bid) best_bid = x, ib = i;
                }
            }
            value[j] = float(hold[j] + (j > 0 ? best_ask : 0) + (j < P - 1 ? best_bid : 0));
            a[j] = ia, b[j] = ib;
        }
    };

    const std::vector<float> settled(P, 0.f);
    double z[K];
    const float* next[K];
    const size_t block = size_t(MAX + 1) * 120 * WK * P;
    auto slot = [&](int r, int b, int w) { return ((size_t(r) * 120 + b - 1) * WK + w) * P; };
    for (int b = 1; b <= 120; ++b)
        for (int need = 1; need <= MAX; ++need)
            for (int w = 0; w < WK; ++w) {
                for (int k = 0; k < K; ++k) {
                    const int n = std::max(0, need - RUNS[k]), l = b - (k < EXTRA), o = w + (k == WICKET);
                    z[k] = 100 * (1 - v[chase(n, l, o)]);
                    next[k] = (n == 0 || l == 0 || o == 10) ? settled.data() : &chase_value[size_t(chase(n, l, o)) * P];
                }
                solve(q2 + odds2(need, b, w), 100 * (1 - v[chase(need, b, w)]), z, next,
                      &chase_value[size_t(chase(need, b, w)) * P], ask + block + slot(need, b, w), bid + block + slot(need, b, w));
            }
    for (int b = 1; b <= 120; ++b)
        for (int r = MAX; r >= 0; --r)
            for (int w = 0; w < WK; ++w) {
                for (int k = 0; k < K; ++k) {
                    const int n = r + RUNS[k], l = b - (k < EXTRA), o = w + (k == WICKET);
                    z[k] = 100 * u[first(n, l, o)];
                    // the innings break: the chase begins and the position carries over
                    next[k] = n > MAX - 1                ? settled.data()
                              : (l == 0 || o == 10) ? &chase_value[size_t(chase(n + 1, 120, 0)) * P]
                                                    : &first_value[size_t(first(n, l, o)) * P];
                }
                solve(q1 + odds1(r, b, w), 100 * u[first(r, b, w)], z, next, &first_value[size_t(first(r, b, w)) * P],
                      ask + slot(r, b, w), bid + slot(r, b, w));
            }
}
}
