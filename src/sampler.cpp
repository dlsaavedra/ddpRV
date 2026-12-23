// ddpRV: MCMC for the linear dependent Dirichlet process mixture with a
// Laplace (or Gaussian) kernel on the log-response, with a spike-and-slab
// base measure whose model indicator gamma is shared by all components.
//
// Notation follows Section S5 of the Supplementary Material.
//   z_i | v_i, s_i = k ~ N(x_{i,g}' beta_k, sigma2_k / omega_i),  omega_i = 1/(2 v_i)
//   v_i | sigma2_k     ~ Exp(rate 1/sigma2_k)              (Laplace kernel)
//   omega_i = 1, no v                                      (Gaussian kernel)
//   beta_k | sigma2_k  ~ N(mu0_g, tau sigma2_k I),  sigma2_k ~ IG(a0, d0)
//
// For a set I of observations, with A = I/tau + X' Omega X (columns in gamma),
//   log m(I) = a0 log d0 - lgamma(a0) + lgamma(S) - (n/2) log(2 pi)
//              - 0.5 log|C| - S log R,
//   S = a0 + n/2 + kappa n,  R = d0 + kappa sum(v) + Q/2,
//   log|C| = -sum(log omega) + d log tau + log|A|,
//   Q = e' Omega e - h' A^{-1} h,  e = z - X mu0,  h = X' Omega e,
// where kappa = 1 for the Laplace kernel and 0 for the Gaussian kernel.
// For the Laplace kernel m(I) is the joint density of (z_I, v_I).

// [[Rcpp::depends(RcppArmadillo)]]
#include <RcppArmadillo.h>
#include <set>
#include <string>
#include <cmath>

using namespace Rcpp;

static const double LOG2PI = std::log(2.0 * M_PI);

// ---------------------------------------------------------------------------
// Random variates (all draws use R's RNG, so set.seed() reproduces runs)
// ---------------------------------------------------------------------------

// Inverse Gaussian with mean mu and shape lambda (Michael, Schucany and Haas, 1976),
// written in a form that avoids cancellation when mu * nu^2 / lambda is large.
static double r_invgauss(double mu, double lambda) {
  double nu = R::norm_rand();
  double y = nu * nu;
  double t = mu * y / (2.0 * lambda);
  double x = mu / (1.0 + t + std::sqrt(t * (2.0 + t)));
  double u = R::unif_rand();
  return (u <= mu / (mu + x)) ? x : mu * mu / x;
}

// GIG(1/2, a, b) with density proportional to v^{-1/2} exp{-(a v + b / v)/2}.
// If v ~ GIG(1/2, a, b) then 1/v is inverse Gaussian with mean sqrt(a/b) and shape a.
static double r_gig_half(double a, double b) {
  if (b < 1e-300) return R::rgamma(0.5, 2.0 / a);   // limit b -> 0: Gamma(1/2, rate a/2)
  return 1.0 / r_invgauss(std::sqrt(a / b), a);
}

// [[Rcpp::export(.r_gig_half)]]
NumericVector r_gig_half_R(int n, double a, double b) {
  NumericVector out(n);
  for (int i = 0; i < n; i++) out[i] = r_gig_half(a, b);
  return out;
}

static int sample_log_weights(const std::vector<double>& lw) {
  double mx = lw[0];
  for (size_t j = 1; j < lw.size(); j++) if (lw[j] > mx) mx = lw[j];
  double tot = 0.0;
  std::vector<double> w(lw.size());
  for (size_t j = 0; j < lw.size(); j++) { w[j] = std::exp(lw[j] - mx); tot += w[j]; }
  double u = R::unif_rand() * tot, acc = 0.0;
  for (size_t j = 0; j < w.size(); j++) { acc += w[j]; if (u <= acc) return (int) j; }
  return (int) w.size() - 1;
}

// log(Phi(b) - Phi(a)) for a < b, stable in both tails
static double log_norm_interval(double a, double b) {
  if (a >= 0.0) {
    double la = R::pnorm(a, 0.0, 1.0, 0, 1), lb = R::pnorm(b, 0.0, 1.0, 0, 1);
    return la + std::log1p(-std::exp(lb - la));
  }
  if (b <= 0.0) {
    double la = R::pnorm(a, 0.0, 1.0, 1, 1), lb = R::pnorm(b, 0.0, 1.0, 1, 1);
    return lb + std::log1p(-std::exp(la - lb));
  }
  return std::log1p(-(R::pnorm(a, 0.0, 1.0, 1, 0) + R::pnorm(b, 0.0, 1.0, 0, 0)));
}

// Standard normal truncated to (a, b), by inversion on the log scale
static double r_trunc_norm(double a, double b) {
  double u = R::unif_rand();
  if (a >= 0.0) {
    double la = R::pnorm(a, 0.0, 1.0, 0, 1), lb = R::pnorm(b, 0.0, 1.0, 0, 1);
    double r = std::exp(lb - la);
    double x = R::qnorm(la + std::log(r + u * (1.0 - r)), 0.0, 1.0, 0, 1);
    return std::min(std::max(x, a), b);
  }
  if (b <= 0.0) {
    double la = R::pnorm(a, 0.0, 1.0, 1, 1), lb = R::pnorm(b, 0.0, 1.0, 1, 1);
    double r = std::exp(la - lb);
    double x = R::qnorm(lb + std::log(r + u * (1.0 - r)), 0.0, 1.0, 1, 1);
    return std::min(std::max(x, a), b);
  }
  double pa = R::pnorm(a, 0.0, 1.0, 1, 0), pb = R::pnorm(b, 0.0, 1.0, 1, 0);
  double x = R::qnorm(pa + u * (pb - pa), 0.0, 1.0, 1, 0);
  return std::min(std::max(x, a), b);
}

// Exact draw from the density proportional to
//   exp{ -inv_s2 * sum_i w_i |b - kappa_i| - lam (b - b0)^2 / 2 },
// the full conditional of one Laplace-kernel coefficient with the latent
// scales integrated out. The log density is piecewise quadratic between the
// sorted knots kappa_i, so a piece is chosen by its mass and the draw is a
// truncated normal on that piece.
static double r_laplace_coef(std::vector<std::pair<double, double>>& kw, double inv_s2,
                             double lam, double b0) {
  const double sd = 1.0 / std::sqrt(lam);
  if (kw.empty()) return b0 + sd * R::norm_rand();
  std::sort(kw.begin(), kw.end());
  const int m = kw.size();
  double W = 0.0, SK = 0.0;
  for (int i = 0; i < m; i++) { W += kw[i].second; SK += kw[i].second * kw[i].first; }
  std::vector<double> lmass(m + 1), mu(m + 1), lo(m + 1), hi(m + 1);
  double WL = 0.0, SKL = 0.0;
  for (int j = 0; j <= m; j++) {
    lo[j] = (j == 0) ? R_NegInf : kw[j - 1].first;
    hi[j] = (j == m) ? R_PosInf : kw[j].first;
    double slope = (W - 2.0 * WL) * inv_s2, icpt = (2.0 * SKL - SK) * inv_s2;
    mu[j] = b0 + slope / lam;
    double cst = icpt + slope * b0 + 0.5 * slope * slope / lam;
    if (hi[j] > lo[j]) lmass[j] = cst + log_norm_interval((lo[j] - mu[j]) / sd, (hi[j] - mu[j]) / sd);
    else lmass[j] = R_NegInf;
    if (j < m) { WL += kw[j].second; SKL += kw[j].second * kw[j].first; }
  }
  int j = sample_log_weights(lmass);
  return mu[j] + sd * r_trunc_norm((lo[j] - mu[j]) / sd, (hi[j] - mu[j]) / sd);
}

// ---------------------------------------------------------------------------
// Component state
// ---------------------------------------------------------------------------

struct Hyper {
  arma::vec mu0;     // prior mean, length P = p + 1 (intercept first)
  double tau, a0, d0, aM, bM;
  double kappa;      // 1 Laplace, 0 Gaussian
  double const_term = 0.0;                  // a0 log d0 - lgamma(a0)
  std::vector<double> lgS;                  // lgamma(a0 + n/2 + kappa n), n = 0..nmax
  void prepare(int nmax) {
    const_term = a0 * std::log(d0) - R::lgammafn(a0);
    lgS.resize(nmax + 2);
    for (int m = 0; m <= nmax + 1; m++) lgS[m] = R::lgammafn(a0 + 0.5 * m + kappa * m);
  }
};

// A model: active columns, prior mean and prior precisions of the coefficients
// (beta | sigma2 ~ N(b0, sigma2 V), V = diag(1/pr)), and the data in that model.
// The annealed move uses V = diag(tau, ..., t tau, ..., tau) for the bridged column.
struct Model {
  arma::uvec idx;
  arma::vec b0, pr;
  double logdetV = 0.0;
  int d = 0;
  arma::mat U;      // d x n, X_g'
  arma::vec E;      // z - X_g b0
};

static Model make_model(const arma::uvec& idx, const Hyper& H, const arma::vec* z = nullptr,
                        const arma::mat* X = nullptr, int bridge_col = -1, double t = 1.0) {
  Model m;
  m.idx = idx; m.d = idx.n_elem; m.b0 = H.mu0.elem(idx);
  m.pr.set_size(m.d); m.pr.fill(1.0 / H.tau);
  for (int r = 0; r < m.d; r++) if ((int) idx[r] == bridge_col) m.pr[r] = 1.0 / (t * H.tau);
  m.logdetV = -arma::accu(arma::log(m.pr));
  if (z != nullptr) {
    m.U = X->cols(idx).t();
    m.E = *z - X->cols(idx) * m.b0;
  }
  return m;
}

// Sufficient statistics over all P columns (so any gamma uses submatrices)
struct Stats {
  int n = 0;
  double sum_v = 0.0, sum_logw = 0.0, Szz = 0.0;
  arma::mat Sxx;
  arma::vec Sxz;
  void init(int P) { n = 0; sum_v = sum_logw = Szz = 0.0; Sxx.zeros(P, P); Sxz.zeros(P); }
  void add(const arma::rowvec& x, double z, double w, double v, int sign) {
    n += sign;
    sum_v += sign * v;
    sum_logw += sign * std::log(w);
    Szz += sign * w * z * z;
    Sxx += sign * w * (x.t() * x);
    Sxz += sign * w * z * x.t();
  }
};

// Quantities for a fixed model, updated by rank-one operations during the
// allocation step and refreshed exactly from the subset statistics.
struct Cache {
  int n = 0, n_updates = 0;
  double sum_v = 0.0, sum_logw = 0.0;
  arma::mat Sg;       // X_g' Omega X_g
  arma::vec Sz;       // X_g' Omega z
  double Szz = 0.0;   // z' Omega z
  arma::mat Ainv;     // A^{-1}, A = V^{-1} + Sg
  arma::vec h, g;     // h = X_g' Omega e,  g = A^{-1} h
  double hAh = 0.0, eOe = 0.0, logdetA = 0.0, logdetV = 0.0, logm = 0.0, Q = 0.0;
};

static double log_marg_from(int n, double sum_v, double sum_logw, double Q,
                            double logdetA, double logdetV, const Hyper& H) {
  if (n == 0) return 0.0;
  double S = H.a0 + 0.5 * n + H.kappa * n;
  double R = H.d0 + H.kappa * sum_v + 0.5 * Q;
  double logdetC = -sum_logw + logdetV + logdetA;
  double lgs = (n < (int) H.lgS.size()) ? H.lgS[n] : R::lgammafn(S);
  return H.const_term + lgs - 0.5 * n * LOG2PI - 0.5 * logdetC - S * std::log(R);
}

// Exact recomputation of the derived quantities from the subset statistics
static void refresh_derived(Cache& c, const Model& m, const Hyper& H) {
  c.Sg = 0.5 * (c.Sg + c.Sg.t());
  arma::mat A = c.Sg; A.diag() += m.pr;
  arma::mat L;
  bool ok = arma::chol(L, A, "lower");
  if (!ok) Rcpp::stop("Cholesky factorization failed in a component update.");
  c.logdetA = 2.0 * arma::sum(arma::log(L.diag()));
  c.logdetV = m.logdetV;
  arma::mat Linv = arma::inv(arma::trimatl(L));
  c.Ainv = Linv.t() * Linv;
  c.h = c.Sz - c.Sg * m.b0;
  c.eOe = c.Szz - 2.0 * arma::dot(m.b0, c.Sz) + arma::as_scalar(m.b0.t() * c.Sg * m.b0);
  c.g = c.Ainv * c.h;
  c.hAh = arma::dot(c.h, c.g);
  c.Q = c.eOe - c.hAh;
  c.logm = log_marg_from(c.n, c.sum_v, c.sum_logw, c.Q, c.logdetA, c.logdetV, H);
  c.n_updates = 0;
}

static void refresh(Cache& c, const Stats& s, const Model& m, const Hyper& H) {
  c.n = s.n; c.sum_v = s.sum_v; c.sum_logw = s.sum_logw;
  c.Sg = s.Sxx.submat(m.idx, m.idx);
  c.Sz = s.Sxz.elem(m.idx);
  c.Szz = s.Szz;
  refresh_derived(c, m, H);
}

static void empty_cache(Cache& c, const Model& m) {
  int d = m.d;
  c.n = 0; c.n_updates = 0; c.sum_v = 0.0; c.sum_logw = 0.0;
  c.Sg.zeros(d, d); c.Sz.zeros(d); c.Szz = 0.0;
  c.Ainv = arma::diagmat(1.0 / m.pr);
  c.h.zeros(d); c.g.zeros(d);
  c.hAh = 0.0; c.eOe = 0.0; c.Q = 0.0;
  c.logdetA = arma::accu(arma::log(m.pr));
  c.logdetV = m.logdetV;
  c.logm = 0.0;
}

// log m(I + {i}) from the cache of I, by the matrix determinant lemma and Sherman-Morrison.
// buf is a work vector of length d.
static double log_marg_add(const Cache& c, const double* u, double e, double w, double v,
                           const Hyper& H, int d, double* buf) {
  const double* A = c.Ainv.memptr();
  double cu = 0.0, ug = 0.0;
  for (int r = 0; r < d; r++) {
    double s = 0.0;
    for (int q = 0; q < d; q++) s += A[r + q * d] * u[q];
    buf[r] = s;
    cu += u[r] * s;
    ug += u[r] * c.g[r];
  }
  double den = 1.0 + w * cu;
  double logdetA = c.logdetA + std::log(den);
  double hAh_new = c.hAh + 2.0 * w * e * ug + w * w * e * e * cu;
  double uAh = ug + w * e * cu;
  double quad = hAh_new - w * uAh * uAh / den;
  double Q = c.eOe + w * e * e - quad;
  return log_marg_from(c.n + 1, c.sum_v + v, c.sum_logw + std::log(w), Q, logdetA, c.logdetV, H);
}

// Add (sign = +1) or remove (sign = -1) one observation from a cache.
static void cache_update(Cache& c, const double* u, double z, double e, double w, double v,
                         int sign, const Model& m, const Hyper& H, double* buf) {
  const int d = m.d;
  c.n += sign; c.sum_v += sign * v; c.sum_logw += sign * std::log(w);
  double* Sg = c.Sg.memptr();
  for (int q = 0; q < d; q++) {
    c.Sz[q] += sign * w * z * u[q];
    for (int r = 0; r < d; r++) Sg[r + q * d] += sign * w * u[r] * u[q];
  }
  c.Szz += sign * w * z * z;
  if (c.n == 0) { empty_cache(c, m); return; }
  if (++c.n_updates > 200) { refresh_derived(c, m, H); return; }
  double* A = c.Ainv.memptr();
  double cu = 0.0;
  for (int r = 0; r < d; r++) {
    double s = 0.0;
    for (int q = 0; q < d; q++) s += A[r + q * d] * u[q];
    buf[r] = s; cu += u[r] * s;
  }
  double den = 1.0 + sign * w * cu;
  if (den < 1e-8) { refresh_derived(c, m, H); return; }
  double f = sign * w / den;
  for (int q = 0; q < d; q++) for (int r = 0; r < d; r++) A[r + q * d] -= f * buf[r] * buf[q];
  c.logdetA += std::log(den);
  for (int r = 0; r < d; r++) c.h[r] += sign * w * e * u[r];
  c.eOe += sign * w * e * e;
  double hAh = 0.0;
  for (int r = 0; r < d; r++) {
    double s = 0.0;
    for (int q = 0; q < d; q++) s += A[r + q * d] * c.h[q];
    c.g[r] = s; hAh += c.h[r] * s;
  }
  c.hAh = hAh;
  c.Q = c.eOe - c.hAh;
  c.logm = log_marg_from(c.n, c.sum_v, c.sum_logw, c.Q, c.logdetA, c.logdetV, H);
}

// Draw (sigma2, beta_gamma) from the full conditional of one component.
// The coefficients use the Cholesky factor of A = V^{-1} + Sg directly, which is
// stable when a prior precision is very large (early annealing steps).
static void draw_component(const Cache& c, const Model& m, const Hyper& H,
                           double& sigma2, arma::vec& beta_g) {
  double S = H.a0 + 0.5 * c.n + H.kappa * c.n;
  double R = H.d0 + H.kappa * c.sum_v + 0.5 * c.Q;
  sigma2 = 1.0 / R::rgamma(S, 1.0 / R);
  arma::mat A = 0.5 * (c.Sg + c.Sg.t()); A.diag() += m.pr;
  arma::mat L;
  bool ok = arma::chol(L, A, "lower");
  if (!ok) Rcpp::stop("Cholesky factorization failed when drawing coefficients.");
  arma::vec rhs = m.b0 % m.pr + c.Sz;
  arma::vec y = arma::solve(arma::trimatl(L), rhs);
  arma::vec mean = arma::solve(arma::trimatu(L.t()), y);
  arma::vec zz(m.d);
  for (int j = 0; j < m.d; j++) zz[j] = R::norm_rand();
  beta_g = mean + std::sqrt(sigma2) * arma::solve(arma::trimatu(L.t()), zz);
}

// Laplace kernel: update (sigma2, beta) of one component given its members with
// the latent scales integrated out, by the palindromic Gibbs scan
// sigma2, beta_1, ..., beta_d, beta_d, ..., beta_1, sigma2 (reversible).
// sigma2 | beta is inverse gamma; each beta_q | rest is drawn exactly.
static void theta_exact_scan(const std::vector<arma::uword>& mem, const arma::vec& z, const Model& m,
                             const Hyper& H, double& sig2, arma::vec& beta, double lam = 1.0) {
  const int nk = mem.size(), d = m.d;
  std::vector<double> r(nk);
  for (int a = 0; a < nk; a++) r[a] = z[mem[a]] - arma::dot(m.U.col(mem[a]), beta);
  auto draw_sig2 = [&]() {
    double sa = 0.0;
    for (int a = 0; a < nk; a++) sa += std::fabs(r[a]);
    double pq = 0.0;
    for (int q = 0; q < d; q++) pq += m.pr[q] * (beta[q] - m.b0[q]) * (beta[q] - m.b0[q]);
    sig2 = 1.0 / R::rgamma(H.a0 + lam * nk + 0.5 * d, 1.0 / (H.d0 + lam * sa + 0.5 * pq));
  };
  std::vector<std::pair<double, double>> kw;
  kw.reserve(nk);
  auto draw_coef = [&](int q) {
    kw.clear();
    for (int a = 0; a < nk; a++) {
      double xq = m.U(q, mem[a]);
      r[a] += xq * beta[q];
      if (xq != 0.0) kw.push_back(std::make_pair(r[a] / xq, std::fabs(xq)));
    }
    double b = r_laplace_coef(kw, lam / sig2, m.pr[q] / sig2, m.b0[q]);
    for (int a = 0; a < nk; a++) r[a] -= m.U(q, mem[a]) * b;
    beta[q] = b;
  };
  draw_sig2();
  for (int q = 0; q < d; q++) draw_coef(q);
  for (int q = d - 1; q >= 0; q--) draw_coef(q);
  draw_sig2();
}

static arma::uvec active_idx(const IntegerVector& gamma) {
  int p = gamma.size();
  std::vector<arma::uword> v; v.push_back(0);
  for (int j = 0; j < p; j++) if (gamma[j] == 1) v.push_back(j + 1);
  return arma::uvec(v);
}

static std::string gamma_key(const IntegerVector& gamma) {
  std::string s(gamma.size(), '0');
  for (int j = 0; j < gamma.size(); j++) if (gamma[j] == 1) s[j] = '1';
  return s;
}

static double get_or(List L, const char* nm, double def) {
  return L.containsElementNamed(nm) ? as<double>(L[nm]) : def;
}


// Collapsed (augmented) state used to rejuvenate SMC particles: allocations
// given the latent scales, with the component parameters integrated out.
struct CState {
  const arma::vec& z; const arma::mat& X; const Hyper& H;
  int n = 0, K = 0;
  std::vector<int> s;
  arma::vec v, omega;
  std::vector<Stats> st;
  double M = 1.0, sm_acc = 0.0, sm_prop = 0.0;
  CState(const arma::vec& z_, const arma::mat& X_, const Hyper& H_) : z(z_), X(X_), H(H_) { n = z_.n_elem; }
  void rebuild_stats() {
    std::vector<std::vector<arma::uword>> mem(K);
    for (int i = 0; i < n; i++) mem[s[i]].push_back(i);
    st.assign(K, Stats());
    for (int k = 0; k < K; k++) {
      arma::uvec ids(mem[k]);
      arma::mat Xk = X.rows(ids);
      arma::vec wk = omega.elem(ids), zk = z.elem(ids);
      arma::mat Xw = Xk.each_col() % wk;
      st[k].n = ids.n_elem;
      st[k].sum_v = arma::accu(v.elem(ids));
      st[k].sum_logw = arma::accu(arma::log(wk));
      st[k].Sxx = Xk.t() * Xw;
      st[k].Sxz = Xw.t() * zk;
      st[k].Szz = arma::dot(wk % zk, zk);
    }
  }
  void step_alloc(const Model& m, bool backward) {
    const int d = m.d;
    std::vector<double> buf(d);
    std::vector<Cache> cache(K);
    for (int k = 0; k < K; k++) refresh(cache[k], st[k], m, H);
    Cache empty; empty_cache(empty, m);
    std::vector<int> nk(K);
    for (int k = 0; k < K; k++) nk[k] = st[k].n;
    std::vector<double> lw;
    for (int ii = 0; ii < n; ii++) {
      int i = backward ? n - 1 - ii : ii;
      int k = s[i];
      const double* u = m.U.colptr(i);
      double e = m.E[i], w = omega[i], vi = v[i], zi = z[i];
      cache_update(cache[k], u, zi, e, w, vi, -1, m, H, buf.data());
      nk[k]--;
      if (nk[k] == 0) {
        int last = K - 1;
        if (k != last) {
          std::swap(cache[k], cache[last]); nk[k] = nk[last];
          for (int j = 0; j < n; j++) if (s[j] == last) s[j] = k;
        }
        cache.pop_back(); nk.pop_back(); K--;
      }
      lw.resize(K + 1);
      for (int j = 0; j < K; j++)
        lw[j] = std::log((double) nk[j]) + log_marg_add(cache[j], u, e, w, vi, H, d, buf.data()) - cache[j].logm;
      lw[K] = std::log(M) + log_marg_add(empty, u, e, w, vi, H, d, buf.data());
      int knew = sample_log_weights(lw);
      if (knew == K) { Cache nc; empty_cache(nc, m); cache.push_back(nc); nk.push_back(0); K++; }
      cache_update(cache[knew], u, zi, e, w, vi, +1, m, H, buf.data());
      nk[knew]++;
      s[i] = knew;
    }
    rebuild_stats();
  }
  void split_merge(const Model& m, int n_moves) {
    if (n < 2) return;
    const int d = m.d;
    std::vector<double> buf(d);
    for (int mv = 0; mv < n_moves; mv++) {
      int i = (int) std::floor(R::unif_rand() * n); if (i >= n) i = n - 1;
      int j = (int) std::floor(R::unif_rand() * (n - 1)); if (j >= n - 1) j = n - 2;
      if (j >= i) j++;
      const int ci = s[i], cj = s[j];
      const bool split = (ci == cj);
      std::vector<int> others;
      for (int l = 0; l < n; l++)
        if (l != i && l != j && (s[l] == ci || s[l] == cj)) others.push_back(l);
      for (int a = (int) others.size() - 1; a > 0; a--) {        // random order
        int b = (int) std::floor(R::unif_rand() * (a + 1)); if (b > a) b = a;
        std::swap(others[a], others[b]);
      }
      Cache CA, CB; empty_cache(CA, m); empty_cache(CB, m);
      cache_update(CA, m.U.colptr(i), z[i], m.E[i], omega[i], v[i], +1, m, H, buf.data());
      cache_update(CB, m.U.colptr(j), z[j], m.E[j], omega[j], v[j], +1, m, H, buf.data());
      int nA = 1, nB = 1;
      double log_q = 0.0;
      std::vector<char> toA(others.size());
      for (size_t a = 0; a < others.size(); a++) {
        int l = others[a];
        const double* u = m.U.colptr(l);
        double la = std::log((double) nA) + log_marg_add(CA, u, m.E[l], omega[l], v[l], H, d, buf.data()) - CA.logm;
        double lb = std::log((double) nB) + log_marg_add(CB, u, m.E[l], omega[l], v[l], H, d, buf.data()) - CB.logm;
        double mx = std::max(la, lb);
        double lpa = la - (mx + std::log(std::exp(la - mx) + std::exp(lb - mx)));
        double lpb = lb - (mx + std::log(std::exp(la - mx) + std::exp(lb - mx)));
        bool goA;
        if (split) goA = (std::log(R::unif_rand()) < lpa);
        else goA = (s[l] == ci);
        log_q += goA ? lpa : lpb;
        toA[a] = goA;
        if (goA) { cache_update(CA, u, z[l], m.E[l], omega[l], v[l], +1, m, H, buf.data()); nA++; }
        else     { cache_update(CB, u, z[l], m.E[l], omega[l], v[l], +1, m, H, buf.data()); nB++; }
      }
      // exact values of the split components and of the merged component
      refresh_derived(CA, m, H); refresh_derived(CB, m, H);
      Stats merged = st[ci];
      if (!split) {
        merged.n += st[cj].n; merged.sum_v += st[cj].sum_v; merged.sum_logw += st[cj].sum_logw;
        merged.Szz += st[cj].Szz; merged.Sxx += st[cj].Sxx; merged.Sxz += st[cj].Sxz;
      }
      Cache CM; refresh(CM, merged, m, H);
      double lr = std::log(M) + R::lgammafn(nA) + R::lgammafn(nB) - R::lgammafn(nA + nB)
                  + CA.logm + CB.logm - CM.logm - log_q;
      if (!split) lr = -lr;
      sm_prop++;
      if (std::log(R::unif_rand()) < lr) {
        sm_acc++;
        if (split) {
          s[j] = K;
          for (size_t a = 0; a < others.size(); a++) if (!toA[a]) s[others[a]] = K;
          K++;
        } else {
          for (int l = 0; l < n; l++) if (s[l] == cj) s[l] = ci;
          int last = K - 1;
          if (cj != last) for (int l = 0; l < n; l++) if (s[l] == last) s[l] = cj;
          K--;
        }
        rebuild_stats();
      }
    }
  }
};

// ---------------------------------------------------------------------------
// Main sampler
// ---------------------------------------------------------------------------

// [[Rcpp::export(.ddp_mcmc_cpp)]]
List ddp_mcmc_cpp(const arma::vec& z, const arma::mat& X, List hyper, List mcmc, List init,
                  const arma::vec& log_prior_size, bool laplace) {
  const int n = z.n_elem, P = X.n_cols, p = P - 1;
  Hyper H;
  H.mu0 = as<arma::vec>(hyper["mu0"]);
  H.tau = as<double>(hyper["tau"]);
  H.a0 = as<double>(hyper["a_sigma2"]);
  H.d0 = as<double>(hyper["b_sigma2"]);
  H.aM = as<double>(hyper["a_M"]);
  H.bM = as<double>(hyper["b_M"]);
  H.kappa = laplace ? 1.0 : 0.0;
  H.prepare(n);

  const int n_iter = as<int>(mcmc["n_iter"]);
  const int burn = as<int>(mcmc["burn"]);
  const int thin = as<int>(mcmc["thin"]);
  const int n_flips = as<int>(mcmc["n_gamma_flips"]);
  const bool keep_alloc = as<bool>(mcmc["keep_alloc"]);
  const int alloc_thin = as<int>(mcmc["alloc_thin"]);
  const bool verbose = as<bool>(mcmc["verbose"]);
  const bool update_M = mcmc.containsElementNamed("update_M") ? as<bool>(mcmc["update_M"]) : true;
  const bool update_v = mcmc.containsElementNamed("update_v") ? as<bool>(mcmc["update_v"]) : true;
  // Laplace kernel: extra update of (sigma2, beta) with the latent scales integrated out
  const bool exact_theta = laplace && (get_or(mcmc, "exact_theta", 1.0) != 0.0);
  // Annealed joint move of (gamma, allocations, latent scales)
  const int anneal_every = (int) get_or(mcmc, "anneal_every", 0);
  const int n_anneal = std::max(2, (int) get_or(mcmc, "n_anneal", 20));
  double anneal_tmin = get_or(mcmc, "anneal_tmin", -1.0);
  const int n_sm = (int) get_or(mcmc, "n_split_merge", 0);
  const int n_sm_anneal = (int) get_or(mcmc, "n_split_merge_anneal", 0);
  const int anneal_j = (int) get_or(mcmc, "anneal_j", 0);
  const bool anneal_diag = get_or(mcmc, "anneal_diagnostic", 0.0) != 0.0;   // never accept (testing)
  if (anneal_tmin <= 0) anneal_tmin = 0.1 / ((double) n * H.tau);
  for (int j = 1; j < P; j++)
    if (anneal_every > 0 && H.mu0[j] != 0.0)
      Rcpp::stop("The annealed model move requires a zero prior mean for the slopes.");

  // ---- state
  std::vector<int> s = as<std::vector<int>>(init["s"]);
  arma::vec v = as<arma::vec>(init["v"]);
  double M = as<double>(init["M"]);
  IntegerVector gamma = clone(as<IntegerVector>(init["gamma"]));
  arma::vec omega(n);
  for (int i = 0; i < n; i++) omega[i] = laplace ? 1.0 / (2.0 * v[i]) : 1.0;
  if (!laplace) v.fill(0.0);
  {
    std::map<int, int> mp;
    for (int i = 0; i < n; i++) { if (!mp.count(s[i])) { int k = mp.size(); mp[s[i]] = k; } s[i] = mp[s[i]]; }
  }
  int K = 0; for (int i = 0; i < n; i++) K = std::max(K, s[i] + 1);

  // Full-column statistics per component, rebuilt with BLAS from the members
  std::vector<Stats> st;
  auto rebuild_stats = [&]() {
    std::vector<std::vector<arma::uword>> mem(K);
    for (int i = 0; i < n; i++) mem[s[i]].push_back(i);
    st.assign(K, Stats());
    for (int k = 0; k < K; k++) {
      arma::uvec ids(mem[k]);
      arma::mat Xk = X.rows(ids);
      arma::vec wk = omega.elem(ids), zk = z.elem(ids);
      arma::mat Xw = Xk.each_col() % wk;
      st[k].n = ids.n_elem;
      st[k].sum_v = arma::accu(v.elem(ids));
      st[k].sum_logw = arma::accu(arma::log(wk));
      st[k].Sxx = Xk.t() * Xw;
      st[k].Sxz = Xw.t() * zk;
      st[k].Szz = arma::dot(wk % zk, zk);
    }
  };
  rebuild_stats();

  // Sum over components of log m(C_k) under model m (from the full statistics)
  auto loglik_of = [&](const Model& m) {
    double ll = 0.0; Cache c;
    for (int k = 0; k < K; k++) { refresh(c, st[k], m, H); ll += c.logm; }
    return ll;
  };

  // Latent scales: (sigma2_k, beta_k) | s, v, then v_i | s, (sigma2, beta).
  // As a kernel on v this is a two-block data augmentation, hence reversible.
  auto step_v = [&](const Model& m) {
    std::vector<double> sig2(K);
    std::vector<arma::vec> bet(K);
    Cache c;
    for (int k = 0; k < K; k++) { refresh(c, st[k], m, H); draw_component(c, m, H, sig2[k], bet[k]); }
    if (exact_theta) {
      std::vector<std::vector<arma::uword>> mem(K);
      for (int i = 0; i < n; i++) mem[s[i]].push_back(i);
      for (int k = 0; k < K; k++) theta_exact_scan(mem[k], z, m, H, sig2[k], bet[k]);
    }
    for (int i = 0; i < n; i++) {
      int k = s[i];
      double r = z[i] - arma::dot(m.U.col(i), bet[k]);
      double a = 2.0 / sig2[k], b = r * r / (2.0 * sig2[k]);
      v[i] = std::max(r_gig_half(a, b), 1e-12);
      omega[i] = 1.0 / (2.0 * v[i]);
    }
    rebuild_stats();
  };

  // Allocations (Neal, 2000, Algorithm 3): one sweep over the observations,
  // in increasing order or, if backward, in decreasing order.
  auto step_alloc = [&](const Model& m, bool backward) {
    const int d = m.d;
    std::vector<double> buf(d);
    std::vector<Cache> cache(K);
    for (int k = 0; k < K; k++) refresh(cache[k], st[k], m, H);
    Cache empty; empty_cache(empty, m);
    std::vector<int> nk(K);
    for (int k = 0; k < K; k++) nk[k] = st[k].n;
    std::vector<double> lw;
    for (int ii = 0; ii < n; ii++) {
      int i = backward ? n - 1 - ii : ii;
      int k = s[i];
      const double* u = m.U.colptr(i);
      double e = m.E[i], w = omega[i], vi = v[i], zi = z[i];
      cache_update(cache[k], u, zi, e, w, vi, -1, m, H, buf.data());
      nk[k]--;
      if (nk[k] == 0) {
        int last = K - 1;
        if (k != last) {
          std::swap(cache[k], cache[last]); nk[k] = nk[last];
          for (int j = 0; j < n; j++) if (s[j] == last) s[j] = k;
        }
        cache.pop_back(); nk.pop_back(); K--;
      }
      lw.resize(K + 1);
      for (int j = 0; j < K; j++)
        lw[j] = std::log((double) nk[j]) + log_marg_add(cache[j], u, e, w, vi, H, d, buf.data()) - cache[j].logm;
      lw[K] = std::log(M) + log_marg_add(empty, u, e, w, vi, H, d, buf.data());
      int knew = sample_log_weights(lw);
      if (knew == K) { Cache nc; empty_cache(nc, m); cache.push_back(nc); nk.push_back(0); K++; }
      cache_update(cache[knew], u, zi, e, w, vi, +1, m, H, buf.data());
      nk[knew]++;
      s[i] = knew;
    }
    rebuild_stats();
  };

  // Sequentially allocated merge-split move (Dahl, 2003; see also Jain and
  // Neal, 2004), with the component parameters integrated out and v fixed.
  // Two observations are chosen at random; if they share a component a split
  // is proposed by allocating the other members one at a time, otherwise the
  // merge of their components is proposed. Each move is a reversible
  // Metropolis-Hastings update of the allocations.
  double sm_acc = 0, sm_prop = 0;
  auto split_merge = [&](const Model& m, int n_moves) {
    if (n < 2) return;
    const int d = m.d;
    std::vector<double> buf(d);
    for (int mv = 0; mv < n_moves; mv++) {
      int i = (int) std::floor(R::unif_rand() * n); if (i >= n) i = n - 1;
      int j = (int) std::floor(R::unif_rand() * (n - 1)); if (j >= n - 1) j = n - 2;
      if (j >= i) j++;
      const int ci = s[i], cj = s[j];
      const bool split = (ci == cj);
      std::vector<int> others;
      for (int l = 0; l < n; l++)
        if (l != i && l != j && (s[l] == ci || s[l] == cj)) others.push_back(l);
      for (int a = (int) others.size() - 1; a > 0; a--) {        // random order
        int b = (int) std::floor(R::unif_rand() * (a + 1)); if (b > a) b = a;
        std::swap(others[a], others[b]);
      }
      Cache CA, CB; empty_cache(CA, m); empty_cache(CB, m);
      cache_update(CA, m.U.colptr(i), z[i], m.E[i], omega[i], v[i], +1, m, H, buf.data());
      cache_update(CB, m.U.colptr(j), z[j], m.E[j], omega[j], v[j], +1, m, H, buf.data());
      int nA = 1, nB = 1;
      double log_q = 0.0;
      std::vector<char> toA(others.size());
      for (size_t a = 0; a < others.size(); a++) {
        int l = others[a];
        const double* u = m.U.colptr(l);
        double la = std::log((double) nA) + log_marg_add(CA, u, m.E[l], omega[l], v[l], H, d, buf.data()) - CA.logm;
        double lb = std::log((double) nB) + log_marg_add(CB, u, m.E[l], omega[l], v[l], H, d, buf.data()) - CB.logm;
        double mx = std::max(la, lb);
        double lpa = la - (mx + std::log(std::exp(la - mx) + std::exp(lb - mx)));
        double lpb = lb - (mx + std::log(std::exp(la - mx) + std::exp(lb - mx)));
        bool goA;
        if (split) goA = (std::log(R::unif_rand()) < lpa);
        else goA = (s[l] == ci);
        log_q += goA ? lpa : lpb;
        toA[a] = goA;
        if (goA) { cache_update(CA, u, z[l], m.E[l], omega[l], v[l], +1, m, H, buf.data()); nA++; }
        else     { cache_update(CB, u, z[l], m.E[l], omega[l], v[l], +1, m, H, buf.data()); nB++; }
      }
      // exact values of the split components and of the merged component
      refresh_derived(CA, m, H); refresh_derived(CB, m, H);
      Stats merged = st[ci];
      if (!split) {
        merged.n += st[cj].n; merged.sum_v += st[cj].sum_v; merged.sum_logw += st[cj].sum_logw;
        merged.Szz += st[cj].Szz; merged.Sxx += st[cj].Sxx; merged.Sxz += st[cj].Sxz;
      }
      Cache CM; refresh(CM, merged, m, H);
      double lr = std::log(M) + R::lgammafn(nA) + R::lgammafn(nB) - R::lgammafn(nA + nB)
                  + CA.logm + CB.logm - CM.logm - log_q;
      if (!split) lr = -lr;
      sm_prop++;
      if (std::log(R::unif_rand()) < lr) {
        sm_acc++;
        if (split) {
          s[j] = K;
          for (size_t a = 0; a < others.size(); a++) if (!toA[a]) s[others[a]] = K;
          K++;
        } else {
          for (int l = 0; l < n; l++) if (s[l] == cj) s[l] = ci;
          int last = K - 1;
          if (cj != last) for (int l = 0; l < n; l++) if (s[l] == last) s[l] = cj;
          K--;
        }
        rebuild_stats();
      }
    }
  };

  // ---- storage
  int n_keep = 0; for (int it = burn; it < n_iter; it++) if ((it - burn) % thin == 0) n_keep++;
  IntegerMatrix gamma_out(n_keep, p);
  NumericVector M_out(n_keep), loglik_out(n_keep);
  IntegerVector K_out(n_keep);
  std::vector<int> comp_draw, comp_n;
  std::vector<double> comp_sigma2, comp_beta;
  int n_alloc_keep = 0;
  if (keep_alloc) for (int it = burn; it < n_iter; it++)
    if ((it - burn) % thin == 0 && ((it - burn) / thin) % alloc_thin == 0) n_alloc_keep++;
  IntegerMatrix alloc_out(keep_alloc ? n_alloc_keep : 0, keep_alloc ? n : 0);
  NumericVector gamma_size_all(n_iter), loglik_all(n_iter);
  std::set<std::string> visited;
  double accepted = 0, proposed = 0, acc_ann = 0, prop_ann = 0;
  std::vector<double> ann_logr, ann_incr; std::vector<int> ann_add;
  int keep_i = 0, alloc_i = 0;

  arma::uvec idx = active_idx(gamma);
  Model mod = make_model(idx, H, &z, &X);

  // Annealing schedule: t_0 = 0 (model without the column), t_1 = tmin, ..., t_T = 1
  std::vector<double> sched(n_anneal + 1);
  sched[0] = 0.0;
  for (int m = 1; m <= n_anneal; m++)
    sched[m] = std::exp(std::log(anneal_tmin) * (double) (n_anneal - m) / (double) (n_anneal - 1));

  for (int it = 0; it < n_iter; it++) {
    if (it % 100 == 0) Rcpp::checkUserInterrupt();

    // ---------------- Step 1: latent scales (Laplace kernel only)
    if (laplace && update_v) step_v(mod);

    // ---------------- Step 2: allocations
    step_alloc(mod, false);
    if (n_sm > 0) split_merge(mod, n_sm);

    // ---------------- Step 3: concentration parameter (Escobar and West, 1995)
    if (update_M) {
      double eta = R::rbeta(M + 1.0, (double) n);
      double rate = H.bM - std::log(eta);
      double odds = (H.aM + K - 1.0) / (n * rate);
      double pi_eta = odds / (1.0 + odds);
      double shape = (R::unif_rand() < pi_eta) ? H.aM + K : H.aM + K - 1.0;
      M = R::rgamma(shape, 1.0 / rate);
    }

    // ---------------- Step 4a: model indicator, single-coordinate flips
    double loglik_cur = loglik_of(mod);
    for (int f = 0; f < n_flips && p > 0; f++) {
      int j = (int) std::floor(R::unif_rand() * p);
      if (j >= p) j = p - 1;
      IntegerVector gnew = clone(gamma);
      gnew[j] = 1 - gnew[j];
      Model mnew = make_model(active_idx(gnew), H);
      double ll_new = loglik_of(mnew);
      double la = log_prior_size[sum(gnew)] - log_prior_size[sum(gamma)] + ll_new - loglik_cur;
      proposed++;
      if (std::log(R::unif_rand()) < la) {
        gamma = gnew; idx = mnew.idx; mod = make_model(idx, H, &z, &X);
        loglik_cur = ll_new; accepted++;
      }
    }

    // ---------------- Step 4b: annealed joint move of (gamma, s, v)
    // Annealed importance sampling within Metropolis-Hastings (Neal, 1996;
    // Karagiannis and Andrieu, 2013). The move works on the extended state
    // (s, v, theta), theta = (sigma2_k, beta_k), drawn first from its full
    // conditional. The prior variance of the flipped coefficient beta_kj moves
    // from 0 to tau (or back) through t_1 tau < ... < t_T tau = tau. Entering
    // t_1, beta_kj is drawn from its prior, so the first weight is a likelihood
    // ratio; the other weights only involve the prior of beta_kj. At each
    // intermediate t the state is updated by a kernel that is reversible for
    // the intermediate posterior: v | theta; allocations (forward and backward
    // sweeps, theta integrated out) followed by theta | s, v; v | theta.
    if (anneal_every > 0 && p > 0 && it % anneal_every == 0) {
      int j = (int) std::floor(R::unif_rand() * p);
      if (j >= p) j = p - 1;
      if (anneal_j > 0) j = anneal_j - 1;          // fixed coordinate (diagnostics only)
      IntegerVector gnew = clone(gamma);
      gnew[j] = 1 - gnew[j];
      const bool adding = (gnew[j] == 1);
      const arma::uvec idx_plus = adding ? active_idx(gnew) : idx;
      const arma::uvec idx_minus = adding ? idx : active_idx(gnew);
      const int dplus = idx_plus.n_elem;
      int pos = 0; for (int q = 0; q < dplus; q++) if ((int) idx_plus[q] == j + 1) pos = q;
      const Model m_plus = make_model(idx_plus, H, &z, &X);
      auto model_at = [&](double t) {
        if (t <= 0.0) return make_model(idx_minus, H, &z, &X);
        return make_model(idx_plus, H, &z, &X, j + 1, t);
      };
      std::vector<int> s_save = s; arma::vec v_save = v, omega_save = omega;
      int K_save = K; std::vector<Stats> st_save = st;

      std::vector<double> sig2;
      std::vector<arma::vec> bet;       // coefficients on the columns idx_plus
      auto draw_theta = [&](const Model& m) {
        sig2.assign(K, 0.0); bet.assign(K, arma::vec(dplus, arma::fill::zeros));
        Cache c;
        for (int k = 0; k < K; k++) {
          refresh(c, st[k], m, H);
          arma::vec bg;
          draw_component(c, m, H, sig2[k], bg);
          if (m.d == dplus) bet[k] = bg;
          else { int r = 0; for (int q = 0; q < dplus; q++) bet[k][q] = (q == pos) ? 0.0 : bg[r++]; }
        }
      };
      auto v_given_theta = [&]() {
        for (int i = 0; i < n; i++) {
          int k = s[i];
          double r = z[i] - arma::dot(m_plus.U.col(i), bet[k]);
          v[i] = std::max(r_gig_half(2.0 / sig2[k], r * r / (2.0 * sig2[k])), 1e-12);
          omega[i] = 1.0 / (2.0 * v[i]);
        }
        rebuild_stats();
      };
      // log-likelihood of the current theta minus that with beta_kj = 0 (given v)
      auto lik_ratio = [&]() {
        double out = 0.0;
        for (int i = 0; i < n; i++) {
          int k = s[i];
          double rnew = z[i] - arma::dot(m_plus.U.col(i), bet[k]);
          double rold = rnew + m_plus.U(pos, i) * bet[k][pos];
          double var = laplace ? 2.0 * sig2[k] * v[i] : sig2[k];
          out -= (rnew * rnew - rold * rold) / (2.0 * var);
        }
        return out;
      };
      // log pi_{tb} - log pi_{ta} at the current state (prior of beta_kj only)
      auto prior_incr = [&](double ta, double tb) {
        double out = 0.0;
        for (int k = 0; k < K; k++) {
          double b = bet[k][pos];
          out += -0.5 * std::log(tb / ta) - b * b / (2.0 * H.tau * sig2[k]) * (1.0 / tb - 1.0 / ta);
        }
        return out;
      };
      // (A V) B (A V): A = exact scan of theta with v integrated out (Laplace),
      // V = v | theta, B = allocation sweeps followed by theta | s, v.
      auto av = [&](const Model& mt) {
        if (!(laplace && update_v)) return;
        if (exact_theta) {
          std::vector<std::vector<arma::uword>> mem(K);
          for (int i = 0; i < n; i++) mem[s[i]].push_back(i);
          for (int k = 0; k < K; k++) {
            arma::vec bk = bet[k];
            if (mt.d != dplus) { bk.shed_row(pos); }
            theta_exact_scan(mem[k], z, mt, H, sig2[k], bk);
            if (mt.d != dplus) { bk.insert_rows(pos, 1); }
            bet[k] = bk;
          }
        }
        v_given_theta();
      };
      auto kernel = [&](double t) {
        Model mt = model_at(t);
        av(mt);
        step_alloc(mt, false);
        if (n_sm_anneal > 0) split_merge(mt, n_sm_anneal);
        step_alloc(mt, true);
        draw_theta(mt);
        av(mt);
      };

      double lw = 0.0, incr;
      if (adding) {
        draw_theta(model_at(0.0));
        for (int k = 0; k < K; k++) bet[k][pos] = std::sqrt(sched[1] * H.tau * sig2[k]) * R::norm_rand();
        incr = lik_ratio(); lw += incr; ann_incr.push_back(incr);
        for (int m = 1; m < n_anneal; m++) {
          kernel(sched[m]);
          incr = prior_incr(sched[m], sched[m + 1]); lw += incr; ann_incr.push_back(incr);
        }
      } else {
        draw_theta(model_at(1.0));
        for (int m = n_anneal - 1; m >= 1; m--) {
          incr = prior_incr(sched[m + 1], sched[m]); lw += incr; ann_incr.push_back(incr);
          kernel(sched[m]);
        }
        incr = -lik_ratio(); lw += incr; ann_incr.push_back(incr);
      }
      double la = log_prior_size[sum(gnew)] - log_prior_size[sum(gamma)] + lw;
      prop_ann++; ann_logr.push_back(la); ann_add.push_back(adding ? (j + 1) : -(j + 1));
      if (!anneal_diag && std::log(R::unif_rand()) < la) {
        gamma = gnew; idx = active_idx(gnew); mod = make_model(idx, H, &z, &X); acc_ann++;
      } else {
        s = s_save; v = v_save; omega = omega_save; K = K_save; st = st_save;
      }
      loglik_cur = loglik_of(mod);
    }

    visited.insert(gamma_key(gamma));
    gamma_size_all[it] = sum(gamma);
    loglik_all[it] = loglik_cur;

    // ---------------- Storage
    if (it >= burn && (it - burn) % thin == 0) {
      for (int j = 0; j < p; j++) gamma_out(keep_i, j) = gamma[j];
      M_out[keep_i] = M; K_out[keep_i] = K; loglik_out[keep_i] = loglik_cur;
      Cache c;
      for (int k = 0; k < K; k++) {
        refresh(c, st[k], mod, H);
        double sig2; arma::vec bg;
        draw_component(c, mod, H, sig2, bg);
        comp_draw.push_back(keep_i + 1);
        comp_n.push_back(st[k].n);
        comp_sigma2.push_back(sig2);
        arma::vec bfull(P, arma::fill::zeros);
        bfull.elem(idx) = bg;
        for (int jj = 0; jj < P; jj++) comp_beta.push_back(bfull[jj]);
      }
      if (keep_alloc && ((it - burn) / thin) % alloc_thin == 0) {
        for (int i = 0; i < n; i++) alloc_out(alloc_i, i) = s[i] + 1;
        alloc_i++;
      }
      keep_i++;
    }
    if (verbose && (it + 1) % 1000 == 0)
      Rcpp::Rcout << "iteration " << it + 1 << " of " << n_iter << ", K = " << K << "\n";
  }

  int nc = comp_n.size();
  NumericMatrix beta_mat(nc, P);
  for (int r = 0; r < nc; r++) for (int jj = 0; jj < P; jj++) beta_mat(r, jj) = comp_beta[(size_t) r * P + jj];

  return List::create(
    _["gamma"] = gamma_out, _["M"] = M_out, _["K"] = K_out, _["loglik"] = loglik_out,
    _["components"] = List::create(_["draw"] = wrap(comp_draw), _["n"] = wrap(comp_n),
                                   _["sigma2"] = wrap(comp_sigma2), _["beta"] = beta_mat),
    _["alloc"] = alloc_out,
    _["trace"] = List::create(_["size"] = gamma_size_all, _["loglik"] = loglik_all),
    _["accepted"] = accepted, _["proposed"] = proposed,
    _["accepted_split_merge"] = sm_acc, _["proposed_split_merge"] = sm_prop,
    _["accepted_anneal"] = acc_ann, _["proposed_anneal"] = prop_ann,
    _["anneal_log_ratio"] = wrap(ann_logr), _["anneal_adding"] = wrap(ann_add), _["anneal_incr"] = wrap(ann_incr),
    _["n_visited"] = (int) visited.size(),
    _["state"] = List::create(_["s"] = wrap(s), _["v"] = v, _["M"] = M, _["gamma"] = gamma));
}


// ---------------------------------------------------------------------------
// Laplace kernel without latent scales
// ---------------------------------------------------------------------------
// The state is (s, theta, M, gamma), theta_k = (sigma2_k, beta_k), and the
// Laplace likelihood is used directly:
//   Step 1. theta_k | s: palindromic exact scan (theta_exact_scan).
//   Step 2. s: Neal (2000), Algorithm 8, with m_aux auxiliary components.
//   Step 3. M: Escobar and West (1995).
//   Step 4. gamma: annealed reversible-jump move (prior variance of the flipped
//           coefficient from 0 to tau), whose weights only involve the
//           Laplace likelihood when the coefficient is introduced or removed
//           and its prior density otherwise.

static inline double loglap(double z, double mu, double s2) {
  return -std::log(2.0 * s2) - std::fabs(z - mu) / s2;
}

// [[Rcpp::export(.ddp_mcmc_lap_cpp)]]
List ddp_mcmc_lap_cpp(const arma::vec& z, const arma::mat& X, List hyper, List mcmc, List init,
                      const arma::vec& log_prior_size) {
  const int n = z.n_elem, P = X.n_cols, p = P - 1;
  Hyper H;
  H.mu0 = as<arma::vec>(hyper["mu0"]);
  H.tau = as<double>(hyper["tau"]);
  H.a0 = as<double>(hyper["a_sigma2"]);
  H.d0 = as<double>(hyper["b_sigma2"]);
  H.aM = as<double>(hyper["a_M"]);
  H.bM = as<double>(hyper["b_M"]);
  H.kappa = 1.0;

  const int n_iter = as<int>(mcmc["n_iter"]);
  const int burn = as<int>(mcmc["burn"]);
  const int thin = as<int>(mcmc["thin"]);
  const bool keep_alloc = as<bool>(mcmc["keep_alloc"]);
  const int alloc_thin = as<int>(mcmc["alloc_thin"]);
  const bool verbose = as<bool>(mcmc["verbose"]);
  const bool update_M = mcmc.containsElementNamed("update_M") ? as<bool>(mcmc["update_M"]) : true;
  const int anneal_every = (int) get_or(mcmc, "anneal_every", 20);   // 0: model fixed
  const int n_anneal = std::max(2, (int) get_or(mcmc, "n_anneal", 20));
  const int m_aux = std::max(1, (int) get_or(mcmc, "m_aux", 3));
  const int anneal_j = (int) get_or(mcmc, "anneal_j", 0);
  const bool anneal_diag = get_or(mcmc, "anneal_diagnostic", 0.0) != 0.0;
  double anneal_tmin = get_or(mcmc, "anneal_tmin", -1.0);
  if (anneal_tmin <= 0) anneal_tmin = 0.1 / ((double) n * H.tau);
  for (int j = 1; j < P; j++)
    if (H.mu0[j] != 0.0) Rcpp::stop("The annealed model move requires a zero prior mean for the slopes.");

  // ---- state
  std::vector<int> s = as<std::vector<int>>(init["s"]);
  double M = as<double>(init["M"]);
  IntegerVector gamma = clone(as<IntegerVector>(init["gamma"]));
  {
    std::map<int, int> mp;
    for (int i = 0; i < n; i++) { if (!mp.count(s[i])) { int k = mp.size(); mp[s[i]] = k; } s[i] = mp[s[i]]; }
  }
  int K = 0; for (int i = 0; i < n; i++) K = std::max(K, s[i] + 1);
  std::vector<double> sig2(K);
  std::vector<arma::vec> bet(K, arma::vec(P, arma::fill::zeros));   // full length, zeros if excluded
  {
    std::vector<std::vector<double>> zk(K);
    for (int i = 0; i < n; i++) zk[s[i]].push_back(z[i]);
    for (int k = 0; k < K; k++) {
      arma::vec v(zk[k]);
      double med = arma::median(v);
      bet[k][0] = med;
      sig2[k] = std::max(arma::mean(arma::abs(v - med)), 1e-3);
    }
  }
  arma::uvec idx = active_idx(gamma);

  auto members = [&]() {
    std::vector<std::vector<arma::uword>> mem(K);
    for (int i = 0; i < n; i++) mem[s[i]].push_back(i);
    return mem;
  };
  auto mu_of = [&](int i, const arma::vec& b, const arma::uvec& id) {
    double m = 0.0;
    for (arma::uword q = 0; q < id.n_elem; q++) m += X(i, id[q]) * b[id[q]];
    return m;
  };
  // Draw theta from the base measure under model m (columns m.idx)
  auto draw_base = [&](const Model& m, double& s2, arma::vec& b) {
    s2 = 1.0 / R::rgamma(H.a0, 1.0 / H.d0);
    b.zeros(P);
    for (int q = 0; q < m.d; q++) b[m.idx[q]] = m.b0[q] + std::sqrt(s2 / m.pr[q]) * R::norm_rand();
  };
  // Exact scans of all components under model m
  auto scan_all = [&](const Model& m) {
    std::vector<std::vector<arma::uword>> mem = members();
    for (int k = 0; k < K; k++) {
      arma::vec bk = bet[k].elem(m.idx);
      theta_exact_scan(mem[k], z, m, H, sig2[k], bk);
      bet[k].elem(m.idx) = bk;
    }
  };
  // Allocations, Neal (2000) Algorithm 8, one sweep (forward or backward)
  auto alloc8 = [&](const Model& m, bool backward) {
    std::vector<int> nk(K, 0);
    for (int i = 0; i < n; i++) nk[s[i]]++;
    std::vector<double> aux_s2(m_aux), lw;
    std::vector<arma::vec> aux_b(m_aux);
    for (int ii = 0; ii < n; ii++) {
      int i = backward ? n - 1 - ii : ii;
      int k = s[i];
      nk[k]--;
      int first_aux = 0;
      if (nk[k] == 0) {
        // the singleton's parameters become the first auxiliary component
        aux_s2[0] = sig2[k]; aux_b[0] = bet[k]; first_aux = 1;
        int last = K - 1;
        if (k != last) {
          sig2[k] = sig2[last]; bet[k] = bet[last]; nk[k] = nk[last];
          for (int l = 0; l < n; l++) if (s[l] == last) s[l] = k;
        }
        sig2.pop_back(); bet.pop_back(); nk.pop_back(); K--;
      }
      for (int a = first_aux; a < m_aux; a++) draw_base(m, aux_s2[a], aux_b[a]);
      lw.resize(K + m_aux);
      const double zi = z[i];
      for (int j = 0; j < K; j++) lw[j] = std::log((double) nk[j]) + loglap(zi, mu_of(i, bet[j], m.idx), sig2[j]);
      const double lMa = std::log(M / m_aux);
      for (int a = 0; a < m_aux; a++) lw[K + a] = lMa + loglap(zi, mu_of(i, aux_b[a], m.idx), aux_s2[a]);
      int knew = sample_log_weights(lw);
      if (knew >= K) {
        int a = knew - K;
        sig2.push_back(aux_s2[a]); bet.push_back(aux_b[a]); nk.push_back(0);
        knew = K; K++;
      }
      nk[knew]++;
      s[i] = knew;
    }
  };
  auto loglik_obs = [&]() {
    double ll = 0.0;
    for (int i = 0; i < n; i++) ll += loglap(z[i], mu_of(i, bet[s[i]], idx), sig2[s[i]]);
    return ll;
  };

  // ---- storage
  int n_keep = 0; for (int it = burn; it < n_iter; it++) if ((it - burn) % thin == 0) n_keep++;
  IntegerMatrix gamma_out(n_keep, p);
  NumericVector M_out(n_keep), loglik_out(n_keep);
  IntegerVector K_out(n_keep);
  std::vector<int> comp_draw, comp_n;
  std::vector<double> comp_sigma2, comp_beta;
  int n_alloc_keep = 0;
  if (keep_alloc) for (int it = burn; it < n_iter; it++)
    if ((it - burn) % thin == 0 && ((it - burn) / thin) % alloc_thin == 0) n_alloc_keep++;
  IntegerMatrix alloc_out(keep_alloc ? n_alloc_keep : 0, keep_alloc ? n : 0);
  NumericVector gamma_size_all(n_iter), loglik_all(n_iter);
  std::set<std::string> visited;
  double acc_ann = 0, prop_ann = 0;
  std::vector<double> ann_logr, ann_incr; std::vector<int> ann_add;
  int keep_i = 0, alloc_i = 0;

  std::vector<double> sched(n_anneal + 1);
  sched[0] = 0.0;
  for (int m = 1; m <= n_anneal; m++)
    sched[m] = std::exp(std::log(anneal_tmin) * (double) (n_anneal - m) / (double) (n_anneal - 1));

  for (int it = 0; it < n_iter; it++) {
    if (it % 100 == 0) Rcpp::checkUserInterrupt();
    Model mod = make_model(idx, H, &z, &X);

    // Step 1-2: component parameters and allocations
    scan_all(mod);
    alloc8(mod, false);
    scan_all(mod);

    // Step 3: concentration parameter
    if (update_M) {
      double eta = R::rbeta(M + 1.0, (double) n);
      double rate = H.bM - std::log(eta);
      double odds = (H.aM + K - 1.0) / (n * rate);
      double pi_eta = odds / (1.0 + odds);
      double shape = (R::unif_rand() < pi_eta) ? H.aM + K : H.aM + K - 1.0;
      M = R::rgamma(shape, 1.0 / rate);
    }

    // Step 4: annealed model move
    if (p > 0 && anneal_every > 0 && it % anneal_every == 0) {
      int j = (int) std::floor(R::unif_rand() * p);
      if (j >= p) j = p - 1;
      if (anneal_j > 0) j = anneal_j - 1;
      const int col = j + 1;
      IntegerVector gnew = clone(gamma);
      gnew[j] = 1 - gnew[j];
      const bool adding = (gnew[j] == 1);
      const arma::uvec idx_plus = adding ? active_idx(gnew) : idx;
      std::vector<int> s_save = s; std::vector<double> sig2_save = sig2;
      std::vector<arma::vec> bet_save = bet; int K_save = K;
      // log-likelihood with the current beta_{k,col} minus that with beta_{k,col} = 0
      auto lik_ratio = [&]() {
        double out = 0.0;
        for (int i = 0; i < n; i++) {
          int k = s[i];
          double mu = mu_of(i, bet[k], idx_plus);
          out += loglap(z[i], mu, sig2[k]) - loglap(z[i], mu - X(i, col) * bet[k][col], sig2[k]);
        }
        return out;
      };
      auto prior_incr = [&](double ta, double tb) {
        double out = 0.0;
        for (int k = 0; k < K; k++) {
          double b = bet[k][col];
          out += -0.5 * std::log(tb / ta) - b * b / (2.0 * H.tau * sig2[k]) * (1.0 / tb - 1.0 / ta);
        }
        return out;
      };
      auto kernel = [&](double t) {
        Model mt = make_model(idx_plus, H, &z, &X, col, t);
        alloc8(mt, false);
        scan_all(mt);
        alloc8(mt, true);
      };
      double lw = 0.0, incr;
      if (adding) {
        for (int k = 0; k < K; k++) bet[k][col] = std::sqrt(sched[1] * H.tau * sig2[k]) * R::norm_rand();
        incr = lik_ratio(); lw += incr; ann_incr.push_back(incr);
        for (int m = 1; m < n_anneal; m++) {
          kernel(sched[m]);
          incr = prior_incr(sched[m], sched[m + 1]); lw += incr; ann_incr.push_back(incr);
        }
      } else {
        for (int m = n_anneal - 1; m >= 1; m--) {
          incr = prior_incr(sched[m + 1], sched[m]); lw += incr; ann_incr.push_back(incr);
          kernel(sched[m]);
        }
        incr = -lik_ratio(); lw += incr; ann_incr.push_back(incr);
        for (int k = 0; k < K; k++) bet[k][col] = 0.0;
      }
      double la = log_prior_size[sum(gnew)] - log_prior_size[sum(gamma)] + lw;
      prop_ann++; ann_logr.push_back(la); ann_add.push_back(adding ? (j + 1) : -(j + 1));
      if (!anneal_diag && std::log(R::unif_rand()) < la) {
        gamma = gnew; idx = active_idx(gnew); acc_ann++;
      } else {
        s = s_save; sig2 = sig2_save; bet = bet_save; K = K_save;
      }
    }

    double loglik_cur = loglik_obs();
    visited.insert(gamma_key(gamma));
    gamma_size_all[it] = sum(gamma);
    loglik_all[it] = loglik_cur;

    if (it >= burn && (it - burn) % thin == 0) {
      for (int j = 0; j < p; j++) gamma_out(keep_i, j) = gamma[j];
      M_out[keep_i] = M; K_out[keep_i] = K; loglik_out[keep_i] = loglik_cur;
      std::vector<int> nk(K, 0);
      for (int i = 0; i < n; i++) nk[s[i]]++;
      for (int k = 0; k < K; k++) {
        comp_draw.push_back(keep_i + 1);
        comp_n.push_back(nk[k]);
        comp_sigma2.push_back(sig2[k]);
        for (int jj = 0; jj < P; jj++) comp_beta.push_back(bet[k][jj]);
      }
      if (keep_alloc && ((it - burn) / thin) % alloc_thin == 0) {
        for (int i = 0; i < n; i++) alloc_out(alloc_i, i) = s[i] + 1;
        alloc_i++;
      }
      keep_i++;
    }
    if (verbose && (it + 1) % 1000 == 0)
      Rcpp::Rcout << "iteration " << it + 1 << " of " << n_iter << ", K = " << K << "\n";
  }

  int nc = comp_n.size();
  NumericMatrix beta_mat(nc, P);
  for (int r = 0; r < nc; r++) for (int jj = 0; jj < P; jj++) beta_mat(r, jj) = comp_beta[(size_t) r * P + jj];
  return List::create(
    _["gamma"] = gamma_out, _["M"] = M_out, _["K"] = K_out, _["loglik"] = loglik_out,
    _["components"] = List::create(_["draw"] = wrap(comp_draw), _["n"] = wrap(comp_n),
                                   _["sigma2"] = wrap(comp_sigma2), _["beta"] = beta_mat),
    _["alloc"] = alloc_out,
    _["trace"] = List::create(_["size"] = gamma_size_all, _["loglik"] = loglik_all),
    _["accepted"] = 0.0, _["proposed"] = 0.0,
    _["accepted_split_merge"] = 0.0, _["proposed_split_merge"] = 0.0,
    _["accepted_anneal"] = acc_ann, _["proposed_anneal"] = prop_ann,
    _["anneal_log_ratio"] = wrap(ann_logr), _["anneal_adding"] = wrap(ann_add), _["anneal_incr"] = wrap(ann_incr),
    _["n_visited"] = (int) visited.size(),
    _["state"] = List::create(_["s"] = wrap(s), _["M"] = M, _["gamma"] = gamma));
}


// ---------------------------------------------------------------------------
// Marginal likelihood of one model by a sequential Monte Carlo sampler
// ---------------------------------------------------------------------------
// Targets pi_lambda(s, theta, M) proportional to prior(s, theta, M) times
// prod_i L(z_i | theta_{s_i})^lambda, lambda from 0 to 1 (likelihood tempering;
// Del Moral, Doucet and Jasra, 2006). Laplace kernel, direct representation.
// The next lambda is chosen so that the effective sample size of the
// incremental weights equals ess_frac * N; particles are then resampled
// (systematic) and moved by n_moves sweeps of the tempered sampler
// (exact parameter scans, Algorithm 8 allocations, M update). The estimate
// log Z = sum_t log mean_p exp{(lambda_t - lambda_{t-1}) l_p} is unbiased on
// the natural scale.

struct LapParticle {
  std::vector<int> s;
  int K = 0;
  double M = 1.0;
  std::vector<double> sig2;
  std::vector<arma::vec> bet;
};

// [[Rcpp::export(.smc_evidence_lap_cpp)]]
List smc_evidence_lap_cpp(const arma::vec& z, const arma::mat& X, List hyper, IntegerVector gamma,
                          int N, double ess_frac, int n_moves, int m_aux, bool update_M, double M_fixed, int max_steps,
                          double a_ref, double b_ref) {
  const int n = z.n_elem, P = X.n_cols;
  Hyper H;
  H.mu0 = as<arma::vec>(hyper["mu0"]);
  H.tau = as<double>(hyper["tau"]);
  H.a0 = as<double>(hyper["a_sigma2"]);
  H.d0 = as<double>(hyper["b_sigma2"]);
  H.aM = as<double>(hyper["a_M"]);
  H.bM = as<double>(hyper["b_M"]);
  H.kappa = 1.0;
  const arma::uvec idx = active_idx(gamma);
  const Model mod = make_model(idx, H, &z, &X);
  const int d = mod.d;

  auto mu_of = [&](int i, const arma::vec& b) {
    double m = 0.0;
    for (int q = 0; q < d; q++) m += mod.U(q, i) * b[idx[q]];
    return m;
  };
  auto draw_base = [&](double& s2, arma::vec& b) {
    s2 = 1.0 / R::rgamma(H.a0, 1.0 / H.d0);
    b.zeros(P);
    for (int q = 0; q < d; q++) b[idx[q]] = mod.b0[q] + std::sqrt(s2 / mod.pr[q]) * R::norm_rand();
  };
  auto loglik = [&](const LapParticle& pt) {
    double ll = 0.0;
    for (int i = 0; i < n; i++) ll += loglap(z[i], mu_of(i, pt.bet[pt.s[i]]), pt.sig2[pt.s[i]]);
    return ll;
  };
  auto scan_all = [&](LapParticle& pt, double lam) {
    std::vector<std::vector<arma::uword>> mem(pt.K);
    for (int i = 0; i < n; i++) mem[pt.s[i]].push_back(i);
    for (int k = 0; k < pt.K; k++) {
      arma::vec bk = pt.bet[k].elem(idx);
      theta_exact_scan(mem[k], z, mod, H, pt.sig2[k], bk, lam);
      pt.bet[k].elem(idx) = bk;
    }
  };
  auto alloc8 = [&](LapParticle& pt, double lam) {
    std::vector<int> nk(pt.K, 0);
    for (int i = 0; i < n; i++) nk[pt.s[i]]++;
    std::vector<double> aux_s2(m_aux), lw;
    std::vector<arma::vec> aux_b(m_aux);
    for (int i = 0; i < n; i++) {
      int k = pt.s[i];
      nk[k]--;
      int first_aux = 0;
      if (nk[k] == 0) {
        aux_s2[0] = pt.sig2[k]; aux_b[0] = pt.bet[k]; first_aux = 1;
        int last = pt.K - 1;
        if (k != last) {
          pt.sig2[k] = pt.sig2[last]; pt.bet[k] = pt.bet[last]; nk[k] = nk[last];
          for (int l = 0; l < n; l++) if (pt.s[l] == last) pt.s[l] = k;
        }
        pt.sig2.pop_back(); pt.bet.pop_back(); nk.pop_back(); pt.K--;
      }
      for (int a = first_aux; a < m_aux; a++) draw_base(aux_s2[a], aux_b[a]);
      lw.resize(pt.K + m_aux);
      for (int j = 0; j < pt.K; j++) lw[j] = std::log((double) nk[j]) + lam * loglap(z[i], mu_of(i, pt.bet[j]), pt.sig2[j]);
      const double lMa = std::log(pt.M / m_aux);
      for (int a = 0; a < m_aux; a++) lw[pt.K + a] = lMa + lam * loglap(z[i], mu_of(i, aux_b[a]), aux_s2[a]);
      int knew = sample_log_weights(lw);
      if (knew >= pt.K) {
        int a = knew - pt.K;
        pt.sig2.push_back(aux_s2[a]); pt.bet.push_back(aux_b[a]); nk.push_back(0);
        knew = pt.K; pt.K++;
      }
      nk[knew]++;
      pt.s[i] = knew;
    }
  };
  // M: geometric path between a reference Gamma(a_ref, b_ref) at lambda = 0 and
  // the prior Gamma(a_M, b_M) at lambda = 1, so that M does not collapse while
  // the likelihood is flat. The intermediate density is Gamma(a_lam, b_lam).
  auto update_conc = [&](LapParticle& pt, double lam) {
    double aM = (1.0 - lam) * a_ref + lam * H.aM, bM = (1.0 - lam) * b_ref + lam * H.bM;
    double eta = R::rbeta(pt.M + 1.0, (double) n);
    double rate = bM - std::log(eta);
    double odds = (aM + pt.K - 1.0) / (n * rate);
    double shape = (R::unif_rand() < odds / (1.0 + odds)) ? aM + pt.K : aM + pt.K - 1.0;
    pt.M = R::rgamma(shape, 1.0 / rate);
  };
  // log prior(M) - log reference(M)
  auto lratio_M = [&](double M) {
    if (!update_M) return 0.0;
    return R::dgamma(M, H.aM, 1.0 / H.bM, 1) - R::dgamma(M, a_ref, 1.0 / b_ref, 1);
  };

  // ---- initial particles from the prior
  std::vector<LapParticle> parts(N);
  for (int p = 0; p < N; p++) {
    LapParticle& pt = parts[p];
    pt.M = update_M ? R::rgamma(a_ref, 1.0 / b_ref) : M_fixed;
    pt.s.assign(n, 0);
    std::vector<int> nk;
    for (int i = 0; i < n; i++) {
      std::vector<double> lw(pt.K + 1);
      for (int k = 0; k < pt.K; k++) lw[k] = std::log((double) nk[k]);
      lw[pt.K] = std::log(pt.M);
      int k = sample_log_weights(lw);
      if (k == pt.K) { nk.push_back(0); double s2; arma::vec b; draw_base(s2, b); pt.sig2.push_back(s2); pt.bet.push_back(b); pt.K++; }
      nk[k]++; pt.s[i] = k;
    }
  }
  std::vector<double> ll(N);
  for (int p = 0; p < N; p++) ll[p] = loglik(parts[p]) + lratio_M(parts[p].M);

  double lam = 0.0, logZ = 0.0;
  std::vector<double> lam_path, ess_path, K_path;
  int step = 0;
  while (lam < 1.0 && step < max_steps) {
    Rcpp::checkUserInterrupt();
    // next lambda by bisection on the effective sample size
    auto ess_of = [&](double dl) {
      double mx = R_NegInf;
      for (int p = 0; p < N; p++) mx = std::max(mx, dl * ll[p]);
      double s1 = 0.0, s2 = 0.0;
      for (int p = 0; p < N; p++) { double w = std::exp(dl * ll[p] - mx); s1 += w; s2 += w * w; }
      return s1 * s1 / s2;
    };
    double dl = 1.0 - lam;
    if (ess_of(dl) < ess_frac * N) {
      double lo = 0.0, hi = dl;
      for (int it = 0; it < 60; it++) {
        double mid = 0.5 * (lo + hi);
        if (ess_of(mid) < ess_frac * N) hi = mid; else lo = mid;
      }
      dl = std::max(lo, 1e-12);
    }
    // incremental weights and evidence
    std::vector<double> lw(N);
    double mx = R_NegInf;
    for (int p = 0; p < N; p++) { lw[p] = dl * ll[p]; mx = std::max(mx, lw[p]); }
    double sw = 0.0;
    for (int p = 0; p < N; p++) sw += std::exp(lw[p] - mx);
    logZ += mx + std::log(sw / N);
    lam = std::min(1.0, lam + dl);
    // systematic resampling
    std::vector<double> cum(N);
    double acc = 0.0;
    for (int p = 0; p < N; p++) { acc += std::exp(lw[p] - mx) / sw; cum[p] = acc; }
    std::vector<LapParticle> nparts(N);
    std::vector<double> nll(N);
    double u = R::unif_rand() / N;
    int j = 0;
    for (int p = 0; p < N; p++) {
      double t = u + (double) p / N;
      while (j < N - 1 && cum[j] < t) j++;
      nparts[p] = parts[j]; nll[p] = ll[j];
    }
    parts.swap(nparts); ll.swap(nll);
    // move
    double Ksum = 0.0;
    for (int p = 0; p < N; p++) {
      for (int mv = 0; mv < n_moves; mv++) {
        scan_all(parts[p], lam);
        alloc8(parts[p], lam);
        scan_all(parts[p], lam);
        if (update_M) update_conc(parts[p], lam);
      }
      ll[p] = loglik(parts[p]) + lratio_M(parts[p].M);
      Ksum += parts[p].K;
    }
    lam_path.push_back(lam); ess_path.push_back(ess_of(dl)); K_path.push_back(Ksum / N);
    step++;
  }
  NumericVector K_final(N), M_final(N);
  for (int p = 0; p < N; p++) { K_final[p] = parts[p].K; M_final[p] = parts[p].M; }
  return List::create(_["log_evidence"] = logZ, _["lambda"] = wrap(lam_path), _["K_mean"] = wrap(K_path),
                      _["n_steps"] = step, _["completed"] = (lam >= 1.0),
                      _["K"] = K_final, _["M"] = M_final, _["loglik"] = wrap(ll));
}


// ---------------------------------------------------------------------------
// Marginal likelihood by sequential Monte Carlo over the observations
// ---------------------------------------------------------------------------
// Observations are added one at a time in the order `ord` (a particle filter
// for the Dirichlet process mixture; cf. Fearnhead, 2004; Carvalho et al.,
// 2010). When observation i is added to a particle with n_cur observations,
// its allocation is drawn among the occupied components (weights n_k L_k) and
// m_aux fresh components drawn from the base measure (weights M/m_aux L_a);
// the incremental weight is the normalizing constant
//   { sum_k n_k L(z_i | theta_k) + (M / m_aux) sum_a L(z_i | theta_a) } / (n_cur + M),
// an unbiased estimate of the one-step predictive density. When the effective
// sample size falls below ess_frac * N the particles are resampled and moved by
// n_moves sweeps of the direct Laplace sampler on the observations added so far
// (resample-move; Gilks and Berzuini, 2001). The product of the average
// weights at the resampling times estimates m(z | gamma) without bias.

// [[Rcpp::export(.smc_data_lap_cpp)]]
List smc_data_lap_cpp(const arma::vec& z, const arma::mat& X, List hyper, IntegerVector gamma,
                      IntegerVector ord, int N, double ess_frac, int n_moves, int m_aux,
                      bool update_M, double M_fixed, int n_sm) {
  const int n = z.n_elem, P = X.n_cols;
  Hyper H;
  H.mu0 = as<arma::vec>(hyper["mu0"]);
  H.tau = as<double>(hyper["tau"]);
  H.a0 = as<double>(hyper["a_sigma2"]);
  H.d0 = as<double>(hyper["b_sigma2"]);
  H.aM = as<double>(hyper["a_M"]);
  H.bM = as<double>(hyper["b_M"]);
  H.kappa = 1.0;
  const arma::uvec idx = active_idx(gamma);
  const Model mod = make_model(idx, H, &z, &X);
  const int d = mod.d;

  auto mu_of = [&](int i, const arma::vec& b) {
    double m = 0.0;
    for (int q = 0; q < d; q++) m += mod.U(q, i) * b[idx[q]];
    return m;
  };
  auto draw_base = [&](double& s2, arma::vec& b) {
    s2 = 1.0 / R::rgamma(H.a0, 1.0 / H.d0);
    b.zeros(P);
    for (int q = 0; q < d; q++) b[idx[q]] = mod.b0[q] + std::sqrt(s2 / mod.pr[q]) * R::norm_rand();
  };

  std::vector<LapParticle> parts(N);
  std::vector<std::vector<int>> nks(N);
  for (int p = 0; p < N; p++) {
    parts[p].s.assign(n, -1);
    parts[p].K = 0;
    parts[p].M = update_M ? R::rgamma(H.aM, 1.0 / H.bM) : M_fixed;
  }
  std::vector<int> added;   // observations added so far
  added.reserve(n);

  // moves on the observations added so far
  auto scan_all = [&](LapParticle& pt) {
    std::vector<std::vector<arma::uword>> mem(pt.K);
    for (int i : added) mem[pt.s[i]].push_back(i);
    for (int k = 0; k < pt.K; k++) {
      arma::vec bk = pt.bet[k].elem(idx);
      theta_exact_scan(mem[k], z, mod, H, pt.sig2[k], bk);
      pt.bet[k].elem(idx) = bk;
    }
  };
  auto alloc8 = [&](LapParticle& pt, std::vector<int>& nk) {
    std::vector<double> aux_s2(m_aux), lw;
    std::vector<arma::vec> aux_b(m_aux);
    for (int i : added) {
      int k = pt.s[i];
      nk[k]--;
      int first_aux = 0;
      if (nk[k] == 0) {
        aux_s2[0] = pt.sig2[k]; aux_b[0] = pt.bet[k]; first_aux = 1;
        int last = pt.K - 1;
        if (k != last) {
          pt.sig2[k] = pt.sig2[last]; pt.bet[k] = pt.bet[last]; nk[k] = nk[last];
          for (int l : added) if (pt.s[l] == last) pt.s[l] = k;
        }
        pt.sig2.pop_back(); pt.bet.pop_back(); nk.pop_back(); pt.K--;
      }
      for (int a = first_aux; a < m_aux; a++) draw_base(aux_s2[a], aux_b[a]);
      lw.resize(pt.K + m_aux);
      for (int j = 0; j < pt.K; j++) lw[j] = std::log((double) nk[j]) + loglap(z[i], mu_of(i, pt.bet[j]), pt.sig2[j]);
      const double lMa = std::log(pt.M / m_aux);
      for (int a = 0; a < m_aux; a++) lw[pt.K + a] = lMa + loglap(z[i], mu_of(i, aux_b[a]), aux_s2[a]);
      int knew = sample_log_weights(lw);
      if (knew >= pt.K) {
        int a = knew - pt.K;
        pt.sig2.push_back(aux_s2[a]); pt.bet.push_back(aux_b[a]); nk.push_back(0);
        knew = pt.K; pt.K++;
      }
      nk[knew]++;
      pt.s[i] = knew;
    }
  };
  auto update_conc = [&](LapParticle& pt, int ncur) {
    double eta = R::rbeta(pt.M + 1.0, (double) ncur);
    double rate = H.bM - std::log(eta);
    double odds = (H.aM + pt.K - 1.0) / (ncur * rate);
    double shape = (R::unif_rand() < odds / (1.0 + odds)) ? H.aM + pt.K : H.aM + pt.K - 1.0;
    pt.M = R::rgamma(shape, 1.0 / rate);
  };

  std::vector<double> lw(N, 0.0), terms;
  std::vector<double> aux_s2(m_aux);
  std::vector<arma::vec> aux_b(m_aux);
  double logZ = 0.0;
  int n_resample = 0;
  std::vector<int> resample_at;
  for (int t = 0; t < n; t++) {
    if (t % 50 == 0) Rcpp::checkUserInterrupt();
    const int i = ord[t];
    const int ncur = t;
    for (int p = 0; p < N; p++) {
      LapParticle& pt = parts[p];
      std::vector<int>& nk = nks[p];
      for (int a = 0; a < m_aux; a++) draw_base(aux_s2[a], aux_b[a]);
      terms.resize(pt.K + m_aux);
      for (int k = 0; k < pt.K; k++) terms[k] = std::log((double) nk[k]) + loglap(z[i], mu_of(i, pt.bet[k]), pt.sig2[k]);
      const double lMa = std::log(pt.M / m_aux);
      for (int a = 0; a < m_aux; a++) terms[pt.K + a] = lMa + loglap(z[i], mu_of(i, aux_b[a]), aux_s2[a]);
      double mx = R_NegInf;
      for (double v : terms) mx = std::max(mx, v);
      double sum = 0.0;
      for (double v : terms) sum += std::exp(v - mx);
      lw[p] += mx + std::log(sum) - std::log(ncur + pt.M);
      int knew = sample_log_weights(terms);
      if (knew >= pt.K) {
        int a = knew - pt.K;
        pt.sig2.push_back(aux_s2[a]); pt.bet.push_back(aux_b[a]); nk.push_back(0);
        knew = pt.K; pt.K++;
      }
      nk[knew]++;
      pt.s[i] = knew;
    }
    added.push_back(i);
    // effective sample size
    double mx = R_NegInf;
    for (int p = 0; p < N; p++) mx = std::max(mx, lw[p]);
    double s1 = 0.0, s2 = 0.0;
    for (int p = 0; p < N; p++) { double w = std::exp(lw[p] - mx); s1 += w; s2 += w * w; }
    const double ess = s1 * s1 / s2;
    if (ess < ess_frac * N || t == n - 1) {
      logZ += mx + std::log(s1 / N);
      if (t == n - 1) break;
      // systematic resampling
      std::vector<double> cum(N);
      double acc = 0.0;
      for (int p = 0; p < N; p++) { acc += std::exp(lw[p] - mx) / s1; cum[p] = acc; }
      std::vector<LapParticle> np(N);
      std::vector<std::vector<int>> nnk(N);
      double u = R::unif_rand() / N;
      int j = 0;
      for (int p = 0; p < N; p++) {
        double tt = u + (double) p / N;
        while (j < N - 1 && cum[j] < tt) j++;
        np[p] = parts[j]; nnk[p] = nks[j];
      }
      parts.swap(np); nks.swap(nnk);
      std::fill(lw.begin(), lw.end(), 0.0);
      // move
      // augmented representation on the observations added so far: latent
      // scales v | theta, then allocations with theta integrated out (one
      // Algorithm 3 sweep and n_sm merge-split updates), then theta | s, v
      const int nsub = added.size();
      arma::uvec ids(nsub);
      for (int a2 = 0; a2 < nsub; a2++) ids[a2] = added[a2];
      const arma::vec z_sub = z.elem(ids);
      const arma::mat X_sub = X.rows(ids);
      Hyper Hc = H; Hc.kappa = 1.0; Hc.prepare(nsub);
      const Model msub = make_model(idx, Hc, &z_sub, &X_sub);
      auto augmented_move = [&](LapParticle& pt, std::vector<int>& nk) {
        CState cs(z_sub, X_sub, Hc);
        cs.K = pt.K; cs.M = pt.M; cs.s.resize(nsub);
        cs.v.set_size(nsub); cs.omega.set_size(nsub);
        for (int a2 = 0; a2 < nsub; a2++) {
          int i = added[a2], k = pt.s[i];
          cs.s[a2] = k;
          double r = z[i] - mu_of(i, pt.bet[k]);
          cs.v[a2] = std::max(r_gig_half(2.0 / pt.sig2[k], r * r / (2.0 * pt.sig2[k])), 1e-12);
          cs.omega[a2] = 1.0 / (2.0 * cs.v[a2]);
        }
        cs.rebuild_stats();
        cs.step_alloc(msub, false);
        cs.split_merge(msub, n_sm);
        pt.K = cs.K;
        pt.sig2.assign(pt.K, 1.0); pt.bet.assign(pt.K, arma::vec(P, arma::fill::zeros));
        Cache c;
        for (int k = 0; k < pt.K; k++) {
          refresh(c, cs.st[k], msub, Hc);
          arma::vec bg;
          draw_component(c, msub, Hc, pt.sig2[k], bg);
          pt.bet[k].elem(idx) = bg;
        }
        nk.assign(pt.K, 0);
        for (int a2 = 0; a2 < nsub; a2++) { pt.s[added[a2]] = cs.s[a2]; nk[cs.s[a2]]++; }
      };
      for (int p = 0; p < N; p++) {
        for (int mv = 0; mv < n_moves; mv++) {
          if (n_sm > 0) augmented_move(parts[p], nks[p]);
          scan_all(parts[p]);
          alloc8(parts[p], nks[p]);
          scan_all(parts[p]);
          if (update_M) update_conc(parts[p], ncur + 1);
        }
      }
      n_resample++;
      resample_at.push_back(t + 1);
    }
  }
  NumericVector K_final(N), M_final(N);
  for (int p = 0; p < N; p++) { K_final[p] = parts[p].K; M_final[p] = parts[p].M; }
  return List::create(_["log_evidence"] = logZ, _["n_resample"] = n_resample,
                      _["resample_at"] = wrap(resample_at), _["K"] = K_final, _["M"] = M_final);
}

// ---------------------------------------------------------------------------
// Exposed helpers for testing
// ---------------------------------------------------------------------------

// [[Rcpp::export(.log_marg_cpp)]]
double log_marg_cpp(const arma::vec& z, const arma::mat& X, const arma::vec& v, const IntegerVector& gamma,
                    List hyper, bool laplace) {
  Hyper H;
  H.mu0 = as<arma::vec>(hyper["mu0"]); H.tau = as<double>(hyper["tau"]);
  H.a0 = as<double>(hyper["a_sigma2"]); H.d0 = as<double>(hyper["b_sigma2"]);
  H.aM = 1; H.bM = 1; H.kappa = laplace ? 1.0 : 0.0;
  int n = z.n_elem, P = X.n_cols;
  H.prepare(n);
  Stats s; s.init(P);
  for (int i = 0; i < n; i++) {
    double w = laplace ? 1.0 / (2.0 * v[i]) : 1.0;
    s.add(X.row(i), z[i], w, laplace ? v[i] : 0.0, +1);
  }
  Cache c; refresh(c, s, make_model(active_idx(gamma), H), H);
  return c.logm;
}

// log m(I + {last}) - log m(I) via the rank-one update, for testing
// [[Rcpp::export(.log_marg_add_cpp)]]
double log_marg_add_cpp(const arma::vec& z, const arma::mat& X, const arma::vec& v, const IntegerVector& gamma,
                        List hyper, bool laplace) {
  Hyper H;
  H.mu0 = as<arma::vec>(hyper["mu0"]); H.tau = as<double>(hyper["tau"]);
  H.a0 = as<double>(hyper["a_sigma2"]); H.d0 = as<double>(hyper["b_sigma2"]);
  H.aM = 1; H.bM = 1; H.kappa = laplace ? 1.0 : 0.0;
  int n = z.n_elem, P = X.n_cols;
  H.prepare(n);
  arma::uvec idx = active_idx(gamma);
  Stats s; s.init(P);
  for (int i = 0; i < n - 1; i++) {
    double w = laplace ? 1.0 / (2.0 * v[i]) : 1.0;
    s.add(X.row(i), z[i], w, laplace ? v[i] : 0.0, +1);
  }
  Cache c;
  Model mdl = make_model(idx, H);
  if (n - 1 == 0) empty_cache(c, mdl); else refresh(c, s, mdl, H);
  arma::rowvec xl = X.row(n - 1);
  arma::vec u = xl.cols(idx).t();
  double e = z[n - 1] - arma::dot(u, H.mu0.elem(idx));
  double w = laplace ? 1.0 / (2.0 * v[n - 1]) : 1.0;
  std::vector<double> buf(idx.n_elem);
  return log_marg_add(c, u.memptr(), e, w, laplace ? v[n - 1] : 0.0, H, idx.n_elem, buf.data()) - c.logm;
}

// Draws from the exact coefficient update, for testing
// [[Rcpp::export(.r_laplace_coef)]]
NumericVector r_laplace_coef_R(int n, NumericVector kappa, NumericVector w, double inv_s2, double lam, double b0) {
  NumericVector out(n);
  for (int i = 0; i < n; i++) {
    std::vector<std::pair<double, double>> kw;
    for (int a = 0; a < kappa.size(); a++) kw.push_back(std::make_pair(kappa[a], w[a]));
    out[i] = r_laplace_coef(kw, inv_s2, lam, b0);
  }
  return out;
}
