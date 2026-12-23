// Evaluation of finite mixtures of Laplace or Gaussian kernels draw by draw:
// densities, survival functions and quantiles on the log-response scale.
#include <Rcpp.h>
#include <cmath>
using namespace Rcpp;

// Laplace(mu, b): density exp(-|z-mu|/b)/(2b);  Gaussian(mu, sd)
static inline double kern_pdf(double z, double mu, double sc, bool laplace) {
  if (laplace) return std::exp(-std::fabs(z - mu) / sc) / (2.0 * sc);
  return R::dnorm(z, mu, sc, 0);
}
static inline double kern_sf(double z, double mu, double sc, bool laplace) {
  if (laplace) return (z >= mu) ? 0.5 * std::exp(-(z - mu) / sc) : 1.0 - 0.5 * std::exp((z - mu) / sc);
  return R::pnorm(z, mu, sc, 0, 0);
}

// Components are given in long format: draw (1..ndraw), weight, location, scale.
// type: 0 = density, 1 = survival function.
// [[Rcpp::export(.mix_eval_cpp)]]
NumericMatrix mix_eval_cpp(IntegerVector draw, NumericVector w, NumericVector mu, NumericVector sc,
                           bool laplace, NumericVector grid, int ndraw, int type) {
  int nc = draw.size(), ng = grid.size();
  NumericMatrix out(ndraw, ng);
  for (int c = 0; c < nc; c++) {
    int r = draw[c] - 1;
    for (int g = 0; g < ng; g++) {
      double val = (type == 0) ? kern_pdf(grid[g], mu[c], sc[c], laplace) : kern_sf(grid[g], mu[c], sc[c], laplace);
      out(r, g) += w[c] * val;
    }
  }
  return out;
}

// Quantiles of each draw's mixture by bisection on the distribution function.
// [[Rcpp::export(.mix_quantile_cpp)]]
NumericMatrix mix_quantile_cpp(IntegerVector draw, NumericVector w, NumericVector mu, NumericVector sc,
                               bool laplace, NumericVector probs, int ndraw) {
  int nc = draw.size(), np = probs.size();
  // index components by draw (assumes components sorted by draw)
  std::vector<int> start(ndraw + 1, nc);
  for (int c = nc - 1; c >= 0; c--) start[draw[c] - 1] = c;
  for (int r = ndraw - 1; r >= 0; r--) if (start[r] > start[r + 1]) start[r] = start[r + 1];
  NumericMatrix out(ndraw, np);
  for (int r = 0; r < ndraw; r++) {
    int c0 = start[r], c1 = start[r + 1];
    if (c0 >= c1) { for (int j = 0; j < np; j++) out(r, j) = NA_REAL; continue; }
    double lo = R_PosInf, hi = R_NegInf, wsum = 0.0;
    for (int c = c0; c < c1; c++) {
      lo = std::min(lo, mu[c] - 60.0 * sc[c]);
      hi = std::max(hi, mu[c] + 60.0 * sc[c]);
      wsum += w[c];
    }
    for (int j = 0; j < np; j++) {
      double target = 1.0 - probs[j];           // survival level
      double a = lo, b = hi;
      for (int k = 0; k < 200; k++) {
        double m = 0.5 * (a + b), s = 0.0;
        for (int c = c0; c < c1; c++) s += w[c] * kern_sf(m, mu[c], sc[c], laplace);
        s /= wsum;
        if (s > target) a = m; else b = m;
        if (b - a < 1e-10 * (1.0 + std::fabs(m))) break;
      }
      out(r, j) = 0.5 * (a + b);
    }
  }
  return out;
}
