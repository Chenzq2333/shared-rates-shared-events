// Exact log masses conditional on global parameters. The shared Poisson count
// is summed out, and the Gamma activity is integrated out analytically.
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

static inline double log_add(double x, double y) {
    if (x < y) std::swap(x,y);
    if (!std::isfinite(y)) return x;
    return x + std::log1p(std::exp(y-x));
}

extern "C" double road_loglik(int n, int max_count, const double* z,
    const double* exposure, const int* counts, const double* log_fact,
    const double* pars, int full_only, double* out) {
    const double neginf = -std::numeric_limits<double>::infinity();
    const double b=std::exp(pars[10]), alpha=std::exp(pars[11]);
    const double theta=std::exp(pars[12]), size=std::exp(pars[13]), t=pars[14];
    const double logw = -std::log1p(std::exp(-t)), log1mw = -std::log1p(std::exp(t));
    std::vector<double> rise(max_count+1,0.0);
    for (int j=1; j<=max_count; ++j) rise[j]=rise[j-1]+std::log(alpha+j-1.0);
    double total=0.0;
    for (int i=0;i<n;++i) {
        const int c=counts[2*i], v=counts[2*i+1], extra=v-c;
        double a=0.0, h=0.0;
        for (int j=0;j<5;++j) { a+=z[5*i+j]*pars[j]; h+=z[5*i+j]*pars[5+j]; }
        const double l=std::exp(a), lv=std::exp(h), bi=b*exposure[i];
        const double logbi=pars[10]+std::log(exposure[i]);
        const double denom=std::log(alpha+l+lv), den1=std::log(alpha+l);
        const double l0=-bi-alpha*std::log1p((l+lv)/alpha);
        const double c0=-bi-alpha*std::log1p(l/alpha);
        double full=neginf, crash=neginf;
        for (int k=0; k<=c; ++k) {
            const int cc=c-k, vv=v-k;
            const double baseline=k*logbi-log_fact[k];
            if (vv>=0) full=log_add(full,baseline+rise[cc+vv]-log_fact[cc]-log_fact[vv]
                 +cc*(a-denom)+vv*(h-denom));
            if (!full_only || out) crash=log_add(crash,baseline+rise[cc]-log_fact[cc]+cc*(a-den1));
        }
        full+=l0; crash+=c0;
        double marked=neginf;
        if (c==0 && v==0) marked=crash;
        if (c>0 && extra>=0 && (!full_only || out)) {
            const double shape=c*size;
            double lr=0.0;
            for (int j=0;j<extra;++j) lr += std::log(shape+j);
            marked=crash+lr-log_fact[extra]-shape*std::log1p(theta/size)
                +extra*(pars[12]-std::log(theta+size));
        }
        const double mix=log_add(logw+full, log1mw+marked);
        total+=full_only?full:mix;
        if (out) {
            out[4*i]=marked; out[4*i+1]=full; out[4*i+2]=mix;
            out[4*i+3]=full_only?l0:log_add(logw+l0,log1mw+c0);
        }
    }
    return std::isfinite(total)?total:neginf;
}
