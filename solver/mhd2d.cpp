// mhd2d.cpp — Deterministic 2D incompressible visco-resistive Hall-MHD pseudo-spectral solver.
// Equations (periodic [0, Lx) x [0, Ly), 2/3 dealiasing, classical RK4):
//   d_t omega + {phi, omega} = {psi, j} + nu * lap(omega) + B0 * d_x(j_lin_off)
//   d_t psi   + {phi, psi}   = d_i * {B_z, psi} + eta * lap(psi)
//   d_t v_z   + {phi, v_z}   = {psi, B_z} + nu * lap(v_z)
//   d_t B_z   + {phi, B_z}   = {psi, v_z} + d_i * {psi, j} + eta * lap(B_z)
// where omega = lap(phi), j = lap(psi), u = (-d_y phi, d_x phi), B_perp = (-d_y psi, d_x psi),
// {f, g} = d_x f d_y g - d_y f d_x g.
// For whistler mode, a uniform background field B0 x_hat is represented analytically via
// psi_tot = -B0 * y + psi, so {psi_tot, g} = B0 * d_x g + {psi, g}.
// Energy: E = 0.5 * mean(|grad phi|^2 + |grad psi|^2 + v_z^2 + B_z^2) * (Lx * Ly).
// Exact dissipation rate: dE/dt = -(nu * mean(omega^2 + |grad v_z|^2) + eta * mean(j^2 + |grad B_z|^2)) * (Lx * Ly).
// Zero external dependencies; compile with: g++ -O3 -std=c++17 -Wall -Wextra -o mhd2d mhd2d.cpp

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using cd = std::complex<double>;
constexpr double PI = 3.141592653589793238462643383279502884;

struct FFT1D {
    int n = 0;
    std::vector<int> rev;
    std::vector<cd> tw_fwd, tw_inv;

    FFT1D() = default;
    explicit FFT1D(int n_) : n(n_) {
        if (n <= 0 || (n & (n - 1)) != 0) throw std::runtime_error("FFT size must be a power of 2");
        rev.assign(n, 0);
        int bits = 0;
        while ((1 << bits) < n) ++bits;
        for (int i = 0; i < n; ++i) {
            int r = 0;
            for (int b = 0; b < bits; ++b) if ((i >> b) & 1) r |= (1 << (bits - 1 - b));
            rev[i] = r;
        }
        tw_fwd.resize(n / 2);
        tw_inv.resize(n / 2);
        for (int k = 0; k < n / 2; ++k) {
            double ang = -2.0 * PI * k / n;
            tw_fwd[k] = cd(std::cos(ang), std::sin(ang));
            tw_inv[k] = cd(std::cos(-ang), std::sin(-ang));
        }
    }

    void run(cd* a, bool inverse) const {
        for (int i = 0; i < n; ++i) {
            int j = rev[i];
            if (i < j) std::swap(a[i], a[j]);
        }
        const auto& tw = inverse ? tw_inv : tw_fwd;
        for (int len = 2; len <= n; len <<= 1) {
            int half = len >> 1;
            int step = n / len;
            for (int i = 0; i < n; i += len) {
                for (int j = 0; j < half; ++j) {
                    cd u = a[i + j];
                    cd v = a[i + j + half] * tw[j * step];
                    a[i + j] = u + v;
                    a[i + j + half] = u - v;
                }
            }
        }
        if (inverse) {
            double inv_n = 1.0 / static_cast<double>(n);
            for (int i = 0; i < n; ++i) a[i] *= inv_n;
        }
    }
};

struct Spectral2D {
    int nx, ny, ntot;
    double lx, ly;
    FFT1D fx, fy;
    std::vector<double> kx, ky, k2, inv_k2;
    std::vector<uint8_t> dealiased; // 1 = keep, 0 = zero
    std::vector<int> active_ix, active_iy, active_idx;
    mutable std::vector<cd> buf_row, buf_col;

    struct Mode { int ix, iy; cd c; };

    Spectral2D(int nx_, int ny_, double lx_, double ly_)
        : nx(nx_), ny(ny_), ntot(nx_ * ny_), lx(lx_), ly(ly_), fx(nx_), fy(ny_),
          kx(nx_), ky(ny_), k2(ntot), inv_k2(ntot), dealiased(ntot),
          buf_row(nx_), buf_col(ny_) {
        double dk_x = 2.0 * PI / lx;
        double dk_y = 2.0 * PI / ly;
        int mx_cut = nx / 3;
        int my_cut = ny / 3;
        for (int ix = 0; ix < nx; ++ix) {
            int m = (ix <= nx / 2) ? ix : (ix - nx);
            kx[ix] = m * dk_x;
        }
        for (int iy = 0; iy < ny; ++iy) {
            int m = (iy <= ny / 2) ? iy : (iy - ny);
            ky[iy] = m * dk_y;
        }
        for (int iy = 0; iy < ny; ++iy) {
            int my = (iy <= ny / 2) ? iy : (iy - ny);
            for (int ix = 0; ix < nx; ++ix) {
                int mx = (ix <= nx / 2) ? ix : (ix - nx);
                int idx = iy * nx + ix;
                double kk = kx[ix] * kx[ix] + ky[iy] * ky[iy];
                k2[idx] = kk;
                inv_k2[idx] = (kk > 0.0) ? (-1.0 / kk) : 0.0; // phi = -omega/k^2 since omega = lap(phi)
                dealiased[idx] = (std::abs(mx) < mx_cut && std::abs(my) < my_cut) ? 1 : 0;
                if (dealiased[idx]) {
                    active_ix.push_back(ix);
                    active_iy.push_back(iy);
                    active_idx.push_back(idx);
                }
            }
        }
    }

    std::vector<Mode> pack_modes(const std::vector<cd>& fh, double thresh2 = 1e-28) const {
        std::vector<Mode> ms;
        ms.reserve(active_idx.size() / 4 + 16);
        for (size_t t = 0; t < active_idx.size(); ++t) {
            cd c = fh[active_idx[t]];
            if (std::norm(c) > thresh2) ms.push_back(Mode{active_ix[t], active_iy[t], c});
        }
        return ms;
    }

    struct Jet2 { double f, fx, fy, fxx, fxy, fyy; };

    Jet2 eval_jet2_modes(const std::vector<Mode>& ms, double x, double y,
                         std::vector<cd>& ex, std::vector<cd>& ey) const {
        for (int ix = 0; ix < nx; ++ix) { double a = kx[ix] * x; ex[ix] = cd(std::cos(a), std::sin(a)); }
        for (int iy = 0; iy < ny; ++iy) { double a = ky[iy] * y; ey[iy] = cd(std::cos(a), std::sin(a)); }
        Jet2 j{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        for (const auto& m : ms) {
            double kxv = kx[m.ix], kyv = ky[m.iy];
            cd v = m.c * ex[m.ix] * ey[m.iy];
            double vr = v.real(), vi = v.imag();
            j.f += vr;
            j.fx -= kxv * vi;
            j.fy -= kyv * vi;
            j.fxx -= kxv * kxv * vr;
            j.fxy -= kxv * kyv * vr;
            j.fyy -= kyv * kyv * vr;
        }
        double inv_n = 1.0 / static_cast<double>(ntot);
        j.f *= inv_n; j.fx *= inv_n; j.fy *= inv_n;
        j.fxx *= inv_n; j.fxy *= inv_n; j.fyy *= inv_n;
        return j;
    }

    double eval_scalar_modes(const std::vector<Mode>& ms, double x, double y,
                             std::vector<cd>& ex, std::vector<cd>& ey) const {
        for (int ix = 0; ix < nx; ++ix) { double a = kx[ix] * x; ex[ix] = cd(std::cos(a), std::sin(a)); }
        for (int iy = 0; iy < ny; ++iy) { double a = ky[iy] * y; ey[iy] = cd(std::cos(a), std::sin(a)); }
        double s = 0.0;
        for (const auto& m : ms) s += (m.c * ex[m.ix] * ey[m.iy]).real();
        return s / static_cast<double>(ntot);
    }

    void fft2(std::vector<cd>& a, bool inverse) const {
        for (int iy = 0; iy < ny; ++iy) {
            fx.run(&a[iy * nx], inverse);
        }
        for (int ix = 0; ix < nx; ++ix) {
            for (int iy = 0; iy < ny; ++iy) buf_col[iy] = a[iy * nx + ix];
            fy.run(buf_col.data(), inverse);
            for (int iy = 0; iy < ny; ++iy) a[iy * nx + ix] = buf_col[iy];
        }
    }

    void dealias(std::vector<cd>& fh) const {
        for (int i = 0; i < ntot; ++i) if (!dealiased[i]) fh[i] = cd(0.0, 0.0);
    }

    void grad_to_real(const std::vector<cd>& fh, std::vector<double>& fxr, std::vector<double>& fyr,
                      std::vector<cd>& tmp) const {
        for (int iy = 0; iy < ny; ++iy) {
            for (int ix = 0; ix < nx; ++ix) {
                int idx = iy * nx + ix;
                tmp[idx] = cd(0.0, kx[ix]) * fh[idx];
            }
        }
        fft2(tmp, true);
        for (int i = 0; i < ntot; ++i) fxr[i] = tmp[i].real();

        for (int iy = 0; iy < ny; ++iy) {
            double kyv = ky[iy];
            for (int ix = 0; ix < nx; ++ix) {
                int idx = iy * nx + ix;
                tmp[idx] = cd(0.0, kyv) * fh[idx];
            }
        }
        fft2(tmp, true);
        for (int i = 0; i < ntot; ++i) fyr[i] = tmp[i].real();
    }

    void poisson_bracket(const std::vector<double>& fxr, const std::vector<double>& fyr,
                         const std::vector<double>& gxr, const std::vector<double>& gyr,
                         std::vector<cd>& out_h, std::vector<cd>& tmp) const {
        for (int i = 0; i < ntot; ++i) {
            tmp[i] = cd(fxr[i] * gyr[i] - fyr[i] * gxr[i], 0.0);
        }
        fft2(tmp, false);
        for (int i = 0; i < ntot; ++i) out_h[i] = dealiased[i] ? tmp[i] : cd(0.0, 0.0);
    }

    void real_to_hat(const std::vector<double>& r, std::vector<cd>& h) const {
        for (int i = 0; i < ntot; ++i) h[i] = cd(r[i], 0.0);
        fft2(h, false);
        dealias(h);
    }

    void hat_to_real(const std::vector<cd>& h, std::vector<double>& r, std::vector<cd>& tmp) const {
        tmp = h;
        fft2(tmp, true);
        for (int i = 0; i < ntot; ++i) r[i] = tmp[i].real();
    }
};

struct State {
    std::vector<cd> omega, psi, vz, bz;
    explicit State(int n = 0) : omega(n), psi(n), vz(n), bz(n) {}
    void resize(int n) {
        omega.assign(n, cd(0, 0));
        psi.assign(n, cd(0, 0));
        vz.assign(n, cd(0, 0));
        bz.assign(n, cd(0, 0));
    }
};

struct Params {
    std::string mode = "tearing";
    int nx = 128, ny = 128;
    double lx = 4.0 * PI, ly = 2.0 * PI;
    double eta = 1e-2, nu = 1e-2, di = 0.0, b0 = 1.0, b0_lin = 0.0;
    double w0 = 0.35, eps = 0.02, eps_noise = 0.0;
    double dt = 1e-2, t_end = 20.0;
    int diag_every = 10;
    int k_wx = 1, k_wy = 1;
    bool track_2d = false;
    int track_every = 0;
    std::string out_csv = "";
    std::string out_summary = "";
    std::string out_track2d = "";
};

struct Workspace {
    std::vector<cd> phi, j, tmp, pb1, pb2, pb3, pb4, pb5, pb6, pb7, pb8;
    std::vector<double> phi_x, phi_y, om_x, om_y, psi_x, psi_y, j_x, j_y, vz_x, vz_y, bz_x, bz_y;
    explicit Workspace(int n)
        : phi(n), j(n), tmp(n), pb1(n), pb2(n), pb3(n), pb4(n), pb5(n), pb6(n), pb7(n), pb8(n),
          phi_x(n), phi_y(n), om_x(n), om_y(n), psi_x(n), psi_y(n),
          j_x(n), j_y(n), vz_x(n), vz_y(n), bz_x(n), bz_y(n) {}
};

void compute_rhs(const Spectral2D& sp, const Params& p, const State& s, State& rhs, Workspace& w) {
    const int n = sp.ntot;
    bool use_hall = (p.di != 0.0);
    bool use_z = use_hall || (p.mode == "ideal");

    for (int i = 0; i < n; ++i) {
        w.phi[i] = sp.inv_k2[i] * s.omega[i];
        w.j[i] = -sp.k2[i] * s.psi[i];
    }

    sp.grad_to_real(w.phi, w.phi_x, w.phi_y, w.tmp);
    sp.grad_to_real(s.omega, w.om_x, w.om_y, w.tmp);
    sp.grad_to_real(s.psi, w.psi_x, w.psi_y, w.tmp);
    sp.grad_to_real(w.j, w.j_x, w.j_y, w.tmp);

    sp.poisson_bracket(w.phi_x, w.phi_y, w.om_x, w.om_y, w.pb1, w.tmp);   // {phi, omega}
    sp.poisson_bracket(w.psi_x, w.psi_y, w.j_x, w.j_y, w.pb2, w.tmp);     // {psi, j}
    sp.poisson_bracket(w.phi_x, w.phi_y, w.psi_x, w.psi_y, w.pb3, w.tmp); // {phi, psi}

    if (use_z) {
        sp.grad_to_real(s.vz, w.vz_x, w.vz_y, w.tmp);
        sp.grad_to_real(s.bz, w.bz_x, w.bz_y, w.tmp);
        sp.poisson_bracket(w.bz_x, w.bz_y, w.psi_x, w.psi_y, w.pb4, w.tmp); // {bz, psi}
        sp.poisson_bracket(w.phi_x, w.phi_y, w.vz_x, w.vz_y, w.pb5, w.tmp); // {phi, vz}
        sp.poisson_bracket(w.psi_x, w.psi_y, w.bz_x, w.bz_y, w.pb6, w.tmp); // {psi, bz}
        sp.poisson_bracket(w.phi_x, w.phi_y, w.bz_x, w.bz_y, w.pb7, w.tmp); // {phi, bz}
        sp.poisson_bracket(w.psi_x, w.psi_y, w.vz_x, w.vz_y, w.pb8, w.tmp); // {psi, vz}
    }

    for (int iy = 0; iy < sp.ny; ++iy) {
        for (int ix = 0; ix < sp.nx; ++ix) {
            int i = iy * sp.nx + ix;
            if (!sp.dealiased[i]) {
                rhs.omega[i] = rhs.psi[i] = rhs.vz[i] = rhs.bz[i] = cd(0.0, 0.0);
                continue;
            }
            cd ikx(0.0, sp.kx[ix]);
            double kk = sp.k2[i];
            cd lin_om = (p.b0_lin != 0.0) ? (p.b0_lin * ikx * w.j[i]) : cd(0.0, 0.0);
            cd lin_psi = (p.b0_lin != 0.0) ? (p.b0_lin * ikx * w.phi[i]) : cd(0.0, 0.0);
            if (p.b0_lin != 0.0 && use_hall) lin_psi += -p.di * p.b0_lin * ikx * s.bz[i];

            rhs.omega[i] = -w.pb1[i] + w.pb2[i] + lin_om - p.nu * kk * s.omega[i];
            rhs.psi[i] = -w.pb3[i] + lin_psi - p.eta * kk * s.psi[i];
            if (use_z) {
                if (use_hall) rhs.psi[i] += p.di * w.pb4[i];
                cd lin_vz = (p.b0_lin != 0.0) ? (p.b0_lin * ikx * s.bz[i]) : cd(0.0, 0.0);
                cd lin_bz = (p.b0_lin != 0.0) ? (p.b0_lin * ikx * s.vz[i]) : cd(0.0, 0.0);
                if (p.b0_lin != 0.0 && use_hall) lin_bz += p.di * p.b0_lin * ikx * w.j[i];
                rhs.vz[i] = -w.pb5[i] + w.pb6[i] + lin_vz - p.nu * kk * s.vz[i];
                rhs.bz[i] = -w.pb7[i] + w.pb8[i] + lin_bz - p.eta * kk * s.bz[i];
                if (use_hall) rhs.bz[i] += p.di * w.pb2[i];
            } else {
                rhs.vz[i] = cd(0.0, 0.0);
                rhs.bz[i] = cd(0.0, 0.0);
            }
        }
    }
}

struct Diags {
    double e_kin = 0.0, e_mag = 0.0, e_vz = 0.0, e_bz = 0.0, e_tot = 0.0;
    double diss_nu = 0.0, diss_eta = 0.0, h_cross = 0.0;
    double psi_x = 0.0, psi_o = 0.0, j_x = 0.0, j_max = 0.0, bz_max = 0.0;
    double u_max = 0.0, b_max = 0.0;
    int n_xpts = 0, n_opts = 0;
};

Diags compute_diags(const Spectral2D& sp, const Params& p, const State& s, Workspace& w) {
    Diags d;
    const double area = sp.lx * sp.ly;
    // Parseval: mean(|f|^2) = (1/N^2) * sum |f_hat|^2
    const double inv_n2 = 1.0 / (static_cast<double>(sp.ntot) * static_cast<double>(sp.ntot));
    double s_ek = 0, s_em = 0, s_evz = 0, s_ebz = 0, s_dnu = 0, s_deta = 0, s_hc = 0;
    for (int i = 0; i < sp.ntot; ++i) {
        double kk = sp.k2[i];
        cd phi_i = sp.inv_k2[i] * s.omega[i];
        cd j_i = -kk * s.psi[i];
        w.phi[i] = phi_i;
        w.j[i] = j_i;
        s_ek += kk * std::norm(phi_i);
        s_em += kk * std::norm(s.psi[i]);
        s_evz += std::norm(s.vz[i]);
        s_ebz += std::norm(s.bz[i]);
        s_dnu += std::norm(s.omega[i]) + kk * std::norm(s.vz[i]);
        s_deta += std::norm(j_i) + kk * std::norm(s.bz[i]);
        // Cross helicity H_c = mean(u.B_perp + vz*bz) = mean(grad phi . grad psi + vz*bz)
        s_hc += kk * (phi_i * std::conj(s.psi[i])).real() + (s.vz[i] * std::conj(s.bz[i])).real();
    }
    d.e_kin = 0.5 * area * inv_n2 * s_ek;
    d.e_mag = 0.5 * area * inv_n2 * s_em;
    d.e_vz = 0.5 * area * inv_n2 * s_evz;
    d.e_bz = 0.5 * area * inv_n2 * s_ebz;
    d.e_tot = d.e_kin + d.e_mag + d.e_vz + d.e_bz;
    d.diss_nu = area * inv_n2 * p.nu * s_dnu;
    d.diss_eta = area * inv_n2 * p.eta * s_deta;
    d.h_cross = area * inv_n2 * s_hc;

    // Real-space extrema and midplane (y = 0, iy = 0) X/O points for double periodic current sheet
    std::vector<double> psi_r(sp.ntot), j_r(sp.ntot), bz_r(sp.ntot);
    sp.hat_to_real(s.psi, psi_r, w.tmp);
    sp.hat_to_real(w.j, j_r, w.tmp);
    sp.hat_to_real(s.bz, bz_r, w.tmp);
    sp.grad_to_real(w.phi, w.phi_x, w.phi_y, w.tmp);
    sp.grad_to_real(s.psi, w.psi_x, w.psi_y, w.tmp);

    for (int i = 0; i < sp.ntot; ++i) {
        double u = std::hypot(w.phi_y[i], w.phi_x[i]);
        double b = std::hypot(w.psi_y[i], w.psi_x[i]);
        if (u > d.u_max) d.u_max = u;
        if (b > d.b_max) d.b_max = b;
        if (std::abs(j_r[i]) > d.j_max) d.j_max = std::abs(j_r[i]);
        if (std::abs(bz_r[i]) > d.bz_max) d.bz_max = std::abs(bz_r[i]);
    }

    // Track y = 0 current sheet (row iy = 0): B_x(x,0) ~ 0, B_y = d_x psi = w.psi_x
    // Local extrema of psi(x, 0) are X-points and O-points.
    // With B_x0'(0) > 0, psi_0(y) has a local minimum at y=0, so minima of psi(x,0) are O-points
    // and maxima of psi(x,0) are X-points (and we count all extrema along row 0!).
    double max_p = -1e300, min_p = 1e300;
    int ix_min = 0;
    for (int ix = 0; ix < sp.nx; ++ix) {
        double pv = psi_r[ix];
        double pv_l = psi_r[(ix + sp.nx - 1) % sp.nx];
        double pv_r = psi_r[(ix + 1) % sp.nx];
        if (pv > max_p) { max_p = pv; }
        if (pv < min_p) { min_p = pv; ix_min = ix; }
        if (pv > pv_l && pv >= pv_r) ++d.n_xpts;
        if (pv < pv_l && pv <= pv_r) ++d.n_opts;
    }
    // Check sign of d_yy psi at (0,0): for Bx = B0 tanh(sin(y)/w0) = -d_y psi, d_yy psi(0) = -B0/w0 < 0 -> local max in y
    // So minimum of psi(x,0) is a saddle (X-point) and maximum of psi(x,0) is a global max (O-point)!
    d.psi_x = min_p;
    d.psi_o = max_p;
    d.j_x = j_r[ix_min];
    return d;
}

void rk4_step(const Spectral2D& sp, const Params& p, State& s,
              State& k1, State& k2, State& k3, State& k4, State& tmp, Workspace& w, double dt) {
    const int n = sp.ntot;
    compute_rhs(sp, p, s, k1, w);
    for (int i = 0; i < n; ++i) {
        tmp.omega[i] = s.omega[i] + 0.5 * dt * k1.omega[i];
        tmp.psi[i] = s.psi[i] + 0.5 * dt * k1.psi[i];
        tmp.vz[i] = s.vz[i] + 0.5 * dt * k1.vz[i];
        tmp.bz[i] = s.bz[i] + 0.5 * dt * k1.bz[i];
    }
    compute_rhs(sp, p, tmp, k2, w);
    for (int i = 0; i < n; ++i) {
        tmp.omega[i] = s.omega[i] + 0.5 * dt * k2.omega[i];
        tmp.psi[i] = s.psi[i] + 0.5 * dt * k2.psi[i];
        tmp.vz[i] = s.vz[i] + 0.5 * dt * k2.vz[i];
        tmp.bz[i] = s.bz[i] + 0.5 * dt * k2.bz[i];
    }
    compute_rhs(sp, p, tmp, k3, w);
    for (int i = 0; i < n; ++i) {
        tmp.omega[i] = s.omega[i] + dt * k3.omega[i];
        tmp.psi[i] = s.psi[i] + dt * k3.psi[i];
        tmp.vz[i] = s.vz[i] + dt * k3.vz[i];
        tmp.bz[i] = s.bz[i] + dt * k3.bz[i];
    }
    compute_rhs(sp, p, tmp, k4, w);
    double c6 = dt / 6.0;
    for (int i = 0; i < n; ++i) {
        s.omega[i] += c6 * (k1.omega[i] + 2.0 * k2.omega[i] + 2.0 * k3.omega[i] + k4.omega[i]);
        s.psi[i] += c6 * (k1.psi[i] + 2.0 * k2.psi[i] + 2.0 * k3.psi[i] + k4.psi[i]);
        s.vz[i] += c6 * (k1.vz[i] + 2.0 * k2.vz[i] + 2.0 * k3.vz[i] + k4.vz[i]);
        s.bz[i] += c6 * (k1.bz[i] + 2.0 * k2.bz[i] + 2.0 * k3.bz[i] + k4.bz[i]);
    }
}

void init_state(const Spectral2D& sp, const Params& p, State& s) {
    const int n = sp.ntot;
    std::vector<double> om(n, 0.0), psi(n, 0.0), vz(n, 0.0), bz(n, 0.0);
    if (p.mode == "ideal") {
        // Smooth Orszag-Tang-like 2D incompressible Hall-MHD initial state
        for (int iy = 0; iy < sp.ny; ++iy) {
            double y = 2.0 * PI * iy / sp.ny;
            for (int ix = 0; ix < sp.nx; ++ix) {
                double x = 2.0 * PI * ix / sp.nx;
                int i = iy * sp.nx + ix;
                // phi = 2 cos(x) + 2 cos(y) -> omega = -2 cos(x) - 2 cos(y)
                om[i] = -std::cos(x) - std::cos(y);
                psi[i] = 0.5 * std::cos(2.0 * x) + std::cos(y);
                vz[i] = 0.3 * std::sin(x - y);
                bz[i] = 0.4 * std::cos(x + 2.0 * y);
            }
        }
        sp.real_to_hat(om, s.omega);
        sp.real_to_hat(psi, s.psi);
        sp.real_to_hat(vz, s.vz);
        sp.real_to_hat(bz, s.bz);
    } else if (p.mode == "whistler") {
        // Exact 4-field linear Hall-MHD eigenmode on uniform B0_lin x_hat:
        //   (omega^2 - omega_A^2)^2 = (omega * omega_A * k * di)^2
        //   omega_+ = 0.5 * omega_A * (sqrt((k*di)^2 + 4) + k*di)   [whistler branch]
        // with omega_A = kx * B0_lin, bz = +k * psi, phi = -(omega_A/omega_+) * psi => omega = +k^2 * (omega_A/omega_+) * psi,
        // vz = -(omega_A/omega_+) * bz. Exact damping for nu = eta is exp(-eta * k^2 * t).
        double kx_v = p.k_wx * 2.0 * PI / sp.lx;
        double ky_v = p.k_wy * 2.0 * PI / sp.ly;
        double k = std::hypot(kx_v, ky_v);
        double om_a = kx_v * p.b0_lin;
        double om_p = 0.5 * om_a * (std::sqrt((k * p.di) * (k * p.di) + 4.0) + k * p.di);
        double ratio = om_a / om_p;
        for (int iy = 0; iy < sp.ny; ++iy) {
            double y = iy * sp.ly / sp.ny;
            for (int ix = 0; ix < sp.nx; ++ix) {
                double x = ix * sp.lx / sp.nx;
                int i = iy * sp.nx + ix;
                double ph = kx_v * x + ky_v * y;
                double cph = std::cos(ph);
                psi[i] = p.eps * cph;
                bz[i] = p.eps * k * cph;
                // phi = -ratio * psi => omega = lap(phi) = -k^2 * phi = +k^2 * ratio * psi
                om[i] = p.eps * (k * k * ratio) * cph;
                vz[i] = -p.eps * (k * ratio) * cph;
            }
        }
        sp.real_to_hat(om, s.omega);
        sp.real_to_hat(psi, s.psi);
        sp.real_to_hat(vz, s.vz);
        sp.real_to_hat(bz, s.bz);
    } else if (p.mode == "tearing" || p.mode == "plasmoid") {
        // Spectrally smooth C^inf periodic double current sheet:
        // Bx0(y) = B0 * tanh(sin(2*pi*y/Ly) / w0), psi0 computed exactly in Fourier space via Bx0 = -d_y psi0.
        std::vector<double> bx0(n, 0.0);
        double ky1 = 2.0 * PI / sp.ly;
        double kx1 = 2.0 * PI / sp.lx;
        for (int iy = 0; iy < sp.ny; ++iy) {
            double y = iy * sp.ly / sp.ny;
            double bval = p.b0 * std::tanh(std::sin(ky1 * y) / p.w0);
            for (int ix = 0; ix < sp.nx; ++ix) bx0[iy * sp.nx + ix] = bval;
        }
        std::vector<cd> bx_hat;
        bx_hat.resize(n);
        sp.real_to_hat(bx0, bx_hat);
        for (int iy = 0; iy < sp.ny; ++iy) {
            double kyv = sp.ky[iy];
            for (int ix = 0; ix < sp.nx; ++ix) {
                int i = iy * sp.nx + ix;
                if (ix == 0 && iy != 0 && std::abs(kyv) > 0.0) {
                    // Bx0 = -d_y psi0 => bx_hat = -i*ky*psi_hat => psi_hat = i*bx_hat/ky
                    s.psi[i] = cd(0.0, 1.0) * bx_hat[i] / kyv;
                } else {
                    s.psi[i] = cd(0.0, 0.0);
                }
            }
        }
        // Add coherent seed perturbation triggering X-point at (0, 0) and O-point at (Lx/2, 0)
        std::vector<double> dpsi(n, 0.0);
        for (int iy = 0; iy < sp.ny; ++iy) {
            double y = iy * sp.ly / sp.ny;
            double env = (p.mode == "plasmoid") ? (0.5 * (1.0 + std::cos(ky1 * y))) : 1.0;
            for (int ix = 0; ix < sp.nx; ++ix) {
                double x = ix * sp.lx / sp.nx;
                int i = iy * sp.nx + ix;
                double pert = -p.eps * std::cos(kx1 * x);
                if (p.eps_noise > 0.0) {
                    for (int m = 2; m <= 10; ++m) {
                        double phase = 0.73 * m * m + 1.19 * m;
                        pert += p.eps_noise * std::cos(m * kx1 * x + phase);
                    }
                }
                dpsi[i] = pert * env;
            }
        }
        std::vector<cd> dpsi_h(n);
        sp.real_to_hat(dpsi, dpsi_h);
        for (int i = 0; i < n; ++i) s.psi[i] += dpsi_h[i];
        s.omega.assign(n, cd(0.0, 0.0));
        s.vz.assign(n, cd(0.0, 0.0));
        s.bz.assign(n, cd(0.0, 0.0));
    } else {
        throw std::runtime_error("Unknown mode: " + p.mode);
    }
}

Params parse_args(int argc, char** argv) {
    Params p;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("Missing value for " + a);
            return argv[++i];
        };
        if (a == "--mode") p.mode = next();
        else if (a == "--nx") p.nx = std::stoi(next());
        else if (a == "--ny") p.ny = std::stoi(next());
        else if (a == "--lx") p.lx = std::stod(next());
        else if (a == "--ly") p.ly = std::stod(next());
        else if (a == "--eta") p.eta = std::stod(next());
        else if (a == "--nu") p.nu = std::stod(next());
        else if (a == "--di") p.di = std::stod(next());
        else if (a == "--b0") p.b0 = std::stod(next());
        else if (a == "--b0-lin") p.b0_lin = std::stod(next());
        else if (a == "--w0") p.w0 = std::stod(next());
        else if (a == "--eps") p.eps = std::stod(next());
        else if (a == "--eps-noise") p.eps_noise = std::stod(next());
        else if (a == "--dt") p.dt = std::stod(next());
        else if (a == "--t-end") p.t_end = std::stod(next());
        else if (a == "--diag-every") p.diag_every = std::stoi(next());
        else if (a == "--kwx") p.k_wx = std::stoi(next());
        else if (a == "--kwy") p.k_wy = std::stoi(next());
        else if (a == "--track-2d") p.track_2d = true;
        else if (a == "--track-every") p.track_every = std::stoi(next());
        else if (a == "--out-csv") p.out_csv = next();
        else if (a == "--out-summary") p.out_summary = next();
        else if (a == "--out-track2d") p.out_track2d = next();
        else throw std::runtime_error("Unknown arg: " + a);
    }
    return p;
}

struct CritPt2D {
    double x = 0.0, y = 0.0, psi = 0.0, grad_norm = 0.0, detH = 0.0, trH = 0.0;
    double j = 0.0, dt_psi = 0.0, eta_j = 0.0, ind_res = 0.0;
    std::string kind = "NONE";
};

double wrap_p(double v, double L) {
    double r = std::fmod(v, L);
    return (r < 0.0) ? (r + L) : r;
}

double pdist2(double x1, double y1, double x2, double y2, double lx, double ly) {
    double dx = std::abs(x1 - x2);
    dx = std::min(dx, lx - dx);
    double dy = std::abs(y1 - y2);
    dy = std::min(dy, ly - dy);
    return std::hypot(dx, dy);
}

bool refine_cp2d(const Spectral2D& sp, const std::vector<Spectral2D::Mode>& psi_ms,
                 double& x, double& y, Spectral2D::Jet2& jet,
                 std::vector<cd>& ex, std::vector<cd>& ey) {
    double max_step = 0.75 * std::min(sp.lx / sp.nx, sp.ly / sp.ny);
    for (int it = 0; it < 25; ++it) {
        jet = sp.eval_jet2_modes(psi_ms, x, y, ex, ey);
        double gn = std::hypot(jet.fx, jet.fy);
        if (gn < 1e-12) return true;
        double det = jet.fxx * jet.fyy - jet.fxy * jet.fxy;
        if (std::abs(det) < 1e-14) return false;
        double dx = -(jet.fyy * jet.fx - jet.fxy * jet.fy) / det;
        double dy = -(-jet.fxy * jet.fx + jet.fxx * jet.fy) / det;
        double step = std::hypot(dx, dy);
        if (step > max_step) { dx *= max_step / step; dy *= max_step / step; }
        x = wrap_p(x + dx, sp.lx);
        y = wrap_p(y + dy, sp.ly);
        if (step < 1e-13) {
            jet = sp.eval_jet2_modes(psi_ms, x, y, ex, ey);
            return std::hypot(jet.fx, jet.fy) < 1e-11;
        }
    }
    jet = sp.eval_jet2_modes(psi_ms, x, y, ex, ey);
    return std::hypot(jet.fx, jet.fy) < 1e-10;
}

int trace_unstable_to_cp(const Spectral2D& sp, const std::vector<Spectral2D::Mode>& psi_ms,
                         const std::vector<CritPt2D>& cps, int idx_self, int sign,
                         std::vector<cd>& ex, std::vector<cd>& ey, bool& monotone_ok) {
    const CritPt2D& xpt = cps[idx_self];
    auto jet0 = sp.eval_jet2_modes(psi_ms, xpt.x, xpt.y, ex, ey);
    double tr = jet0.fxx + jet0.fyy;
    double det = jet0.fxx * jet0.fyy - jet0.fxy * jet0.fxy;
    double disc = std::sqrt(std::max(0.0, tr * tr - 4.0 * det));
    double lam_p = 0.5 * (tr + disc);
    double vx = jet0.fxy, vy = lam_p - jet0.fxx;
    if (std::hypot(vx, vy) < 1e-12) { vx = lam_p - jet0.fyy; vy = jet0.fxy; }
    double vn = std::hypot(vx, vy);
    vx = sign * vx / vn;
    vy = sign * vy / vn;

    double ds = 0.025;
    double x = wrap_p(xpt.x + 0.03 * vx, sp.lx);
    double y = wrap_p(xpt.y + 0.03 * vy, sp.ly);
    double prev_psi = xpt.psi;
    monotone_ok = true;
    for (int step = 0; step < 1200; ++step) {
        auto j1 = sp.eval_jet2_modes(psi_ms, x, y, ex, ey);
        double gn1 = std::hypot(j1.fx, j1.fy);
        if (j1.f < prev_psi - 1e-9) monotone_ok = false;
        prev_psi = j1.f;
        if (pdist2(x, y, xpt.x, xpt.y, sp.lx, sp.ly) > 0.08) {
            for (size_t k = 0; k < cps.size(); ++k) {
                if (static_cast<int>(k) == idx_self) continue;
                if (pdist2(x, y, cps[k].x, cps[k].y, sp.lx, sp.ly) < 0.06) return static_cast<int>(k);
            }
        }
        double h = std::min(ds, std::max(0.002, 0.25 * gn1));
        double xm = wrap_p(x + 0.5 * h * j1.fx / std::max(1e-15, gn1), sp.lx);
        double ym = wrap_p(y + 0.5 * h * j1.fy / std::max(1e-15, gn1), sp.ly);
        auto j2 = sp.eval_jet2_modes(psi_ms, xm, ym, ex, ey);
        double gn2 = std::hypot(j2.fx, j2.fy);
        x = wrap_p(x + h * j2.fx / std::max(1e-15, gn2), sp.lx);
        y = wrap_p(y + h * j2.fy / std::max(1e-15, gn2), sp.ly);
    }
    return -1;
}

struct Track2DSnap {
    std::string kind_min = "NONE", kind_max = "NONE";
    double det_min = 0.0, det_max = 0.0, x_min = 0.0, x_max = 0.0, dpsi_mid = 0.0;
    CritPt2D X0, O0;
    std::string conn_p_kind = "NONE", conn_m_kind = "NONE";
    bool conn_p_is_O0 = false, conn_m_is_O0 = false;
    bool mono_p = false, mono_m = false;
    int nX = 0, nOmax = 0, nOmin = 0;
    double max_grad_norm = 0.0;
};

Track2DSnap analyze_2d_snapshot(const Spectral2D& sp, const Params& p, const State& s,
                                Workspace& w, State& rhs, const std::vector<double>& psi_r) {
    Track2DSnap out;
    compute_rhs(sp, p, s, rhs, w);
    auto psi_ms = sp.pack_modes(s.psi);
    auto dtpsi_ms = sp.pack_modes(rhs.psi);
    std::vector<cd> ex(sp.nx), ey(sp.ny);

    double min_p = 1e300, max_p = -1e300;
    int ix_min = 0, ix_max = 0;
    for (int ix = 0; ix < sp.nx; ++ix) {
        if (psi_r[ix] < min_p) { min_p = psi_r[ix]; ix_min = ix; }
        if (psi_r[ix] > max_p) { max_p = psi_r[ix]; ix_max = ix; }
    }
    out.x_min = ix_min * sp.lx / sp.nx;
    out.x_max = ix_max * sp.lx / sp.nx;
    out.dpsi_mid = max_p - min_p;
    auto jmin = sp.eval_jet2_modes(psi_ms, out.x_min, 0.0, ex, ey);
    auto jmax = sp.eval_jet2_modes(psi_ms, out.x_max, 0.0, ex, ey);
    out.det_min = jmin.fxx * jmin.fyy - jmin.fxy * jmin.fxy;
    out.det_max = jmax.fxx * jmax.fyy - jmax.fxy * jmax.fxy;
    out.kind_min = (out.det_min < 0.0) ? "SADDLE" : (((jmin.fxx + jmin.fyy) < 0.0) ? "MAX" : "MIN");
    out.kind_max = (out.det_max < 0.0) ? "SADDLE" : (((jmax.fxx + jmax.fyy) < 0.0) ? "MAX" : "MIN");

    std::vector<double> gx(sp.ntot), gy(sp.ntot);
    sp.grad_to_real(s.psi, gx, gy, w.tmp);
    std::vector<std::pair<double, double>> seeds;
    for (int iy = 0; iy < sp.ny; ++iy) {
        for (int ix = 0; ix < sp.nx; ++ix) {
            int i = iy * sp.nx + ix;
            double g2 = gx[i] * gx[i] + gy[i] * gy[i];
            bool is_min = true;
            for (int dy = -1; dy <= 1 && is_min; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    if (dx == 0 && dy == 0) continue;
                    int j = ((iy + dy + sp.ny) % sp.ny) * sp.nx + ((ix + dx + sp.nx) % sp.nx);
                    if (gx[j] * gx[j] + gy[j] * gy[j] < g2) { is_min = false; break; }
                }
            }
            if (is_min) seeds.emplace_back(ix * sp.lx / sp.nx, iy * sp.ly / sp.ny);
        }
    }
    for (int ix = 0; ix < sp.nx; ++ix) {
        double pv = psi_r[ix], pl = psi_r[(ix + sp.nx - 1) % sp.nx], pr = psi_r[(ix + 1) % sp.nx];
        if ((pv >= pl && pv >= pr) || (pv <= pl && pv <= pr)) seeds.emplace_back(ix * sp.lx / sp.nx, 0.0);
    }

    std::vector<CritPt2D> cps;
    for (auto [x, y] : seeds) {
        Spectral2D::Jet2 jet;
        if (!refine_cp2d(sp, psi_ms, x, y, jet, ex, ey)) continue;
        bool dup = false;
        for (const auto& c : cps) if (pdist2(x, y, c.x, c.y, sp.lx, sp.ly) < 1e-3) { dup = true; break; }
        if (dup) continue;
        CritPt2D c;
        c.x = x; c.y = y; c.psi = jet.f;
        c.grad_norm = std::hypot(jet.fx, jet.fy);
        c.detH = jet.fxx * jet.fyy - jet.fxy * jet.fxy;
        c.trH = jet.fxx + jet.fyy;
        c.j = c.trH;
        c.dt_psi = sp.eval_scalar_modes(dtpsi_ms, x, y, ex, ey);
        c.eta_j = p.eta * c.j;
        c.ind_res = c.dt_psi - c.eta_j;
        c.kind = (c.detH < 0.0) ? "X" : ((c.trH < 0.0) ? "O_max" : "O_min");
        if (c.grad_norm > out.max_grad_norm) out.max_grad_norm = c.grad_norm;
        cps.push_back(c);
    }

    int idx_X0 = -1, idx_O0 = -1;
    double best_X0 = 1e9, best_O0 = 1e9;
    for (size_t i = 0; i < cps.size(); ++i) {
        const auto& c = cps[i];
        double dy0 = std::min(c.y, sp.ly - c.y);
        if (dy0 < 1.2) {
            if (c.kind == "X") ++out.nX;
            else if (c.kind == "O_max") ++out.nOmax;
            else ++out.nOmin;
        }
        double dX = pdist2(c.x, c.y, 0.0, 0.0, sp.lx, sp.ly);
        double dO = pdist2(c.x, c.y, 0.5 * sp.lx, 0.0, sp.lx, sp.ly);
        if (dX < best_X0) { best_X0 = dX; idx_X0 = static_cast<int>(i); }
        if (dO < best_O0) { best_O0 = dO; idx_O0 = static_cast<int>(i); }
    }
    if (idx_X0 >= 0) out.X0 = cps[idx_X0];
    if (idx_O0 >= 0) out.O0 = cps[idx_O0];
    if (idx_X0 >= 0 && out.X0.kind == "X") {
        int kp = trace_unstable_to_cp(sp, psi_ms, cps, idx_X0, +1, ex, ey, out.mono_p);
        int km = trace_unstable_to_cp(sp, psi_ms, cps, idx_X0, -1, ex, ey, out.mono_m);
        if (kp >= 0) { out.conn_p_kind = cps[kp].kind; out.conn_p_is_O0 = (kp == idx_O0 && out.O0.kind == "O_max"); }
        if (km >= 0) { out.conn_m_kind = cps[km].kind; out.conn_m_is_O0 = (km == idx_O0 && out.O0.kind == "O_max"); }
    }
    return out;
}

int main(int argc, char** argv) {
    Params p = parse_args(argc, argv);
    Spectral2D sp(p.nx, p.ny, p.lx, p.ly);
    State s(sp.ntot), k1(sp.ntot), k2(sp.ntot), k3(sp.ntot), k4(sp.ntot), tmp(sp.ntot);
    Workspace w(sp.ntot);
    init_state(sp, p, s);

    int nsteps = static_cast<int>(std::llround(p.t_end / p.dt));
    if (p.track_every <= 0) p.track_every = p.diag_every;
    std::ofstream fcsv, ftrk;
    if (!p.out_csv.empty()) {
        fcsv.open(p.out_csv);
        fcsv << std::setprecision(15);
        fcsv << "step,t,e_kin,e_mag,e_vz,e_bz,e_tot,cum_diss_nu,cum_diss_eta,e_budget_rel_err,"
                "h_cross,psi_x,psi_o,dpsi_xo,e_rec_fd,e_rec_ohm,j_x,j_max,bz_max,n_xpts,n_opts,u_max,b_max\n";
    }
    if (p.track_2d && !p.out_track2d.empty()) {
        ftrk.open(p.out_track2d);
        ftrk << std::setprecision(12);
        ftrk << "t,x_min,kind_min,detH_min,x_max,kind_max,detH_max,dpsi_mid,erec_fd_mid,"
                "X0_x,X0_y,X0_psi,X0_kind,X0_etaj,X0_dtpsi,X0_indres,"
                "O0_x,O0_y,O0_psi,O0_kind,O0_etaj,O0_dtpsi,O0_indres,"
                "dpsi_X0O0,etaj_diff_X0O0,dtpsi_diff_X0O0,erec_fd_X0O0,"
                "conn_p_kind,conn_m_kind,conn_both_O0,mono_both,n_X_sheet,n_Omax_sheet,n_Omin_sheet,max_grad_norm\n";
    }
    State rhs_trk(p.track_2d ? sp.ntot : 0);
    std::vector<double> psi_trk_r(p.track_2d ? sp.ntot : 0);
    double trk_prev_dpsi = 0.0, trk_prev_t = 0.0, trk_prev_mid = 0.0;
    double trk_max_ind_res_X0 = 0.0, trk_peak_etaj_X0 = 0.0, trk_peak_etaj_diff = 0.0, trk_peak_dtpsi_diff = 0.0;
    double trk_max_grad_norm = 0.0, trk_peak_mid_fd = -1e300, trk_peak_mid_t = 0.0, trk_peak_mid_ind_res = 0.0;
    std::string trk_peak_mid_kmin = "NA", trk_peak_mid_kmax = "NA";
    bool trk_all_conn = p.track_2d;

    auto record_track2d = [&](int step, double t) {
        if (!p.track_2d) return;
        sp.hat_to_real(s.psi, psi_trk_r, w.tmp);
        Track2DSnap tr = analyze_2d_snapshot(sp, p, s, w, rhs_trk, psi_trk_r);
        double dpsi_xo = tr.O0.psi - tr.X0.psi;
        double etaj_diff = tr.O0.eta_j - tr.X0.eta_j;
        double dtpsi_diff = tr.O0.dt_psi - tr.X0.dt_psi;
        double erec_fd_xo = (step > 0 && t > trk_prev_t) ? (dpsi_xo - trk_prev_dpsi) / (t - trk_prev_t) : 0.0;
        double erec_fd_mid = (step > 0 && t > trk_prev_t) ? (tr.dpsi_mid - trk_prev_mid) / (t - trk_prev_t) : 0.0;
        trk_prev_dpsi = dpsi_xo;
        trk_prev_mid = tr.dpsi_mid;
        trk_prev_t = t;
        bool both_O0 = tr.conn_p_is_O0 && tr.conn_m_is_O0;
        bool mono_both = tr.mono_p && tr.mono_m;
        if (!both_O0) trk_all_conn = false;
        if (std::abs(tr.X0.ind_res) > trk_max_ind_res_X0) trk_max_ind_res_X0 = std::abs(tr.X0.ind_res);
        if (std::abs(tr.X0.eta_j) > trk_peak_etaj_X0) trk_peak_etaj_X0 = std::abs(tr.X0.eta_j);
        if (etaj_diff > trk_peak_etaj_diff) trk_peak_etaj_diff = etaj_diff;
        if (dtpsi_diff > trk_peak_dtpsi_diff) trk_peak_dtpsi_diff = dtpsi_diff;
        if (tr.max_grad_norm > trk_max_grad_norm) trk_max_grad_norm = tr.max_grad_norm;
        if (step > 0 && erec_fd_mid > trk_peak_mid_fd) {
            trk_peak_mid_fd = erec_fd_mid;
            trk_peak_mid_t = t;
            trk_peak_mid_kmin = tr.kind_min;
            trk_peak_mid_kmax = tr.kind_max;
            trk_peak_mid_ind_res = tr.X0.ind_res;
        }
        if (ftrk.is_open()) {
            double x0y = (tr.X0.y > 0.5 * sp.ly) ? tr.X0.y - sp.ly : tr.X0.y;
            double o0y = (tr.O0.y > 0.5 * sp.ly) ? tr.O0.y - sp.ly : tr.O0.y;
            ftrk << t << "," << tr.x_min << "," << tr.kind_min << "," << tr.det_min << ","
                 << tr.x_max << "," << tr.kind_max << "," << tr.det_max << ","
                 << tr.dpsi_mid << "," << erec_fd_mid << ","
                 << tr.X0.x << "," << x0y << "," << tr.X0.psi << "," << tr.X0.kind << ","
                 << tr.X0.eta_j << "," << tr.X0.dt_psi << "," << tr.X0.ind_res << ","
                 << tr.O0.x << "," << o0y << "," << tr.O0.psi << "," << tr.O0.kind << ","
                 << tr.O0.eta_j << "," << tr.O0.dt_psi << "," << tr.O0.ind_res << ","
                 << dpsi_xo << "," << etaj_diff << "," << dtpsi_diff << "," << erec_fd_xo << ","
                 << tr.conn_p_kind << "," << tr.conn_m_kind << "," << (both_O0 ? 1 : 0) << ","
                 << (mono_both ? 1 : 0) << "," << tr.nX << "," << tr.nOmax << "," << tr.nOmin << ","
                 << tr.max_grad_norm << "\n";
        }
    };

    Diags d0 = compute_diags(sp, p, s, w);
    double e0 = d0.e_tot;
    double emag0 = d0.e_mag;
    double hc0 = d0.h_cross;
    double cum_dnu = 0.0, cum_deta = 0.0;
    double prev_diss_nu = d0.diss_nu, prev_diss_eta = d0.diss_eta;
    double prev_dpsi = d0.psi_o - d0.psi_x;
    double prev_t = 0.0;

    double max_ebudget_err = 0.0, max_hc_err = 0.0;
    double max_erec_fd = 0.0, max_erec_ohm = 0.0, max_bz = 0.0, max_j = 0.0;
    int max_xpts = d0.n_xpts, max_opts = d0.n_opts;
    double t_peak = 0.0, e_mag_min = d0.e_mag;
    double psi_init_xo = d0.psi_o - d0.psi_x;
    double psi_x_mode_init = 0.0;
    int idx_w = 0;
    if (p.mode == "whistler") {
        int ix = (p.k_wx + sp.nx) % sp.nx;
        int iy = (p.k_wy + sp.ny) % sp.ny;
        idx_w = iy * sp.nx + ix;
        psi_x_mode_init = s.psi[idx_w].real();
    }
    double max_whistler_err = 0.0;
    double whistler_k = std::hypot(p.k_wx * 2.0 * PI / sp.lx, p.k_wy * 2.0 * PI / sp.ly);
    double whistler_oma = (p.k_wx * 2.0 * PI / sp.lx) * p.b0_lin;
    double whistler_omega = 0.5 * whistler_oma * (std::sqrt((whistler_k * p.di) * (whistler_k * p.di) + 4.0) + whistler_k * p.di);
    double whistler_k2 = whistler_k * whistler_k;
    double prev_rec_fd = 0.0, prev_rec_ohm = p.eta * std::abs(d0.j_x);
    double e_mag_at_peak = d0.e_mag;

    auto record = [&](int step, double t, const Diags& d, double erec_fd) {
        double e_bal = d.e_tot + cum_dnu + cum_deta;
        double e_err = (e0 > 0.0) ? std::abs(e_bal - e0) / e0 : 0.0;
        if (e_err > max_ebudget_err) max_ebudget_err = e_err;
        double hc_err = std::abs(d.h_cross - hc0);
        if (hc_err > max_hc_err) max_hc_err = hc_err;
        double erec_ohm = p.eta * std::abs(d.j_x);
        if (step > 0 && erec_fd > max_erec_fd) {
            max_erec_fd = erec_fd;
            t_peak = t;
            e_mag_at_peak = d.e_mag;
        }
        if (erec_ohm > max_erec_ohm) max_erec_ohm = erec_ohm;
        if (d.bz_max > max_bz) max_bz = d.bz_max;
        if (d.j_max > max_j) max_j = d.j_max;
        if (d.n_xpts > max_xpts) max_xpts = d.n_xpts;
        if (d.n_opts > max_opts) max_opts = d.n_opts;
        if (d.e_mag < e_mag_min) e_mag_min = d.e_mag;
        if (fcsv.is_open()) {
            fcsv << step << "," << t << "," << d.e_kin << "," << d.e_mag << "," << d.e_vz << "," << d.e_bz << ","
                 << d.e_tot << "," << cum_dnu << "," << cum_deta << "," << e_err << "," << d.h_cross << ","
                 << d.psi_x << "," << d.psi_o << "," << (d.psi_o - d.psi_x) << "," << erec_fd << "," << erec_ohm << ","
                 << d.j_x << "," << d.j_max << "," << d.bz_max << "," << d.n_xpts << "," << d.n_opts << ","
                 << d.u_max << "," << d.b_max << "\n";
        }
        (void)prev_rec_fd; (void)prev_rec_ohm;
    };

    record(0, 0.0, d0, 0.0);
    record_track2d(0, 0.0);
    // Integrate dissipation with trapezoidal rule at every step for clean budget accuracy.
    // To keep runtime fast, only evaluate real-space diags at diag_every, spectral dissipation every step.
    const double area = sp.lx * sp.ly;
    const double inv_n2 = 1.0 / (static_cast<double>(sp.ntot) * static_cast<double>(sp.ntot));

    for (int step = 1; step <= nsteps; ++step) {
        rk4_step(sp, p, s, k1, k2, k3, k4, tmp, w, p.dt);
        double t = step * p.dt;

        double s_dnu = 0.0, s_deta = 0.0;
        for (int i = 0; i < sp.ntot; ++i) {
            double kk = sp.k2[i];
            cd j_i = -kk * s.psi[i];
            s_dnu += std::norm(s.omega[i]) + kk * std::norm(s.vz[i]);
            s_deta += std::norm(j_i) + kk * std::norm(s.bz[i]);
        }
        double cur_dnu = area * inv_n2 * p.nu * s_dnu;
        double cur_deta = area * inv_n2 * p.eta * s_deta;
        cum_dnu += 0.5 * p.dt * (prev_diss_nu + cur_dnu);
        cum_deta += 0.5 * p.dt * (prev_diss_eta + cur_deta);
        prev_diss_nu = cur_dnu;
        prev_diss_eta = cur_deta;

        if (p.mode == "whistler") {
            double exact = psi_x_mode_init * std::exp(-p.eta * whistler_k2 * t) * std::cos(whistler_omega * t);
            double got = s.psi[idx_w].real();
            double err = std::abs(got - exact) / std::max(1e-30, std::abs(psi_x_mode_init));
            if (err > max_whistler_err) max_whistler_err = err;
        }

        if (step % p.diag_every == 0 || step == nsteps) {
            Diags d = compute_diags(sp, p, s, w);
            double cur_dpsi = d.psi_o - d.psi_x;
            double dt_diag = t - prev_t;
            // Reconnected island flux (psi_o - psi_x) grows in time as flux reconnects across the X-point
            double erec_fd = (dt_diag > 0.0) ? ((cur_dpsi - prev_dpsi) / dt_diag) : 0.0;
            prev_dpsi = cur_dpsi;
            prev_t = t;
            record(step, t, d, erec_fd);
            if (!std::isfinite(d.e_tot) || d.e_tot > 100.0 * e0) {
                throw std::runtime_error("Numerical blowup detected at t=" + std::to_string(t));
            }
        }
        if (p.track_2d && (step % p.track_every == 0 || step == nsteps)) {
            record_track2d(step, t);
        }
    }

    Diags df = compute_diags(sp, p, s, w);
    double dpsi_total = (df.psi_o - df.psi_x) - psi_init_xo;
    double delta_emag_frac = (emag0 > 0.0) ? (emag0 - df.e_mag) / emag0 : 0.0;
    double delta_sp_est = (max_j > 0.0) ? (p.b0 / max_j) : 0.0;
    double l_cs = 0.5 * p.lx;
    double s_lund = (p.eta > 0.0) ? (l_cs * p.b0 / p.eta) : 0.0;
    double e_norm_fd = max_erec_fd / (p.b0 * p.b0);
    double e_norm_ohm = max_erec_ohm / (p.b0 * p.b0);

    std::ostringstream js;
    js << std::setprecision(12);
    js << "{"
       << "\"mode\":\"" << p.mode << "\""
       << ",\"nx\":" << p.nx << ",\"ny\":" << p.ny
       << ",\"lx\":" << p.lx << ",\"ly\":" << p.ly
       << ",\"eta\":" << p.eta << ",\"nu\":" << p.nu
       << ",\"di\":" << p.di << ",\"b0\":" << p.b0
       << ",\"w0\":" << p.w0 << ",\"eps\":" << p.eps
       << ",\"dt\":" << p.dt << ",\"t_end\":" << p.t_end
       << ",\"S\":" << s_lund
       << ",\"e0\":" << e0 << ",\"e_final\":" << df.e_tot
       << ",\"e_mag0\":" << emag0 << ",\"e_mag_final\":" << df.e_mag
       << ",\"e_mag_rel_drop\":" << delta_emag_frac
       << ",\"cum_diss_nu\":" << cum_dnu << ",\"cum_diss_eta\":" << cum_deta
       << ",\"max_e_budget_rel_err\":" << max_ebudget_err
       << ",\"max_hc_abs_err\":" << max_hc_err
       << ",\"max_whistler_rel_err\":" << max_whistler_err
       << ",\"whistler_omega_exact\":" << whistler_omega
       << ",\"dpsi_total\":" << dpsi_total
       << ",\"e_rec_fd_peak\":" << e_norm_fd
       << ",\"e_rec_ohm_peak\":" << e_norm_ohm
       << ",\"t_peak\":" << t_peak
       << ",\"e_mag_at_peak\":" << e_mag_at_peak
       << ",\"j_max\":" << max_j
       << ",\"delta_min_est\":" << delta_sp_est
       << ",\"bz_max\":" << max_bz
       << ",\"max_xpts\":" << max_xpts
       << ",\"max_opts\":" << max_opts;
    if (p.track_2d) {
        js << ",\"track2d_max_ind_res_X0\":" << trk_max_ind_res_X0
           << ",\"track2d_peak_etaj_X0\":" << trk_peak_etaj_X0
           << ",\"track2d_peak_etaj_diff\":" << trk_peak_etaj_diff
           << ",\"track2d_peak_dtpsi_diff\":" << trk_peak_dtpsi_diff
           << ",\"track2d_max_grad_norm\":" << trk_max_grad_norm
           << ",\"track2d_peak_mid_fd\":" << trk_peak_mid_fd
           << ",\"track2d_peak_mid_t\":" << trk_peak_mid_t
           << ",\"track2d_peak_mid_kmin\":\"" << trk_peak_mid_kmin << "\""
           << ",\"track2d_peak_mid_kmax\":\"" << trk_peak_mid_kmax << "\""
           << ",\"track2d_peak_mid_ind_res_X0\":" << trk_peak_mid_ind_res
           << ",\"track2d_all_X0O0_connected\":" << (trk_all_conn ? "true" : "false");
    }
    js << "}\n";
    if (!p.out_summary.empty()) {
        std::ofstream fs(p.out_summary);
        fs << js.str();
    }
    std::cout << js.str();
    return 0;
}
