"""
fem.py - 2D finite element model of a concrete gravity dam on its foundation.

Quadratic quadrilateral elements (scikit-fem). Units: m, kN, kPa, tonne, degC.
x runs downstream from the upstream face, y runs up from the dam base.
"""
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh, splu
from skfem import (Basis, BilinearForm, ElementQuad2, ElementVector, FacetBasis, LinearForm, MeshQuad)
from skfem.helpers import ddot, dot, grad, sym_grad, trace

RHO_G = 9.81        # unit weight of water, kN/m3


@dataclass
class Section:
    """Dam cross-section with a vertical upstream face."""
    height: float
    crest: float        # crest width
    y_break: float      # height where the downstream slope starts
    w_break: float      # width at that height
    base: float         # base width

    def width(self, y):
        return np.interp(y, [0, self.y_break, self.height], [self.base, self.w_break, self.crest])


@dataclass
class Material:
    E: float            # kPa
    nu: float
    rho: float = 0.0    # t/m3
    alpha: float = 1e-5     # thermal expansion, 1/degC
    diff: float = 0.1       # thermal diffusivity, m2/day


def _graded(n, grade):
    """n+1 points in 0-1, closer together near both ends when grade > 0."""
    s = np.linspace(-1, 1, n + 1)
    return 0.5 * (1 + np.tanh(grade * s) / np.tanh(grade)) if grade else 0.5 * (1 + s)


def build_mesh(sec, nx=12, ny=30, foundation=0.0, grade=0.0):
    """Mapped grid. `foundation` is the depth and side extent of rock as a multiple of dam height."""
    ys = np.unique(np.r_[np.linspace(0, sec.y_break, max(2, round(ny * sec.y_break / sec.height)) + 1),
                         np.linspace(sec.y_break, sec.height, max(2, round(ny * (1 - sec.y_break / sec.height))) + 1)])
    s = _graded(nx, grade)
    pts, quads, idx = [], [], {}

    def node(x, y):
        key = (round(float(x), 6), round(float(y), 6))
        if key not in idx:
            idx[key] = len(pts)
            pts.append(key)
        return idx[key]

    def grid(X, Y):
        for j in range(X.shape[0] - 1):
            for i in range(X.shape[1] - 1):
                quads.append([node(X[j + a, i + b], Y[j + a, i + b]) for a, b in ((0, 0), (0, 1), (1, 1), (1, 0))])

    grid(np.outer(sec.width(ys), s), np.repeat(ys[:, None], nx + 1, 1))
    if foundation:
        L = foundation * sec.height
        far = L * np.linspace(0, 1, 11) ** 1.8
        xs = np.unique(np.round(np.r_[-far, s * sec.base, sec.base + far], 6))
        yf = -far[::-1]
        grid(np.repeat(xs[None], len(yf), 0), np.repeat(yf[:, None], len(xs), 1))
    return MeshQuad(np.array(pts).T, np.array(quads).T)


class DamModel:
    def __init__(self, sec, dam, rock=None, extent=1.5, nx=12, ny=30, grade=0.0, plane="strain"):
        self.sec, self.dam, self.rock, self.plane = sec, dam, rock, plane
        self.mesh = build_mesh(sec, nx, ny, extent if rock else 0.0, grade)
        self.vb = Basis(self.mesh, ElementVector(ElementQuad2()), intorder=4)
        self.tb = self.vb.with_element(ElementQuad2())
        in_dam = self.mesh.p[1][self.mesh.t].mean(0) > 0
        pick = lambda a: np.where(in_dam, getattr(dam, a), getattr(rock or dam, a))[:, None] * np.ones(self.vb.dx.shape)
        self.E, self.nu, self.rho, self.alpha, self.diff = (pick(a) for a in ("E", "nu", "rho", "alpha", "diff"))
        self.mu = self.E / (2 * (1 + self.nu))
        lam = self.E * self.nu / ((1 + self.nu) * (1 - 2 * self.nu))
        self.lam = lam if plane == "strain" else self.E * self.nu / (1 - self.nu ** 2)

        @BilinearForm
        def stiff(u, v, w):
            e, d = sym_grad(u), sym_grad(v)
            return w.lam * trace(e) * trace(d) + 2 * w.mu * ddot(e, d)
        self.K = stiff.assemble(self.vb, lam=self.lam, mu=self.mu).tocsc()
        y0 = self.mesh.p[1].min()
        fixed = lambda x: x[1] < y0 + 1e-6
        if rock:
            x0, x1 = self.mesh.p[0].min(), self.mesh.p[0].max()
            sides = lambda x: (np.abs(x[0] - x0) < 1e-6) | (np.abs(x[0] - x1) < 1e-6)
            D = np.union1d(self.vb.get_dofs(fixed).all(), self.vb.get_dofs(sides).all("u^1"))
        else:
            D = self.vb.get_dofs(fixed).all()
        self.D, self.I = D, self.vb.complement_dofs(D)
        self._lu = None

    # ---- mechanics -------------------------------------------------------
    def solve(self, f):
        if self._lu is None:
            self._lu = splu(self.K[self.I][:, self.I])
        u = np.zeros(self.vb.N)
        u[self.I] = self._lu.solve(f[self.I])
        return u

    def frequencies(self, k=4):
        """Lowest natural frequencies in rad/s, empty reservoir."""
        @BilinearForm
        def mass(u, v, w):
            return w.rho * dot(u, v)
        M = mass.assemble(self.vb, rho=self.rho).tocsc()
        w2 = eigsh(self.K[self.I][:, self.I], k=k, M=M[self.I][:, self.I], sigma=0, return_eigenvectors=False)
        return np.sqrt(np.sort(w2))

    def weight(self):
        @LinearForm
        def f(v, w):
            return -w.rho * 9.81 * v[1]
        return f.assemble(self.vb, rho=self.rho * (self.vb.global_coordinates()[1] > 0))

    def _pressure(self, where, level):
        facets = self.mesh.facets_satisfying(where, boundaries_only=True)
        fb = FacetBasis(self.mesh, self.vb.elem, facets=facets, intorder=6)

        @LinearForm
        def f(v, w):
            return -RHO_G * np.maximum(level - w.x[1], 0) * dot(w.n, v)
        return f.assemble(fb)

    def upstream_water(self, depth, on_rock=True):
        """Water of `depth` above the base on the upstream face and, if wanted, on the rock in front of it."""
        f = self._pressure(lambda x: (np.abs(x[0]) < 1e-6) & (x[1] >= 0), depth)
        if self.rock and on_rock:
            f = f + self._pressure(lambda x: (np.abs(x[1]) < 1e-6) & (x[0] <= 1e-6), depth)
        return f

    def downstream_water(self, depth, on_rock=True):
        f = self._pressure(lambda x: (np.abs(x[0] - self.sec.width(x[1])) < 1e-4) & (x[1] >= 0), depth)
        if self.rock and on_rock:
            f = f + self._pressure(lambda x: (np.abs(x[1]) < 1e-6) & (x[0] >= self.sec.base - 1e-6), depth)
        return f

    def crest_settlement_functional(self):
        """Adjoint vector z: crest settlement (positive down, m) = z @ load."""
        top = self.vb.get_dofs(lambda x: x[1] > self.sec.height - 1e-6).all("u^2")
        e = np.zeros(self.vb.N)
        e[top] = -1.0 / len(top)
        return self.solve(e)

    # ---- heat ------------------------------------------------------------
    def thermal_load_matrix(self):
        """B such that B @ T is the load caused by nodal temperature changes T."""
        k = (3 if self.plane == "strain" else 2)
        mod = (self.lam * k + 2 * self.mu) if self.plane == "strain" else (2 * self.lam + 2 * self.mu)

        @BilinearForm
        def b(T, v, w):
            return w.c * T * trace(sym_grad(v))
        return b.assemble(self.tb, self.vb, c=mod * self.alpha).tocsr()

    def heat_matrices(self):
        @BilinearForm
        def cond(u, v, w):
            return w.d * dot(grad(u), grad(v))

        @BilinearForm
        def cap(u, v, w):
            return u * v
        return cond.assemble(self.tb, d=self.diff).tocsc(), cap.assemble(self.tb).tocsc()

    # ---- stress ----------------------------------------------------------
    def stress(self, u):
        """sxx, syy, sxy (kPa, tension positive) at the integration points, with their coordinates."""
        e = np.asarray(sym_grad(self.vb.interpolate(u)))
        tr = e[0, 0] + e[1, 1]
        s = [self.lam * tr + 2 * self.mu * e[0, 0], self.lam * tr + 2 * self.mu * e[1, 1], 2 * self.mu * e[0, 1]]
        return s, np.asarray(self.vb.global_coordinates())
