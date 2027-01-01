"""
Karney's geodesic algorithms for NumPy arrays

The same methods as the scalar functions in karney.py, which has the references and handles the
pairs of points that need special cases.
"""

from __future__ import annotations

import numpy as np

from .karney import (
    _DISTANCE,
    _REDUCEDLENGTH,
    _A1m1f,
    _C1f,
    _C1pf,
    _Geodesic,
    _SinCosSeries,
    _maxit1,
    _nC1,
    _nC1p,
    _nC2,
    _nC3,
    _sum_error,
    _tiny,
    _tol0,
)


def _norm2(x, y):
    r = np.hypot(x, y)
    return x / r, y / r


def _ang_normalize(x):
    """to (-180, 180]"""
    y = np.fmod(x, 360.0)
    y = np.where(y <= -180, y + 360.0, y)
    return np.where(y > 180, y - 360.0, y)


def _ang_round(x):
    z = 1 / 16.0
    y = np.abs(x)
    y = np.where(y < z, z - (z - y), y)
    return np.copysign(y, x)


def _ang_diff(x, y):
    d, t = _sum_error(-x, y)
    d = _ang_normalize(d)
    return _sum_error(np.where(np.abs(d) == 180, np.copysign(180.0, -t), d), t)


def _sincosd(x):
    r = np.fmod(x, 360.0)
    q = np.round(r / 90.0)
    r = np.radians(r - 90.0 * q)
    s, c = np.sin(r), np.cos(r)
    q = q % 4
    # adding 0.0 converts -0.0 to 0.0
    return (
        np.select([q == 0, q == 1, q == 2, q == 3], [s, c, -s, -c], np.nan) + 0.0,
        np.select([q == 0, q == 1, q == 2, q == 3], [c, -s, -c, s], np.nan) + 0.0,
    )


def _atan2d(y, x):
    """np.arctan2 is exact enough for multiples of 90 degrees, and np.degrees keeps them exact"""
    return np.degrees(np.arctan2(y, x))


def _reduced(g: _Geodesic, lat):
    """sine and cosine of reduced latitude"""
    s, c = _sincosd(lat)
    s, c = _norm2(s * g._f1, c)
    return s, np.maximum(_tiny, c)


def _eps(k2):
    return k2 / (2.0 * (1.0 + np.sqrt(1.0 + k2)) + k2)


def _start(g: _Geodesic, sbet1, cbet1, sbet2, cbet2, lam12, slam12, clam12) -> tuple:
    """As _Geodesic._InverseStart(), and whether the points are nearly antipodal"""

    sbet12 = sbet2 * cbet1 - cbet2 * sbet1
    cbet12 = cbet2 * cbet1 + sbet2 * sbet1
    sbet12a = sbet2 * cbet1 + cbet2 * sbet1

    short = (cbet12 >= 0) & (sbet12 < 0.5) & (cbet2 * lam12 < 0.5)
    sbetm2 = (sbet1 + sbet2) ** 2
    sbetm2 = sbetm2 / (sbetm2 + (cbet1 + cbet2) ** 2)
    omg12 = lam12 / (g._f1 * np.sqrt(1.0 + g._ep2 * sbetm2))
    somg12 = np.where(short, np.sin(omg12), slam12)
    comg12 = np.where(short, np.cos(omg12), clam12)

    salp1 = cbet2 * somg12
    calp1 = np.where(
        comg12 >= 0,
        sbet12 + cbet2 * sbet1 * somg12**2 / (1.0 + np.abs(comg12)),
        sbet12a - cbet2 * sbet1 * somg12**2 / (1.0 + np.abs(comg12)),
    )

    ssig12 = np.hypot(salp1, calp1)
    csig12 = sbet1 * sbet2 + cbet1 * cbet2 * comg12
    antipodal = ~((csig12 >= 0) | (ssig12 >= 6 * abs(g.f) * np.pi * cbet1**2))

    ok = salp1 > 0
    salp1, calp1 = np.where(ok, salp1, 1.0), np.where(ok, calp1, 0.0)

    return *_norm2(salp1, calp1), antipodal


def _lambda12(g: _Geodesic, points, salp1, calp1) -> tuple:
    """As _Geodesic._Lambda12(). Returns the error in longitude, its derivative, and the arc."""

    sbet1, cbet1, dn1, sbet2, cbet2, dn2, slam120, clam120 = points

    salp0 = salp1 * cbet1
    calp0 = np.hypot(calp1, salp1 * sbet1)

    somg1 = salp0 * sbet1
    comg1 = calp1 * cbet1
    ssig1, csig1 = _norm2(sbet1, comg1)

    same = cbet2 == cbet1
    salp2 = np.where(same, salp1, salp0 / cbet2)
    calp2 = np.where(
        same & (np.abs(sbet2) == -sbet1),
        np.abs(calp1),
        # rounding can make the sum negative
        np.sqrt(
            np.maximum(
                (calp1 * cbet1) ** 2
                + np.where(
                    cbet1 < -sbet1,
                    (cbet2 - cbet1) * (cbet1 + cbet2),
                    (sbet1 - sbet2) * (sbet1 + sbet2),
                ),
                0.0,
            )
        )
        / cbet2,
    )

    somg2 = salp0 * sbet2
    comg2 = calp2 * cbet2
    ssig2, csig2 = _norm2(sbet2, comg2)

    sig12 = np.arctan2(
        np.maximum(0.0, csig1 * ssig2 - ssig1 * csig2), csig1 * csig2 + ssig1 * ssig2
    )
    somg12 = np.maximum(0.0, comg1 * somg2 - somg1 * comg2)
    comg12 = comg1 * comg2 + somg1 * somg2
    eta = np.arctan2(
        somg12 * clam120 - comg12 * slam120, comg12 * clam120 + somg12 * slam120
    )

    eps = _eps(calp0**2 * g._ep2)
    C3a = [0.0] * _nC3
    g._C3f(eps, C3a)
    B312 = _SinCosSeries(True, ssig2, csig2, C3a, _nC3 - 1) - _SinCosSeries(
        True, ssig1, csig1, C3a, _nC3 - 1
    )
    v = eta - g.f * g._A3f(eps) * salp0 * (sig12 + B312)

    arc = np.array((eps, sig12, ssig1, csig1, ssig2, csig2))
    _, dv, _ = _lengths(g, arc, dn1, dn2, _REDUCEDLENGTH)
    dv = np.where(calp2 == 0, -2.0 * g._f1 * dn1 / sbet1, dv * g._f1 / (calp2 * cbet2))

    return v, dv, salp2, calp2, arc


def _lengths(g: _Geodesic, arc, dn1, dn2, outmask):
    eps, sig12, ssig1, csig1, ssig2, csig2 = arc
    C1a = [0.0] * (_nC1 + 1)
    C2a = [0.0] * (_nC2 + 1)
    return g._Lengths(
        eps, sig12, ssig1, csig1, dn1, ssig2, csig2, dn2, outmask, C1a, C2a
    )


def inverse(g: _Geodesic, lat1, lon1, lat2, lon2) -> tuple:
    """distance, and azimuth at both points, for 1-D arrays of the same size"""

    points = np.array((lat1, lon1, lat2, lon2))
    out = np.empty((3, points.shape[1]))

    with np.errstate(all="ignore"):
        done = _inverse_general(g, points, out)

    # pairs that need special cases, such as on the same meridian or nearly antipodal
    for i in np.flatnonzero(~done):
        out[:, i] = g._Inverse(*points[:, i].tolist())[:3]

    return tuple(out)


def _inverse_general(g: _Geodesic, points, out):
    """Fill out for pairs that need no special case. Returns which ones were filled."""

    lat1, lon1, lat2, lon2 = points
    general = np.isfinite(points).all(axis=0) & (np.abs(lat1) <= 90) & (np.abs(lat2) <= 90)

    lon12, lon12s = _ang_diff(lon1, lon2)
    lonsign = np.where(lon12 >= 0, 1.0, -1.0)
    lon12 = lonsign * _ang_round(lon12)
    lon12s = _ang_round((180.0 - lon12) - lonsign * lon12s)
    lam12 = np.radians(lon12)
    far = lon12 > 90
    slam12, clam12 = _sincosd(np.where(far, lon12s, lon12))
    clam12 = np.where(far, -clam12, clam12)

    # exchange and reflect so that point 1 is the farthest from the equator, and south
    lat1, lat2 = _ang_round(lat1), _ang_round(lat2)
    swap = np.abs(lat1) < np.abs(lat2)
    swapp = np.where(swap, -1.0, 1.0)
    lat1, lat2 = np.where(swap, lat2, lat1), np.where(swap, lat1, lat2)
    latsign = np.where(lat1 < 0, 1.0, -1.0)
    lat1, lat2 = lat1 * latsign, lat2 * latsign

    sbet1, cbet1 = _reduced(g, lat1)
    sbet2, cbet2 = _reduced(g, lat2)
    sbet2 = np.where(
        (cbet1 < -sbet1) & (cbet2 == cbet1), np.where(sbet2 < 0, sbet1, -sbet1), sbet2
    )
    cbet2 = np.where((cbet1 >= -sbet1) & (np.abs(sbet2) == -sbet1), cbet1, cbet2)
    dn1 = np.sqrt(1.0 + g._ep2 * sbet1**2)
    dn2 = np.sqrt(1.0 + g._ep2 * sbet2**2)

    salp1, calp1, antipodal = _start(g, sbet1, cbet1, sbet2, cbet2, lam12, slam12, clam12)

    # not on the same meridian, or both on the equator
    general &= (lat1 != -90) & (slam12 != 0) & (sbet1 != 0) & ~antipodal

    # Newton's method for azimuth at point 1, continuing only for pairs that haven't converged
    index = np.flatnonzero(general)
    data = np.array((sbet1, cbet1, dn1, sbet2, cbet2, dn2, slam12, clam12))[:, index]
    salp1, calp1 = salp1[index], calp1[index]
    last = np.zeros(index.size, dtype=bool)
    done = np.zeros(general.size, dtype=bool)

    for _ in range(_maxit1):
        if index.size == 0:
            break

        v, dv, salp2, calp2, arc = _lambda12(g, data, salp1, calp1)

        end = np.abs(v) < np.where(last, 8, 1) * _tol0
        if end.any():
            i = index[end]
            s12, *_ = _lengths(g, arc[:, end], dn1[i], dn2[i], _DISTANCE)
            s1, c1, s2, c2 = salp1[end], calp1[end], salp2[end], calp2[end]
            swapped = swap[i]
            s1, s2 = np.where(swapped, s2, s1), np.where(swapped, s1, s2)
            c1, c2 = np.where(swapped, c2, c1), np.where(swapped, c1, c2)
            east = swapp[i] * np.where(swapped, -lonsign[i], lonsign[i])
            north = swapp[i] * latsign[i]
            out[0, i] = s12 * g._b
            out[1, i] = _atan2d(s1 * east, c1 * north)
            out[2, i] = _atan2d(s2 * east, c2 * north)
            done[i] = np.isfinite(out[:, i]).all(axis=0)

        dalp1 = -v / dv
        s = salp1 * np.cos(dalp1) + calp1 * np.sin(dalp1)
        c = calp1 * np.cos(dalp1) - salp1 * np.sin(dalp1)

        # the scalar function takes over when Newton's method fails
        keep = ~end & (s > 0) & (dv > 0) & (np.abs(dalp1) < np.pi)
        index, data = index[keep], data[:, keep]
        salp1, calp1 = _norm2(s[keep], c[keep])
        last = np.abs(v[keep]) <= 16 * _tol0

    return done


def direct(g: _Geodesic, lat1, lon1, azi1, s12) -> tuple:
    """latitude, longitude, and azimuth at the second point. As _Geodesic._Direct()"""

    with np.errstate(all="ignore"):
        salp1, calp1 = _sincosd(_ang_normalize(azi1))
        sbet1, cbet1 = _reduced(g, _ang_round(lat1))

        salp0 = salp1 * cbet1
        calp0 = np.hypot(calp1, salp1 * sbet1)

        somg1 = salp0 * sbet1
        comg1 = calp1 * cbet1
        equator = (sbet1 == 0) & (comg1 == 0)
        comg1 = np.where(equator, 1.0, comg1)
        ssig1, csig1 = _norm2(sbet1, comg1)

        k2 = calp0**2 * g._ep2
        eps = _eps(k2)
        C1a = [0.0] * (_nC1 + 1)
        _C1f(eps, C1a)
        C1pa = [0.0] * (_nC1p + 1)
        _C1pf(eps, C1pa)
        A1p1 = 1.0 + _A1m1f(eps)

        B11 = _SinCosSeries(True, ssig1, csig1, C1a, _nC1)
        s, c = np.sin(B11), np.cos(B11)
        stau1 = ssig1 * c + csig1 * s
        ctau1 = csig1 * c - ssig1 * s

        tau12 = s12 / (g._b * A1p1)
        s, c = np.sin(tau12), np.cos(tau12)
        B12 = -_SinCosSeries(True, stau1 * c + ctau1 * s, ctau1 * c - stau1 * s, C1pa, _nC1p)
        sig12 = tau12 - (B12 - B11)

        if abs(g.f) > 0.01:
            s, c = np.sin(sig12), np.cos(sig12)
            ssig2 = ssig1 * c + csig1 * s
            csig2 = csig1 * c - ssig1 * s
            B12 = _SinCosSeries(True, ssig2, csig2, C1a, _nC1)
            serr = A1p1 * (sig12 + (B12 - B11)) - s12 / g._b
            sig12 = sig12 - serr / np.sqrt(1.0 + k2 * ssig2**2)

        s, c = np.sin(sig12), np.cos(sig12)
        ssig2 = ssig1 * c + csig1 * s
        csig2 = csig1 * c - ssig1 * s

        cbet2 = np.hypot(salp0, calp0 * csig2)
        pole = cbet2 == 0
        cbet2, csig2 = np.where(pole, _tiny, cbet2), np.where(pole, _tiny, csig2)

        C3a = [0.0] * _nC3
        g._C3f(eps, C3a)
        B312 = _SinCosSeries(True, ssig2, csig2, C3a, _nC3 - 1) - _SinCosSeries(
            True, ssig1, csig1, C3a, _nC3 - 1
        )

        E = np.copysign(1.0, salp0)
        omg12 = E * (
            sig12
            - (np.arctan2(ssig2, csig2) - np.arctan2(ssig1, csig1))
            + (np.arctan2(E * salp0 * ssig2, csig2) - np.arctan2(E * somg1, comg1))
        )
        lam12 = omg12 - g.f * g._A3f(eps) * salp0 * (sig12 + B312)

        return (
            _atan2d(calp0 * ssig2, g._f1 * cbet2),
            _ang_normalize(lon1 + np.degrees(lam12)),
            _atan2d(salp0, calp0 * csig2),
        )
