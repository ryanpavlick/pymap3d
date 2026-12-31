import pymap3d.vincenty as vincenty
import pytest
from pytest import approx


@pytest.mark.parametrize(
    "lat,lon,lat1,lon1,srange,az",
    [
        (0, 0, 0, 0, 0, 0),
        (0, 0, 0, 90, 1.001875e7, 90),
        (0, 0, 0, -90, 1.001875e7, 270),
        (0, 0, 0, 180, 2.000393146e7, 0),  # over a pole is shorter than along the equator
        (0, 0, 0, -180, 2.000393146e7, 0),
        (0, 0, 0, 4, 445277.96, 90),
        (0, 0, 0, 5, 556597.45, 90),
        (0, 0, 0, 6, 667916.94, 90),
        (0, 0, 0, -6, 667916.94, 270),
        (0, 0, 0, 7, 779236.44, 90),
        (1e-16, 1e-16, 1e-16, 1, 111319.49, 90),
        (90, 0, 0, 0, 1.00019657e7, 180),
        (90, 0, -90, 0, 2.000393145e7, 180),
    ],
)
def test_unit_vdist(lat, lon, lat1, lon1, srange, az):
    dist, az1 = vincenty.vdist(lat, lon, lat1, lon1)
    assert dist == approx(srange, rel=0.005)
    assert az1 == approx(az)

    assert isinstance(dist, float)
    assert isinstance(az1, float)


def test_vector():
    np = pytest.importorskip("numpy")
    lat2 = np.array([10.02137267, 10.01917819])
    lon2 = np.array([20.0168471, 20.0193493])
    asr, aaz = vincenty.vdist(10, 20, lat2, lon2)

    assert 3e3 == approx(asr)
    assert aaz == approx([38, 45])


@pytest.mark.parametrize("shape", [(3,), (1, 3), (3, 1)])
@pytest.mark.parametrize("deg", [True, False])
@pytest.mark.parametrize("error_mode", ["warn", "raise", "ignore"])
def test_vector_coincident_pair(shape, deg, error_mode):
    np = pytest.importorskip("numpy")
    coords = np.array(
        [[0, 10, 40], [0, 20, -70], [0, 11, 41], [0, 21, -72]], dtype=float
    )
    if not deg:
        coords = np.radians(coords)
    expected = np.array([vincenty.vdist(*point, deg=deg) for point in coords.T]).T
    original = coords.copy()

    with np.errstate(all=error_mode):
        policy = np.geterr().copy()
        distance, azimuth = vincenty.vdist(
            *(value.reshape(shape) for value in coords), deg=deg
        )
        assert np.geterr() == policy

    assert distance.shape == azimuth.shape == shape
    np.testing.assert_allclose(distance.ravel(), expected[0], rtol=0, atol=1e-5)
    np.testing.assert_allclose(azimuth.ravel(), expected[1], rtol=0, atol=1e-8)
    np.testing.assert_array_equal(coords, original)


def test_vector_coincident_scalar_origin():
    np = pytest.importorskip("numpy")
    distance, azimuth = vincenty.vdist(
        0.0, 0.0, np.array([0.0, 10.0]), np.array([0.0, 20.0])
    )
    expected = vincenty.vdist(0.0, 0.0, 10.0, 20.0)

    assert distance[0] == azimuth[0] == 0.0
    assert distance[1] == approx(expected[0], rel=1e-12)
    assert azimuth[1] == approx(expected[1], abs=1e-10)


@pytest.mark.parametrize("lat,lon,slantrange,az", [(10, 20, 3e3, 38), (0, 0, 0, 0)])
def test_identity(lat, lon, slantrange, az):
    lat1, lon1 = vincenty.vreckon(lat, lon, slantrange, az)

    dist, az1 = vincenty.vdist(lat, lon, lat1, lon1)

    assert dist == approx(slantrange)
    assert az1 == approx(az)


@pytest.mark.parametrize("shape", [(4,), (2, 2), (1, 2, 2)])
@pytest.mark.parametrize("deg", [True, False])
def test_vector_antipodal_fallback(shape, deg, caplog):
    np = pytest.importorskip("numpy")
    # Vincenty's method would diverge or not converge for the first three
    coords = np.array(
        [
            [0, -34.13151687522635, 0, 10],
            [0, 64.95037118426757, 0, 20],
            [0.5, 33.534040999707386, 0, 11],
            [179.5, 244.83379787398945, 179.398, 21],
        ]
    )
    if not deg:
        coords = np.radians(coords)
    expected = np.array([vincenty.vdist(*pair, deg=deg) for pair in coords.T]).T
    original = coords.copy()
    caplog.clear()
    distance, azimuth = vincenty.vdist(
        *(values.reshape(shape) for values in coords), deg=deg
    )
    assert distance.shape == azimuth.shape == shape
    np.testing.assert_allclose(distance.ravel(), expected[0], rtol=0, atol=1e-5)
    np.testing.assert_allclose(azimuth.ravel(), expected[1], rtol=0, atol=1e-8)
    np.testing.assert_array_equal(coords, original)
    assert not caplog.records


@pytest.mark.parametrize(
    "lat2, lon2, distance, azimuth",
    [  # from GeographicLib
        (0.2, 179.7, 19975624.276996, 21.552171431460),
        (0, 179.9, 20003008.421509, 9.545672694739),
    ],
)
def test_near_antipodal(lat2, lon2, distance, azimuth):
    assert vincenty.vdist(0, 0, lat2, lon2) == approx((distance, azimuth), rel=1e-11)


def test_antipodal_pyproj():
    """no jump in accuracy where the method changes"""
    np = pytest.importorskip("numpy")
    pyproj = pytest.importorskip("pyproj")

    rng = np.random.default_rng(0)
    lat1, lon1 = rng.uniform(-80, 80, 2000), rng.uniform(-180, 180, 2000)
    angle, radius = rng.uniform(0, 2 * np.pi, 2000), rng.uniform(0, 4, 2000)
    lat2 = -lat1 + radius * np.sin(angle)
    lon2 = lon1 + 180 + radius * np.cos(angle) / np.cos(np.radians(lat1))

    azimuth, _, distance = pyproj.Geod(ellps="WGS84").inv(lon1, lat1, lon2, lat2)
    out = vincenty.vdist(lat1, lon1, lat2, lon2)

    assert out[0] == approx(distance, abs=1e-3)
    assert (out[1] - azimuth + 180) % 360 - 180 == approx(np.zeros(2000), abs=1e-6)
