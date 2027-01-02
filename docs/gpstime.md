GPS time has no leap seconds, so it gets ahead of UTC by one second at each of them. They were the same on
1980-01-06, and GPS time is 18 seconds ahead since 2017.

```python
week, tow = pymap3d.utc2gps("2024-02-29T12:00:00")  # 2303, 388818.0
time = pymap3d.gps2utc(week, tow)  # for eci2ecef() and other functions that need UTC
```

**Week rollover.** Old receivers and messages count weeks only to 1023, and then start again from zero. This last happened on
2019-04-07, so add 2048 to those weeks until November 2038.

**New leap seconds** are announced about six months ahead. PyMap3D has a table, which a scheduled job compares with the
[official list](https://hpiers.obspm.fr/iers/bul/bulc/ntp/leap-seconds.list) of the IERS. If a version is too old to
know one, give `leap_seconds`. Satellites also broadcast this value.

| System | Time |
|---|---|
| Galileo | same as GPS within nanoseconds. Its week 0 is GPS week 1024 |
| BeiDou | GPS time - 14 seconds. Its week 0 is GPS week 1356 |
| GLONASS | UTC + 3 hours, with leap seconds |
