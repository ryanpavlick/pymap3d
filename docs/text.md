An error of reading coordinates is easily overlooked, so `text2geodetic()` raises an error unless the text has one
meaning. Some examples that it doesn't accept:

| Text | Why |
|---|---|
| `42.5N 82.25` | only one has a direction |
| `-42.5N 82.25W` | both a sign and a direction |
| `42,5 82,25` | commas separate latitude from longitude |
| `42 75 N 82 15 W` | 75 minutes |
| `42 30 00 82 15` | the numbers can't be divided in two halves |

One second of latitude is 31 meters, so `geodetic2text()` needs one decimal of a second for about 3 meters.
