# Restore stripes over GF(257)

`polygnition_erasure_shards encode` reads four decimal symbols per line, highest
polynomial coefficient first, and writes eight shards per line. Symbols range
from 0 to 256 inclusive. For recovery, pass the four surviving column numbers
(1–8) and supply their symbols in that order on every input line.

```sh
printf '68 65 84 65\n0 1 0 256\n' | polygnition_erasure_shards encode
printf '135 25 121 168\n63 0 35 8\n' | polygnition_erasure_shards recover 8 1 6 3
```

Both commands print the same two complete stripes.

```text
25 9 168 139 73 121 177 135
0 3 8 15 24 35 48 63
```

The encoder reuses the same eight-node remainder tree for each row. The decoder
prepares the Lagrange interpolation weights once for the selected columns.
