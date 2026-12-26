#!/usr/bin/env python3
"""
Generate the GeoParquet fixtures with geopandas:

    nix-shell -p "python3.withPackages(ps: [ps.geopandas ps.pyarrow])" \
      --run "python3 test/fixtures/generate_geo.py"

geo_wkb.parquet       the usual encoding: geometries as WKB, which is plain binary in the schema
geo_spherical.parquet the same with edges="spherical", so geographies
geo_arrow.parquet     geometries as a struct of x and y (encoding "point"), not binary
"""
import json
import os

import geopandas
import pyarrow as pa
import pyarrow.parquet as pq
from shapely.geometry import Point

HERE = os.path.dirname(os.path.abspath(__file__))
path = lambda name: os.path.join(HERE, name)

frame = geopandas.GeoDataFrame(
    {"id": [1, 2, 3], "name": ["New York", "Paris", None]},
    geometry=[Point(-73.98, 40.75), Point(2.35, 48.86), None],
    crs="EPSG:4326",
)
frame.to_parquet(path("geo_wkb.parquet"), index=False)
frame.iloc[:2].to_parquet(path("geo_arrow.parquet"), index=False, geometry_encoding="geoarrow", schema_version="1.1.0")

table = pq.read_table(path("geo_wkb.parquet"))
geo = json.loads(table.schema.metadata[b"geo"])
geo["columns"]["geometry"]["edges"] = "spherical"
pq.write_table(table.replace_schema_metadata({**table.schema.metadata, b"geo": json.dumps(geo).encode()}), path("geo_spherical.parquet"))
print("geopandas", geopandas.__version__, "pyarrow", pa.__version__)
