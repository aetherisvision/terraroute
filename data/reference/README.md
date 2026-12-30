# Natural Earth 1:50m Reference Vector Layers (Public Domain / CC0)

This directory contains compacted 1:50m scale vector coastline and boundary
layers used exclusively for visual georeferenced orientation verification in
TerraRoute EDA audit figures (`scripts/generate_wave1_eda_audit.py`).

## Files

- `ne_50m_coastline.geojson`: Global 1:50m coastlines.
- `ne_50m_admin_0_boundary_lines_land.geojson`: Global 1:50m international land borders.
- `ne_50m_admin_1_states_provinces_lines.geojson`: 1:50m state and province boundaries (including US states).

## Attribution & License

Made with [Natural Earth](https://www.naturalearthdata.com/) free vector map
data (`nvkelso/natural-earth-vector`, `1:50m` physical and cultural vectors).
Natural Earth data is in the **Public Domain (CC0)** and requires no
proprietary license or external runtime tile downloads.

## Compaction

To keep repository footprint under 2 MB while preserving full global 1:50m
vertex geometry, non-geometric attribute dictionaries were stripped and
longitude/latitude coordinates were rounded to 4 decimal places (~11 m at the
equator, well finer than 1:50m cartographic resolution).
