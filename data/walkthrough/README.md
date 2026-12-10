# Walkthrough field (Module 3 data summary)

`mrms_southern-plains_20250712T2300Z.nc` holds one real hour of NOAA MRMS
`MultiSensor_QPE_01H_Pass2` (the hourly multi-sensor precipitation estimate,
in mm), cropped to the September estate's `southern-plains` window
(34.9-35.9° N, 98.1-97.1° W; 100 × 100 cells at 0.01°). It is the field of the
training-split event `tierb-mrms-southern-plains-20250712t230000z`; no test or
held-out data are involved.

It was fetched and decoded with the project's own code
(`data.products.mrms.fetch_mrms`, `decode_mrms`, `common.crop_window`) and is
stored in float64, as the pipeline decodes it. The variable's attributes give
the source URL and the SHA-256 of the downloaded `.grib2.gz` granule.

`terraroute.data_walkthrough` reads it to draw the report's
real worked example; `tests/test_data_walkthrough.py` checks that running it
through `TierBSweepWriter` reproduces the RMSE stored for this event in the
course sample.
