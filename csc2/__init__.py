"""CSC2 — Colesurfs Correction v2.

A model of what two buoys will report as their primary swell (NY Harbor
Entrance, 44065, and Block Island Sound, 44097), every 3 hours for 10 days,
with the chance each forecast lands inside ±0.75 s and ±1.5 ft. It reads
every EURO and GFS run in full (each wave system, the wind, the storm behind
it) and scores each against what the buoys recorded, at the targets and at a
chain of buoys from the Gulf of Maine to the Caribbean.

  nodes      where the model looks: targets, chain, wind points
  logger     the dashboard-identical swell shards (eight buoys, twice a day)
  obs_logger the buoys' decomposed readings (every 30 min)
  fields     per-run field store: GFS-Wave's Atlantic grid, ECMWF wind and pressure
  store      those runs as arrays, with each run's storm descriptors
  dataset    readers for the swell shards and the readings
  features   runs → candidate wave systems and their inputs
  model      fusion, placement, bands; scoring and cross-fitting
  train      the monthly retrain
  cycle      a forecast cycle and the record of kept forecasts
  report     what /csc and /csc-model show
  progress   progress of the long jobs

The methods are written up in docs/csc2-methods.md (served at /csc-model).
"""
