# Thermometry of an expanding Z2 gauge field

Code for simulating a 2+1D Z2 lattice gauge theory (open, charge-free square patch) under prescribed FLRW expansion
histories, with a weakly coupled detector qubit that reads out an operational temperature alongside the
gauge observables. Initial thermal states are prepared with thermal pure quantum (TPQ) states or with the
Euclidean path-integral method EρOQ.

In the dual plaquette basis the Hamiltonian is a transverse-field Ising model,
H(a) = -J_E [ sum_boundary Z_p + sum_internal Z_p Z_q ] - (J_B / a^2) sum_p X_p,
and expansion is a ramp of the transverse field.

## Main modules

| file | purpose |
|---|---|
| `square_probe.py`, `matrix_free.py`, `fast_kernels.py` | lattice patch, dense and matrix-free Hamiltonians |
| `thermal_estimators.py` | TPQ filter, EρOQ samplers, Strang evolution with the detector window, estimators |
| `large_thermal.py`, `merge_records.py` | TPQ vs EρOQ runs with checkpointing; merging of independent runs |
| `history_tpq.py`, `history_gpu.py`, `gpu_backend.py`, `gpu_large_thermal.py` | FLRW histories at L = 4-5 (CPU and CuPy GPU) |
| `function_null.py`, `function_null_pipeline.py`, `sector_adiabatic.py`, `eth_check.py` | adiabatic (slow-limit) null references |
| `gibbs_reference_tpq.py`, `gibbs_reference_gpu.py`, `gibbs_lowlevel.py` | static Gibbs references, incl. the hybrid exact-low-level + TPQ reference |
| `detector_calibration.py`, `local_temperature.py`, `paired_null_offsets.py` | detector temperature T_det from the Gibbs calibration; comparison with energy-matched T_E; paired null offsets across T0 |
| `prep_cost.py`, `epoq_pmatch.py`, `gate_count.py` | TPQ filter success probabilities, EρOQ matching probabilities, gate counts |
| `make_figures.py` | paper figures (reads run outputs that are not in this repository) |

## Tests

```bash
OPENBLAS_NUM_THREADS=1 python3 -m unittest discover -p 'test_*.py' -v
```

Requires NumPy, SciPy and matplotlib; numba is optional (fast CPU kernels) and CuPy is needed only for the GPU paths.

## License

Released into the public domain under CC0 1.0 Universal (see `LICENSE`).
