PY=.venv/bin/python
export TORCHINDUCTOR_CACHE_DIR=$(CURDIR)/build/inductor
export TORCHINDUCTOR_COMPILE_THREADS=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
.PHONY: setup demo test bench tune-smoke report extended sanitize
setup:
	@test -x $(PY) || uv venv --python 3.11
	@$(PY) -c 'import torch,numpy;print(torch.__version__,numpy.__version__)' || uv pip install --python $(PY) torch==2.15.0 numpy==2.4.6
	@$(PY) -c "import reusable; reusable.prepare()"
demo:
	$(PY) demo.py
test:
	$(PY) -m unittest -v
extended:
	$(PY) extended.py
bench:
	$(PY) bench.py
tune-smoke:
	$(PY) tuning.py --groups 3
	$(PY) recheck.py
report:
	$(PY) report.py
sanitize:
	$(PY) sanitize.py
.PHONY: ablate
ablate:
	$(PY) ablate.py

.PHONY: study-large holdout research-report check-block
study-large:
	cd research/large && ../../$(PY) tuning.py --groups 6 --seeds 10 --trials 120 --seconds 300 --mb 300 --wall_ms 25 --scratch 1048576
	cd research/large && ../../$(PY) recheck.py
	cp research/large/results/ridge.json research/ridge6.json
holdout:
	$(PY) holdout.py
research-report:
	$(PY) summarize.py
check-block:
	$(PY) check_block.py

.PHONY: profile-cpu gap-bench gap-report residual-check
profile-cpu:
	$(PY) profile_cpu.py
gap-bench:
	$(PY) gap_bench.py
gap-report:
	$(PY) gap_report.py
residual-check:
	$(PY) residual_check.py

.PHONY: startup-bench startup-report
startup-bench: setup
	$(PY) startup_bench.py
startup-report:
	$(PY) startup_report.py

.PHONY: wheel wheel-install wheel-test wheel-study
wheel:
	$(PY) package_m5.py
wheel-install:
	uv pip install --offline --no-deps --no-cache --reinstall --target build/installed deployment/titan_m5-*-cp311-*.whl
wheel-test: wheel-install
	PATH=/nonexistent $(PY) -IB deployment_verify.py
wheel-study: wheel-test
	$(PY) deployment_bench.py
	$(PY) deployment_first.py
	$(PY) import_study.py
	$(PY) deployment_report.py

.PHONY: release native-check
native-check:
	$(MAKE) -C standalone
	cd standalone && ../$(PY) verify.py && ../$(PY) test_stream.py && ../$(PY) verify_cnn.py && ../$(PY) verify4.py

release: setup
	$(MAKE) test extended sanitize check-block native-check wheel-test
	$(PY) extras/search.py
	$(PY) release_check.py

.PHONY: verify verify-live dist
verify:
	$(PY) verify_release.py
verify-live:
	$(PY) verify_release.py --strict
dist: release verify
	$(PY) bundle.py

.PHONY: dashboard
dashboard:
	python3 dashboard.py
