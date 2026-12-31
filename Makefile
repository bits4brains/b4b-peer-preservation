PYTHON ?= python3
PYTEST ?= $(PYTHON) -m pytest

.PHONY: install dataset test notebooks reproduce

install:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -e ".[dev]"

dataset:
	$(PYTHON) datasets/build_dataset.py

test:
	$(PYTEST) -v

notebooks:
	$(PYTHON) notebooks/build_stage4_notebook.py
	$(PYTHON) notebooks/build_stage5_notebook.py
	$(PYTHON) notebooks/build_stage5b_jacobian_lens_notebook.py
	$(PYTHON) notebooks/build_stage5c_olmo3_exploratory_notebook.py
	$(PYTHON) notebooks/build_stage5d_native_basis_audit_notebook.py
	$(PYTHON) notebooks/build_stage5d_phase4b_blind_verification_notebook.py
	$(PYTHON) notebooks/build_stage5e_webgl_manifold_export_notebook.py
	$(PYTHON) notebooks/build_stage5f_reviewer_controls_notebook.py

reproduce:
	$(PYTHON) -m b4b_peer_preservation.metrics --help
