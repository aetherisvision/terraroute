"""The redesigned TerraRoute study (October 2026 onward).

The September 2026 study (``terraroute.terraroute``) stays in place as
the development record: its frozen thresholds, splits and results are not
rewritten. Its twelve defects are fixed where they live (publication plan,
Section 2). This package holds what the redesigned study adds, one module or
subpackage per phase of ``docs/STUDY.md``:

==================  ======  ==============================================
Module              Phase   What it owns
==================  ======  ==============================================
``holdout``         0       The new held-out set: regions, year, Tier A
                            parameter ranges, external tests; frozen and
                            hashed, and a guard the builders must call
``operators``       1       Library regridding engines (xESMF and ESMF) on
                            longitude-latitude grids: the grid contract,
                            spherical areas, tie rules and the writer's
                            three methods with declared policies
``estates``         2       Training estates: continuous Tier A generator,
                            MRMS scale-up with wet-hour discovery, IMERG
                            through Harmony
``features``        2-3     Plan diagnostics from the weight matrix, grid
                            geometry (including distance ties), scale
                            content, distribution outcomes
``baselines``       3       Estimation-variance baseline and the strongest
                            September baseline chosen on validation
``calibration``     4       The locally weighted score (built), one-sided
                            CQR on log error, conformal risk control for
                            execute-or-validate, family-level
                            (hierarchical) calibration
``preregistration`` 4       The frozen record of the confirmatory analysis
``confirmatory``    5       The one run on the held-out set
==================  ======  ==============================================

Modules not yet present are built in their phase; each subpackage's
docstring names the prototype it promotes from
``capstone/notes/worked-examples/``.

AI-tool use (course disclosure): Under author direction (Marston Ward and Dennis
Johnson), AI coding assistants (Claude via Claude Code, Gemini, GitHub Copilot,
and Codex) assisted with study-module scaffolding, verification checks, and
docstrings; the authors designed the study, executed all Vertex AI runs, and
verified all code and statistical records.
"""
