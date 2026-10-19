# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-10-19

First public release.

### Added
- Pure-Python library with 20 modules: polymer database, molar-mass distributions, polymerisation
  statistics, ideal and real chains, single-chain force-extension, Flory-Huggins solutions and
  semidilute scaling, characterisation (viscometry, light scattering, osmometry, SEC), rubber
  elasticity and swelling, Rouse/Zimm/reptation dynamics, linear viscoelasticity, glass transition,
  crystallisation, blends and block copolymers, scattering, polyelectrolytes, unit conversion and
  numerical helpers; optional `simulation` (numpy) and `viz` (matplotlib) modules.
- Command-line calculator `polyphys` (props, chain, mmd, fh, visc, rubber, melt, step, convert).
- Worked examples, a complete set of weekly teaching scripts for an introductory polymer physics
  course (lecture examples, three labs, midterm and final review problems), four Jupyter tutorials,
  a showcase of advanced topics, animations, publication figures and the PolyPhys Studio web app.
- Test suite with doctests, validation report against exact results and published data, CI on
  Linux, Windows and macOS.
