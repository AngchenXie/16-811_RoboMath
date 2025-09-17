#!/bin/bash
./run_autoformat.sh
mypy src tests
pytest src tests --ignore=src/RoboMath/assignment2 --pylint -m pylint --pylint-rcfile=.pylintrc
pytest tests/
