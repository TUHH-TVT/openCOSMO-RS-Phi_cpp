# Python regressions

These tests use the repository's bundled COSMO files and example parameters;
no external molecular database is needed. Install NumPy, build the Python
extension, then run the tests with that extension on `PYTHONPATH`:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_FLAGS_RELEASE="-O3 -UNDEBUG" \
  -DPython_EXECUTABLE="$(command -v python3)"
cmake --build build -j2
PYTHONPATH="$PWD/build" python3 -m unittest discover -s tests -v
```

The compiler flags above enable Eigen bounds assertions with GCC/Clang.
Use equivalent assertion-enabled flags on other compilers. Keep assertions
enabled when checking bounds regressions.
