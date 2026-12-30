CXXFLAGS ?= -O3 -std=c++20
NVCC ?= nvcc
ARCH ?= sm_80
BLAS ?= $(if $(filter Darwin,$(shell uname)),-framework Accelerate,-lblas)

.PHONY: cpu cuda check test
cpu: utils/cpu.so
cuda: utils/cuda.so

utils/cpu.so: utils/response_kernels.cpp
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) -fPIC -shared $< -o $@ $(or $(LAPACK),$(BLAS))

utils/cuda.so: utils/response_kernels.cpp
	$(NVCC) -x cu --extended-lambda $(CXXFLAGS) -arch=$(ARCH) -Xcompiler=-fPIC -shared $< -o $@ -lcublas $(LAPACK)

export OMP_NUM_THREADS ?= 1
export OPENBLAS_NUM_THREADS ?= 1
export MKL_NUM_THREADS ?= 1
export VECLIB_MAXIMUM_THREADS ?= 1

check:
	python -B -m pytest -q -p no:cacheprovider -m "not slow and not gpu" system_tests/test_acceleration_*.py

test: cpu
	python -B -c "from XTDDFT.utils.native import library; library(False)"
	$(MAKE) check
