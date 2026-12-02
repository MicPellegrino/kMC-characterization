#!/bin/bash

# Possibly not required
pip3 install torch torchvision

LAMMPS_FOLDER="lammps-22Jul2025"

# Clone lammps-MatPL GitHub repo
cd lammps-MatPL
bash kknep-patch.sh ../${LAMMPS_FOLDER}
cd ..

rm -rf "${LAMMPS_FOLDER}/build-nep"
mkdir -p "${LAMMPS_FOLDER}/build-nep"
cd "${LAMMPS_FOLDER}/build-nep"

export CC=/usr/bin/gcc
export CXX=/usr/bin/g++
export Torch_DIR="$(python -c 'import torch; print(torch.utils.cmake_prefix_path)')/Torch"

cmake -C ../cmake/presets/basic.cmake \
    -D Torch_DIR=${Torch_DIR} \
    -D CMAKE_CXX_STANDARD=17 \
    -D CMAKE_C_COMPILER=${CC} \
    -D CMAKE_CXX_COMPILER=${CXX} \
    -D PKG_MATPLDP=yes \
    -D PKG_MESONT=no \
    -D PKG_JPEG=no \
    -D PKG_MC=yes \
    -D BUILD_MPI=yes \
    -D BUILD_OMP=yes \
    -D PKG_PYTHON=yes \
    -D BUILD_LIB=yes \
    -D BUILD_SHARED_LIBS=yes \
    -D PKG_OPENMP=yes \
    -D PKG_KOKKOS=yes \
    -D PKG_MOLECULE=yes \
    -D PKG_MANYBODY=yes \
    -D PKG_KSPACE=yes \
    -D PKG_RIGID=yes \
    -D PKG_REAXFF=yes \
    -D PKG_FEP=yes \
    -D PKG_REPLICA=yes \
    -D PKG_EXTRA-DUMP=yes \
    -D PKG_EXTRA-FIX=yes \
    -D PKG_EXTRA-COMPUTE=yes \
    -D PKG_EXTRA-PAIR=yes \
    -D PKG_EXTRA-COMMAND=yes \
    -D PKG_MC=on \
    -D PKG_MEAM=on \
    -D Kokkos_ENABLE_CUDA=yes \
    -D Kokkos_ENABLE_OPENMP=yes \
    -D Kokkos_ENABLE_CUDA_LAMBDA=yes \
    -D Kokkos_ARCH_SPR=yes \
    -D Kokkos_ARCH_AMPERE86=yes \
    -D KOKKOS_PREC=mixed \
    -D FFT_KOKKOS=CUFFT \
    -D Kokkos_ARCH_AMPERE86=yes \
    -D PKG_NEP_KK=yes \
    -D TEST_TIME=yes \
    -D PREC_NEPINFER=yes \
    -D MKL_INCLUDE_DIR=/usr/include \
    ../cmake

ulimit -S -s 65536

make -j 56
make install-python
cd ../..


# Install other libraries
pip3 install ase scipy matplotlib mpi4py cython
pip3 install -U ovito