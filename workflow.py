# TODO: not great for HPC, think of workaround
import os
import lammps
import lammps.mliap
import lammps_wrapper as lmp_wrap
import numpy as np
from random_distributions import *
from parser import load_input_file
from mpi4py import MPI
import sys
from substrate import lmp_energy_min

# Boltzmann constant in eV/K
BOLTZMANN_EV = 8.61733326e-5

comm = MPI.COMM_WORLD
idproc = comm.Get_rank()
nprocs = comm.Get_size()

lmp_build = lmp_wrap.LammpsBuild()

params = load_input_file("input.txt")
Ed = params["Ed"]
Na = params["Na"]
m = params["m"]
na_sub = params["na_sub"]
na_ada = params["na_ada"]
sub_m_list = params["sub_m_list"]
frac_list = params["frac_list"]
substrate_file = params["substrate_file"]
ff_style = params["ff_style"]
ff_file = params["ff_file"]
ff_meam_lib = params["ff_meam_lib"]
sub_an_list = params["sub_an_list"]
ada_an_list = params["ada_an_list"]
xlowf = params["xlowf"]
xuppf = params["xuppf"]
ylowf = params["ylowf"]
yuppf = params["yuppf"]
zlowf = params["zlowf"]
zuppf = params["zuppf"]
xlowi = params["xlowi"]
xuppi = params["xuppi"]
ylowi = params["ylowi"]
yuppi = params["yuppi"]
zlowi = params["zlowi"]
zuppi = params["zuppi"]
T = params["T"]
Tg = params["Tg"]
nc = params["nc"]
mg = params["mg"]

# Thermal energy of the gas
kTg = Tg*BOLTZMANN_EV

# Output folder (TODO: make it an imput)
output_folder="output"

# Arrays containing the initial velocities and positions of PVD atoms.
if idproc==0 :
    type_list = np.arange(na_sub+1,na_sub+na_ada+1)
    atype_vec = gen_atype_vector(type_list,frac_list,Na)
    vx, vy, vz, vabs = velocity_per_type(Ed,m,Na,type_list,atype_vec,kTg,nc,mg)
    xr, yr = plane_uniform(xlowi,xuppi,ylowi,yuppi,Na)
    os.system(f"mkdir -p {output_folder}")
else :
    atype_vec = np.empty(Na,dtype=int)
    vx = np.empty(Na,dtype=np.float64)
    vy = np.empty(Na,dtype=np.float64)
    vz = np.empty(Na,dtype=np.float64)
    vabs = np.empty(Na,dtype=np.float64)
    xr = np.empty(Na,dtype=np.float64)
    yr = np.empty(Na,dtype=np.float64)
comm.Bcast(vx, root=0)
comm.Bcast(vy, root=0)
comm.Bcast(vz, root=0)
comm.Bcast(vabs, root=0)
comm.Bcast(xr, root=0)
comm.Bcast(yr, root=0)
comm.Bcast(atype_vec, root=0)

# LAMMPS 'cmdargs' is passed as input when calling the script from the cmd line
lmp_cmdargs = ' '.join(sys.argv[1:])
lmp = lammps.lammps(cmdargs=lmp_cmdargs.split(),comm=comm)

# Activate ML-IAP if the style is MACE or ML-IAP
if ff_style == 'mace' or ff_style == 'mliap' :
    lammps.mliap.activate_mliappy_kokkos(lmp)

# Defining units and boundary conditions
lmp_wrap.lammps_units(lmp)

# Initial substrate configuration and system topology
lmp_wrap.lammps_topology(lmp, substrate_file, ff_file, sub_an_list, ada_an_list, 
    ff_style=ff_style, ff_meam_lib=ff_meam_lib, na_sub=na_sub, na_ada=na_ada, masses=sub_m_list+m)

# Freezing some of the lower layers of the substrate to prevent downward motion
lmp_wrap.lammps_freeze(lmp, xlowf, xuppf, ylowf, yuppf, zlowf, zuppf)

# Saving pre
lmp.command(f"write_data {output_folder}/collisions_pre.data nocoeff")

# Energy minimization (TODO: add a conditional in the input file)
lmp_energy_min(lmp)

# Defining LAMMPS output
lmp_wrap.lammps_dump(lmp, output_folder=output_folder)

# Molecular Dynamics fixes
# TODO: perform substrate relaxation first, so that PVD happends
#       after the substarte has beed equilibrated
lmp_wrap.lammps_md(lmp, T)

# Defining inflow region
lmp_wrap.lammps_inflow(lmp, xlowi, xuppi, ylowi, yuppi, zlowi, zuppi)

# Simulation of the actual coating process
lmp_wrap.lammps_coat(lmp, Na, atype_vec, xr, yr, vabs, zgen=0.5*(zlowi+zuppi))

# Saving after
lmp.command(f"write_data {output_folder}/collisions_post.data nocoeff")

lmp.close()
if lmp_build.has_kokkos_cuda_support :
    lmp.lib.lammps_kokkos_finalize()
MPI.Finalize()
