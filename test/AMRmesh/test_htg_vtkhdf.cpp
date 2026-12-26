// SPDX-FileCopyrightText: 2025 kalypsso-core authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * \file test_htg_vtkhdf.cpp
 *
 * Purpose:
 * test and validate code used to dump kalypsso userdata (a DataArrayBlock) in a VTKHDf file using
 * HyperTreeGrid format.
 *
 */

#include <kalypsso/core/HTGUtils.h>

#include <kalypsso/core/models/Hydro.h>
#include <kalypsso/core/io_utils.h>
#include <kalypsso/core/Kokkos_Array_extensions.h>
#include <kalypsso/core/cmdline_utils.h>
#include <kalypsso/utils/log/kalypsso_log.h>
#include <kalypsso/core/HTGUtils.h>
#include <kalypsso/core/HTGWriter.h>
#include <kalypsso/core/brick_utils.h> // for get_brick_sizes

#include <test_common/InitialAMRSetup.h>
#include <test_common/DataWriter.h>

#include <kalypsso/utils/p4est/p4est_wrapper.h>
#include <kalypsso/utils/config/ConfigMap.h>
#include <kalypsso/utils/mpi/ParallelEnv.h>

#include <cstdlib>

namespace kalypsso
{

constexpr int
get_log2(uint64_t x)
{
  int res = 0;
  while (x >>= 1)
  {
    ++res;
  }
  return res;
}

// =============================================================================
// =============================================================================
template <size_t dim, typename device_t>
void
run_test(const ParallelEnv & par_env, const ConfigMap & config_map)
{
  // using exec_space = typename device_t::execution_space;

  InitialAMRSetup<dim, device_t, InitFuncParabola> initial_amr_setup(
    par_env, config_map, InitFuncParabola{});

  const auto level_min = config_map.getInteger("amr", "level_min", 2);
  const auto level_max = config_map.getInteger("amr", "level_max", 2);
  const auto no_refine = (level_min == level_max);

  // setup initial p4est mesh with some test pseudo random refined/coarsen cells pattern
  initial_amr_setup.setup_initial_mesh(no_refine);

  auto & amr_mesh = initial_amr_setup.mesh();
  auto   mesh_map = initial_amr_setup.mesh_map();
  auto   amr_mesh_info = initial_amr_setup.amr_mesh_info();

  // retrieve amr keys
  mesh_map->update_orchard_keys(amr_mesh.forest(), amr_mesh.ghost());
  auto orchard_keys_host = mesh_map->orchard_keys_host_clone();
  auto orchard_keys_device = mesh_map->orchard_keys_clone();

#ifdef KALYPSSO_CORE_USE_MPI
  // mirror keys array must be up to date for MeshGhostExchanger to be functional
  mesh_map->update_mirror_orchard_keys(amr_mesh.ghost());
#endif // KALYPSSO_CORE_USE_MPI

  //  rebuild the hashmap (must be done after AMR cycle)
  constexpr bool on_device = true;
  mesh_map->update_hashmap(on_device);

  auto userdata = initial_amr_setup.setup_initial_data_block_new(orchard_keys_device);

  const auto brick_sizes = get_brick_sizes<dim>(config_map);
  const auto bx = config_map.getInteger("amr", "bx", 1);
  const auto log2_block_size = get_log2(static_cast<uint64_t>(bx));
  const auto htg_skeleton = core::HTGUtils<dim, device_t>::build_htg_skeleton(
    amr_mesh.forest(), brick_sizes, log2_block_size);

  auto userdata_bfs =
    core::HTGUtils<dim, device_t>::extract_field_to_htg_bfs(htg_skeleton, userdata, 0);
  auto amr_levels_bfs = core::HTGUtils<dim, device_t>::extract_leaf_levels_to_htg_bfs(
    htg_skeleton, *mesh_map, static_cast<size_t>(bx));

  const auto filename =
    std::string("test_htg_vtkhdf_") + std::to_string(dim) + std::string(".vtkhdf");

  core::write_vtkhdf_metadata_from_skeleton<dim, device_t>(
    filename,
    htg_skeleton,
    { { "some_data", userdata_bfs }, { "amr_levels", amr_levels_bfs } }
#ifdef KALYPSSO_CORE_USE_MPI
    ,
    par_env.mpi_comm()
#endif
  );

  // test HTGWriter
  {
    auto htg_writer = core::HTGWriter<dim, device_t>(par_env, config_map, mesh_map);

    htg_writer.refresh_htg_skeleton(amr_mesh.forest());

    const auto basename =
      std::string("test_htg_vtkhdf_") + std::to_string(dim) + std::string("_writer");
    htg_writer.open(basename, ".");

    htg_writer.write_cell_data(userdata, 0, "some_data0");
    htg_writer.write_cell_data(userdata, 1, "some_data1");
    htg_writer.write_cell_data(userdata, 2, "some_data2");

    htg_writer.close();
  }

} // run_test

} // namespace kalypsso

// =============================================================================
// =============================================================================
// =============================================================================
int
main(int argc, char ** argv)
{

  {
    // initialize mpi, kokkos and p4est, use default MPI communicator : MPI_COMM_WORLD
    kalypsso::ParallelEnv par_env(argc, argv);

#ifdef KALYPSSO_CORE_USE_SPDLOG
    kalypsso::kalypsso_spdlog_config(argc, argv, par_env.rank(), par_env.size());
#endif

    if (kalypsso::cmdline_arg_exists(argv, argv + argc, "--help"))
    {
      if (par_env.rank() == 0)
      {
        // clang-format off
        std::cout << "Example cmdline: \"mpirun -np 4 ./test_htg_vtkhdf --ini test_AMRmesh_stencil_2d.ini --refine_level 6\"\n";
        // clang-format on
      }
      return 0;
    }

    // parse command line : 2d or 3d ?
    bool use_3d = kalypsso::cmdline_arg_exists(argv, argv + argc, "--3d");

    // check if user passed a custom ini filename
    std::string config_filename = kalypsso::cmdline_get_string(argv, argv + argc, "--ini");

    // provide a default config filename (that exists)
    if (config_filename.size() == 0)
      config_filename = use_3d ? "./test_AMRmesh_stencil_3d.ini" : "./test_AMRmesh_stencil_2d.ini";

    kalypsso::ConfigMap config_map = kalypsso::broadcast_parameters(config_filename);

    // check if input file is valid, i.e. parameter run/dimension is 2 or 3
    const auto dim = kalypsso::get_dim(config_map);
    assertm(dim == 2 or dim == 3, "[test_first_derivative] Wrong dimension");

    // check command line for optional parameter (refine_level)
    kalypsso::InitialAMRSetupBase::refine_level =
      kalypsso::cmdline_arg_exists(argv, argv + argc, "--refine_level")
        ? kalypsso::cmdline_get_integer(argv, argv + argc, "--refine_level")
        : 4;

    if (par_env.rank() == 0)
    {
      printf("================================================\n");
      printf("START RUN_TEST\n");
      printf("================================================\n");
    }

    if (dim == 2)
    {
      kalypsso::run_test<2, kalypsso::DefaultDevice>(par_env, config_map);
    }
    else if (dim == 3)
    {
      kalypsso::run_test<3, kalypsso::DefaultDevice>(par_env, config_map);
    }
    else
    {
      if (par_env.rank() == 0)
      {
        std::cout << "Input file is not valid ! check parameter run/dimension.\n";
      }
    }

    if (par_env.rank() == 0)
    {
      printf("================================================\n");
      printf("END RUN_TEST\n");
      printf("================================================\n");
    }
  }

  return 0;

} // main
