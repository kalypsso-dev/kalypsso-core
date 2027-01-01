// SPDX-FileCopyrightText: 2025 kalypsso-core authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * \file NeighborConnectivity_test.cpp
 *
 * unit test for class NeighborConnectivity.
 */

#include <kalypsso/core/kalypsso_core_config.h>
#include <kalypsso/core/kokkos_shared.h>
#include <kalypsso/core/models/Hydro.h>
#include <kalypsso/core/io_utils.h>
#include <kalypsso/core/Kokkos_Array_extensions.h>
#include <kalypsso/core/cmdline_utils.h>
#include <kalypsso/utils/log/kalypsso_log.h>
#include <kalypsso/core/real_type.h>

#include <kalypsso/core/NeighborConnectivity.h>

#include <test_common/InitialAMRSetup.h>
#include <test_common/DataWriter.h>

#include <kalypsso/utils/config/ConfigMap.h>

#include <kalypsso/utils/mpi/ParallelEnv.h>

#include <cstdlib>

#include "../main_kalypsso_unittest.h"

#include "gtest/gtest.h"

namespace kalypsso
{

// =============================================================================
// =============================================================================
template <int dim, typename device_t>
void
run_test(const ParallelEnv & par_env, const ConfigMap & config_map)
{
  using Hydro_t = core::models::Hydro;

  InitialAMRSetup<dim, device_t, InitFuncSineWave> initial_amr_setup(
    par_env, config_map, InitFuncSineWave{});

  const auto level_min = config_map.getInteger("amr", "level_min", 2);
  const auto level_max = config_map.getInteger("amr", "level_max", 2);
  const auto no_refine = (level_min == level_max);

  // setup initial p4est mesh with some test pseudo random refined/coarsen cells pattern
  initial_amr_setup.setup_initial_mesh(no_refine);

  auto & amr_mesh = initial_amr_setup.mesh();
  auto   mesh_map = initial_amr_setup.mesh_map();
  auto   block_sizes = initial_amr_setup.block_sizes();
  auto   brick_sizes = initial_amr_setup.brick_sizes();
  auto   is_brick_periodic = initial_amr_setup.is_brick_periodic();

  // retrieve amr keys
  mesh_map->update_orchard_keys(amr_mesh.forest(), amr_mesh.ghost());
  mesh_map->update_mirror_orchard_keys(amr_mesh.ghost());
  auto orchard_keys_host = mesh_map->orchard_keys_host_clone();
  auto orchard_keys_device = mesh_map->orchard_keys_clone();
  auto orchard_keys_mirror = mesh_map->mirror_orchard_keys();

  // mirror keys array must be up to date for MeshGhostExchange to be functional
  mesh_map->update_mirror_orchard_keys(amr_mesh.ghost());

  // rebuild the hashmap (must be done after AMR cycle)
  constexpr bool on_device = true;
  mesh_map->update_hashmap(on_device);
  auto amr_hashmap_device = mesh_map->hashmap();
  mesh_map->update_conformal_status();
  auto conformal_status = mesh_map->conformal_status();


  auto amr_mesh_info = initial_amr_setup.amr_mesh_info();

  {
    // for testing DataArrayBlock
    auto userdata_block_cell = initial_amr_setup.setup_initial_data_block_new(orchard_keys_device);

    std::string filename = dim == 2 ? "mirror_test_2d" : "mirror_test_3d";

    // provide mapping between variables Id and variables names
    const Hydro_t model(dim);

    DataWriter<dim, device_t, Hydro_t>::save(
      filename, userdata_block_cell, config_map, amr_mesh, model);
  }

  {
    auto neighbor_connectivity =
      core::NeighborConnectivity<dim, device_t>(par_env, brick_sizes, is_brick_periodic);

    constexpr bool mirror_octants_only = true;

    core::NeighborConnectivity<dim, device_t>::refresh(
      neighbor_connectivity, *mesh_map, mirror_octants_only);

    const auto global_offsets = neighbor_connectivity.global_offsets();
    const auto local_offsets_view = neighbor_connectivity.local_offsets_view();
    const auto neighbor_counts = neighbor_connectivity.neighbor_count();
    const auto neighbor_octants_ids = neighbor_connectivity.neighbor_octants_ids();
    const auto mirror_owner = neighbor_connectivity.quadrant_owner();

    constexpr uint8_t num_sectors = (dim == 2) ? 9 : 27;

    if constexpr (dim == 2)
    {
      KALYPSSO_INFO("===================== 2D TEST =====================");
      if (par_env.rank() == 0)
      {
        for (size_t mirror_id = 0; mirror_id < orchard_keys_mirror.size(); ++mirror_id)
        {
          auto   mirror_key = orchard_keys_mirror(mirror_id);
          size_t global_index = 0;
          for (size_t ig = 0; ig < orchard_keys_device.size(); ++ig)
          {
            if (orchard_keys_device(ig) == mirror_key)
            {
              global_index = ig;
              break;
            }
          }
          KALYPSSO_INFO_ALL(
            "global_index={:5d} mirror_id={:5d} number of neighbors={:3d} - mirror_size "
            "={} - local_num_quadrants={} - local_num_ghost={}",
            global_index,
            mirror_id,
            neighbor_counts(mirror_id),
            orchard_keys_mirror.size(),
            amr_mesh.local_num_quadrants(),
            amr_mesh.local_num_ghosts());

          KOKKOS_IF_ON_HOST(if ((par_env.rank() == 0 and (mirror_id >= 63 and mirror_id < 67)) or
                                (par_env.rank() == 1 and mirror_id == 440)) {
            const auto local_offsets = local_offsets_view(mirror_id);
            const auto num_neighbors_total = neighbor_counts(mirror_id);
            for (uint8_t sector = 0; sector < num_sectors; ++sector)
            {
              const auto num_neighbors_per_sector =
                core::NeighborLocalOffsets<dim>::decode_local_offset(local_offsets, sector + 1) -
                core::NeighborLocalOffsets<dim>::decode_local_offset(local_offsets, sector);

              for (uint8_t ineigh_sec = 0; ineigh_sec < num_neighbors_per_sector; ++ineigh_sec)
              {
                const auto ineigh =
                  ineigh_sec +
                  core::NeighborLocalOffsets<dim>::decode_local_offset(local_offsets, sector);
                const auto global_offset = global_offsets(mirror_id);
                const auto neigh_global_index = neighbor_octants_ids(global_offset + ineigh);
                const auto neigh_key = orchard_keys_device(neigh_global_index);
                const auto XYZ_corner = orchard_key_to_vertex_coord<dim>(neigh_key, false);
                KALYPSSO_INFO_ALL(
                  "mpi rank={} global_index={:5d} iOct={:4d} count={} sector={:2d} ineigh={:4d} "
                  "neighhor_id={:4d} quadrant_owner={} child_id={} is_ghost={:5} "
                  "neigh_key={:#0{}X} level={:2d} x,y={},{}",
                  par_env.rank(),
                  global_index,
                  mirror_id,
                  num_neighbors_total,
                  sector,
                  ineigh,
                  neigh_global_index,
                  mirror_owner(global_offset + ineigh),
                  orchard_key_t<dim>::child_id(mirror_key),
                  neigh_global_index >= amr_mesh.local_num_quadrants(),
                  neigh_key,
                  sizeof(neigh_key) * 2,
                  orchard_key_t<dim>::level(neigh_key),
                  XYZ_corner[IX],
                  XYZ_corner[IY]);
              }
            }
          })
        }
      }
    } // dim ==2
    else if constexpr (dim == 3)
    {
      KALYPSSO_INFO("===================== 3D TEST =====================");
      if (par_env.rank() == 0)
      {
        for (int mirror_id = 0; mirror_id < orchard_keys_mirror.size(); ++mirror_id)
        {
          auto   mirror_key = orchard_keys_mirror(mirror_id);
          size_t global_index = 0;
          for (size_t ig = 0; ig < orchard_keys_device.size(); ++ig)
          {
            if (orchard_keys_device(ig) == mirror_key)
            {
              global_index = ig;
              break;
            }
          }
          KALYPSSO_INFO_ALL("global_index={:5d} mirror_id={:3d} number of neighbors={:3d} - "
                            "mirror_size={} - local_num_quadrants={} - local_num_ghost={}",
                            global_index,
                            mirror_id,
                            neighbor_counts(mirror_id),
                            orchard_keys_mirror.size(),
                            amr_mesh.local_num_quadrants(),
                            amr_mesh.local_num_ghosts());

          KOKKOS_IF_ON_HOST(if ((par_env.rank() == 0 and (mirror_id == 25 or mirror_id == 3))) {
            const auto local_offsets = local_offsets_view(mirror_id);
            const auto num_neighbors_total = neighbor_counts(mirror_id);
            for (uint8_t sector = 0; sector < num_sectors; ++sector)
            {
              const auto num_neighbors_per_sector =
                core::NeighborLocalOffsets<dim>::decode_local_offset(local_offsets, sector + 1) -
                core::NeighborLocalOffsets<dim>::decode_local_offset(local_offsets, sector);

              for (uint8_t ineigh_sec = 0; ineigh_sec < num_neighbors_per_sector; ++ineigh_sec)
              {
                const auto ineigh =
                  ineigh_sec +
                  core::NeighborLocalOffsets<dim>::decode_local_offset(local_offsets, sector);
                const auto global_offset = global_offsets(mirror_id);
                const auto neigh_global_index = neighbor_octants_ids(global_offset + ineigh);
                const auto neigh_key = orchard_keys_device(neigh_global_index);
                const auto XYZ_corner = orchard_key_to_vertex_coord<dim>(neigh_key, false);
                KALYPSSO_INFO_ALL(
                  "mpi rank={} global_index={:5d} iOct={:4d} count={} sector={:2d} ineigh={:4d} "
                  "neighhor_id={:4d} quadrant_owner={} child_id={} is_ghost={:5} "
                  "neigh_key={:#0{}X} level={:2d} x,y,z={},{},{}",
                  par_env.rank(),
                  global_index,
                  mirror_id,
                  num_neighbors_total,
                  sector,
                  ineigh,
                  neigh_global_index,
                  mirror_owner(global_offset + ineigh),
                  orchard_key_t<dim>::child_id(mirror_key),
                  neigh_global_index >= amr_mesh.local_num_quadrants(),
                  neigh_key,
                  sizeof(neigh_key) * 2,
                  orchard_key_t<dim>::level(neigh_key),
                  XYZ_corner[IX],
                  XYZ_corner[IY],
                  XYZ_corner[IZ]);
              }
            }
          })
        }
      }
    } // dim == 3
    neighbor_connectivity.report(par_env, "for mirror octants");
  }

} // run_test

// ====================================================================
// ====================================================================
TEST(kalypsso_core, compute_number_of_neighbors_of_quadrant)
{

  // initialize mpi, kokkos and p4est, use default MPI communicator : MPI_COMM_WORLD
  ParallelEnv & par_env = *(*g_par_env_ptr);

#ifdef KALYPSSO_CORE_USE_SPDLOG
  kalypsso_spdlog_config(*global_argc, *global_argv, par_env.rank(), par_env.size());
#endif

  if (par_env.nRanks() != 5)
  {
    KALYPSSO_ERROR("This test is designed to run with 5 MPI ranks.");
  }
  else
  {

    {
      // run a 2d test
      ConfigMap config_map = broadcast_parameters("./mirror_test_2d.ini");
      kalypsso::run_test<2, kalypsso::HostDevice>(par_env, config_map);
    }

    // TODO make 3d mesh smaller (currently much too large for unit testing)
    {
      // run a 3d test
      ConfigMap config_map = broadcast_parameters("./mirror_test_3d.ini");
      kalypsso::run_test<3, kalypsso::HostDevice>(par_env, config_map);
    }
  }

} // TEST

} // namespace kalypsso
