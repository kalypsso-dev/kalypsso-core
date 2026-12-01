// SPDX-FileCopyrightText: 2026 kalypsso-core authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * \file MirrorBitMaskArray_test.cpp
 *
 * unit test for class MirrorBitMaskArray.
 */

#include <kalypsso/core/MirrorBitMaskArray.h>
#include <kalypsso/core/kalypsso_core_config.h>
#include <kalypsso/core/kokkos_shared.h>
#include <kalypsso/core/models/Hydro.h>
#include <kalypsso/core/io_utils.h>
#include <kalypsso/core/Kokkos_Array_extensions.h>
#include <kalypsso/core/cmdline_utils.h>
#include <kalypsso/utils/log/kalypsso_log.h>
#include <kalypsso/core/real_type.h>

#include <kalypsso/core/MirrorQuadrantUtilsMetadata.h>
#include <kalypsso/core/NeighborConnectivity.h>
#include <kalypsso/core/MirrorBitMaskArray.h>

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

  auto mirror_quadrant_utils_metadata = core::MirrorQuadrantUtilsMetadata<dim, device_t>(par_env);

  auto neighbor_connectivity =
    core::NeighborConnectivity<dim, device_t>(par_env, *mesh_map, brick_sizes, is_brick_periodic);
  core::NeighborConnectivity<dim, device_t>::refresh(neighbor_connectivity, orchard_keys_mirror);

  mirror_quadrant_utils_metadata.update(*mesh_map, amr_mesh, neighbor_connectivity, config_map);

  const auto global_offsets = neighbor_connectivity.global_offsets();
  const auto neighbor_counts = neighbor_connectivity.neighbor_count();
  const auto neighbor_octants_ids = neighbor_connectivity.neighbor_octants_ids();

  const auto mirror_global_indexes = mirror_quadrant_utils_metadata.mirror_global_indexes();
  const auto mirror_quadrant_mpi_ranks = mirror_quadrant_utils_metadata.mirror_quadrant_mpi_ranks();
  const auto active_neighbors = mirror_quadrant_utils_metadata.active_neighbors();

  // create a MirrorBitMaskConfig
  auto mirror_bit_mask_array = core::MirrorBitMaskArray<dim, device_t>(config_map);

  mirror_bit_mask_array.register_mirror_bit_mask(block_sizes,
                                                 get_shift<dim>(-1),
                                                 block_sizes + 2 * 1,
                                                 core::MirrorBitMaskArrayType::CELL_CENTER);
  mirror_bit_mask_array.register_mirror_bit_mask(block_sizes,
                                                 get_shift<dim>(-2),
                                                 block_sizes + 2 * 2,
                                                 core::MirrorBitMaskArrayType::CELL_CENTER);

  mirror_bit_mask_array.update_all_masks(
    *mesh_map, mirror_quadrant_utils_metadata, neighbor_connectivity);

  {
    // for testing DataArrayBlock
    auto userdata_block_cell = initial_amr_setup.setup_initial_data_block_new(orchard_keys_device);

    std::string filename = dim == 2 ? "mirror_test_2d" : "mirror_test_3d";

    // provide mapping between variables Id and variables names
    const Hydro_t model(dim);

    DataWriter<dim, device_t, Hydro_t>::save(
      filename, userdata_block_cell, config_map, amr_mesh, model);
  }

  if constexpr (dim == 2)
  {
    if (par_env.rank() == 0)
    {
      const auto mask = mirror_bit_mask_array.get_mirror_bit_mask(0);
      const auto mask_config = mirror_bit_mask_array.mask_config(0);

      const uint32_t iOct = 1284;
      for (int mirror_id = 0; mirror_id < orchard_keys_mirror.size(); ++mirror_id)
      {
        auto i_oct_mirror = mirror_global_indexes(mirror_id);
        // KALYPSSO_INFO_ALL("mirror_id {} i_oct_mirror {}", mirror_id, i_oct_mirror);
        if (i_oct_mirror == iOct)
        {
          for (size_t i_neighbor = 0; i_neighbor < neighbor_counts(mirror_id); ++i_neighbor)
          {
            KALYPSSO_INFO_ALL(
              "mirror_id = {} global_id={} mirror_rank={} "
              "neighbor_index={} neighbor_count={} i_oct_neigh={} is_active_neighbor={}",
              mirror_id,
              i_oct_mirror,
              mirror_quadrant_mpi_ranks(mirror_id),
              i_neighbor,
              neighbor_counts(mirror_id),
              neighbor_octants_ids(global_offsets(mirror_id) + i_neighbor),
              active_neighbors(global_offsets(mirror_id) + i_neighbor));
          }
          // print mask
          const auto mirror_offset = mask_config.num_bytes_per_mirror() * mirror_id;

          for (int j = block_sizes[IY] - 1; j >= 0; --j)
          {
            printf("Mirror mask j = %d ", j);
            for (int i = 0; i < block_sizes[IX]; ++i)
            {
              const auto ielem = i + block_sizes[IX] * j;
              const auto byte = ielem / 8;
              const auto bit = ielem - 8 * byte;
              const auto tmp = mask(mirror_offset + byte);
              const auto value = (tmp >> bit) & 0x1;
              printf(" | i=%d mask=%d |", i, value);
            }
            printf("\n");
          }
        }
      }
    }
  } // dim ==2
  else if constexpr (dim == 3)
  {
    if (par_env.rank() == 0)
    {
      const auto     mask = mirror_bit_mask_array.get_mirror_bit_mask(0);
      const auto     mask_config = mirror_bit_mask_array.mask_config(0);
      const uint32_t iOct = 27;
      for (int mirror_id = 0; mirror_id < orchard_keys_mirror.size(); ++mirror_id)
      {
        auto i_oct_mirror = mirror_global_indexes(mirror_id);
        KALYPSSO_INFO_ALL("mirror_id {} i_oct_mirror {}", mirror_id, i_oct_mirror);
        if (i_oct_mirror == iOct)
        {
          for (size_t i_neighbor = 0; i_neighbor < neighbor_counts(mirror_id); ++i_neighbor)
          {
            KALYPSSO_INFO_ALL(
              "mirror_id = {} global_id={} mirror_rank={} "
              "neighbor_index={} neighbor_count={} i_oct_neigh={} is_active_neighbor={}",
              mirror_id,
              i_oct_mirror,
              mirror_quadrant_mpi_ranks(mirror_id),
              i_neighbor,
              neighbor_counts(mirror_id),
              neighbor_octants_ids(global_offsets(mirror_id) + i_neighbor),
              active_neighbors(global_offsets(mirror_id) + i_neighbor));
          }
          // print mask
          const auto mirror_offset = mask_config.num_bytes_per_mirror() * mirror_id;

          const auto k = 0;
          for (int j = block_sizes[IY] - 1; j >= 0; --j)
          {
            printf("Mirror mask j = %d ", j);
            for (int i = block_sizes[IX] - 1; i >= 0; --i)
            {
              const auto ielem = i + block_sizes[IX] * j + block_sizes[IX] * block_sizes[IY] * k;
              const auto byte = ielem / 8;
              const auto bit = ielem - 8 * byte;
              const auto tmp = mask(mirror_offset + byte);
              const auto value = (tmp >> bit) & 0x1;
              printf(" | i=%d mask=%d |", i, value);
            }
            printf("\n");
          }
        }
      }
    }
  } // dim == 3

} // run_test

// ====================================================================
// ====================================================================
TEST(kalypsso_core, mirror_bitmask_array)
{

  // initialize mpi, kokkos and p4est, use default MPI communicator : MPI_COMM_WORLD
  ParallelEnv & par_env = *(*g_par_env_ptr);

#ifdef KALYPSSO_CORE_USE_SPDLOG
  kalypsso_spdlog_config(*global_argc, *global_argv, par_env.rank(), par_env.size());
#endif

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

} // TEST

} // namespace kalypsso
