// SPDX-FileCopyrightText: 2026 kalypsso-core authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * \file MirrorAndGhostBitMaskArray_test.cpp
 *
 * unit test for class MirrorAndGhostBitMaskArray.
 */

#include <kalypsso/core/MirrorAndGhostBitMaskArray.h>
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
#include <kalypsso/core/MirrorAndGhostBitMaskArray.h>
#include <kalypsso/core/utils_sector.h>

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

  constexpr bool mirror_octants_only = true;
  auto           neighbor_connectivity =
    core::NeighborConnectivity<dim, device_t>(par_env, brick_sizes, is_brick_periodic);
  core::NeighborConnectivity<dim, device_t>::refresh(
    neighbor_connectivity, *mesh_map, mirror_octants_only);

  mirror_quadrant_utils_metadata.update(*mesh_map, amr_mesh, neighbor_connectivity, config_map);

  const auto global_offsets = neighbor_connectivity.global_offsets();
  const auto local_offsets_view = neighbor_connectivity.local_offsets_view();
  const auto neighbor_counts = neighbor_connectivity.neighbor_count();
  const auto neighbor_octants_ids = neighbor_connectivity.neighbor_octants_ids();
  const auto mirror_owner = neighbor_connectivity.quadrant_owner();

  const auto mirror_global_indexes = mirror_quadrant_utils_metadata.mirror_global_indexes();
  const auto mirror_quadrant_mpi_ranks = mirror_quadrant_utils_metadata.mirror_quadrant_mpi_ranks();
  const auto active_neighbors = mirror_quadrant_utils_metadata.active_neighbors();

  const auto num_procs = par_env.size();

  // create a MirrorBitMaskConfig
  auto mirror_bit_mask_array = core::MirrorAndGhostBitMaskArray<dim, device_t>(par_env, config_map);

  mirror_bit_mask_array.register_mirror_bit_mask(block_sizes,
                                                 get_shift<dim>(-1),
                                                 block_sizes + 2 * 1,
                                                 core::MirrorAndGhostBitMaskArrayType::CELL_CENTER);
  mirror_bit_mask_array.register_mirror_bit_mask(block_sizes,
                                                 get_shift<dim>(-2),
                                                 block_sizes + 2 * 2,
                                                 core::MirrorAndGhostBitMaskArrayType::CELL_CENTER);

  auto flux_block_sizes_x = block_sizes;
  flux_block_sizes_x[IX] += 1;
  mirror_bit_mask_array.register_mirror_bit_mask(flux_block_sizes_x,
                                                 core::MirrorAndGhostBitMaskArrayType::FLUX_X);

  auto flux_block_sizes_y = block_sizes;
  flux_block_sizes_y[IY] += 1;
  mirror_bit_mask_array.register_mirror_bit_mask(flux_block_sizes_y,
                                                 core::MirrorAndGhostBitMaskArrayType::FLUX_Y);

  if constexpr (dim == 3)
  {
    auto flux_block_sizes_z = block_sizes;
    flux_block_sizes_z[IZ] += 1;
    mirror_bit_mask_array.register_mirror_bit_mask(flux_block_sizes_z,
                                                   core::MirrorAndGhostBitMaskArrayType::FLUX_Z);
  }

  mirror_bit_mask_array.update_all_masks(
    *mesh_map, amr_mesh, mirror_quadrant_utils_metadata, neighbor_connectivity);

  auto mask_id = 0;

  const uint8_t num_sectors = (dim == 2) ? 9 : 27;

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
    KALYPSSO_INFO("===================== 2D TEST =====================");
    if (par_env.rank() == 0)
    {
      const auto mask_mirror = mirror_bit_mask_array.get_mirror_bit_mask(mask_id);
      const auto mask_ghost = mirror_bit_mask_array.get_ghost_bit_mask(mask_id);
      const auto mask_config = mirror_bit_mask_array.mask_config(mask_id);

      for (int mirror_id = 0; mirror_id < orchard_keys_mirror.size(); ++mirror_id)
      {
        auto i_oct_mirror = mirror_global_indexes(mirror_id);

        if (i_oct_mirror == 1284)
        {
          const auto local_offsets = local_offsets_view(mirror_id);
          const auto num_neighbors_total = neighbor_counts(mirror_id);

          for (uint8_t sector = 0; sector < num_sectors; ++sector)
          {
            const auto num_neighbors_per_sector =
              core::NeighborLocalOffsets<dim>::decode_local_offset(local_offsets, sector + 1) -
              core::NeighborLocalOffsets<dim>::decode_local_offset(local_offsets, sector);

            for (uint8_t ineigh_sec = 0; ineigh_sec < num_neighbors_per_sector; ++ineigh_sec)
            {
              const auto ineigh = ineigh_sec + core::NeighborLocalOffsets<dim>::decode_local_offset(
                                                 local_offsets, sector);
              const auto global_offset = global_offsets(mirror_id);
              const auto neigh_global_index = neighbor_octants_ids(global_offset + ineigh);
              const auto neigh_key = orchard_keys_device(neigh_global_index);
              const auto XYZ_corner = orchard_key_to_vertex_coord<dim>(neigh_key, false);
              if (core::is_face_sector_2d(sector))
              {
                uint8_t f0 = core::get_face_id_2d(sector);
                KALYPSSO_INFO_ALL(
                  "mirror_id={:3d} mirror_global_id={:5d} mirror_owner_rank={:2d} "
                  "sector={:2d} neighbor_index={:2d} / {:2d} i_oct_neigh={:4d} active={:5} face   "
                  "{:4} {:4} level={:2d} x,y={:.4f},{:.4f}",
                  mirror_id,
                  i_oct_mirror,
                  mirror_quadrant_mpi_ranks(mirror_id),
                  sector,
                  ineigh,
                  neighbor_counts(mirror_id),
                  neighbor_octants_ids(global_offsets(mirror_id) + ineigh),
                  active_neighbors(global_offsets(mirror_id) + ineigh),
                  core::face_to_string(f0),
                  "",
                  orchard_key_t<dim>::level(neigh_key),
                  XYZ_corner[IX],
                  XYZ_corner[IY]);
              }
              else
              {
                uint8_t f0, f1;
                core::get_corner_ids_2d(sector, f0, f1);
                KALYPSSO_INFO_ALL(
                  "mirror_id={:3d} mirror_global_id={:5d} mirror_owner_rank={:2d} "
                  "sector={:2d} neighbor_index={:2d} / {:2d} i_oct_neigh={:4d} active={:5} corner "
                  "{:4} {:4} level={:2d} x,y={:.4f},{:.4f}",
                  mirror_id,
                  i_oct_mirror,
                  mirror_quadrant_mpi_ranks(mirror_id),
                  sector,
                  ineigh,
                  neighbor_counts(mirror_id),
                  neighbor_octants_ids(global_offsets(mirror_id) + ineigh),
                  active_neighbors(global_offsets(mirror_id) + ineigh),
                  core::face_to_string(f0),
                  core::face_to_string(f1),
                  orchard_key_t<dim>::level(neigh_key),
                  XYZ_corner[IX],
                  XYZ_corner[IY]);
              }
            } // for ineigh_sec
          } // for sector

          // print mask
          const auto mirror_offset = mask_config.num_bytes_per_quadrant() * mirror_id;

          for (int j = mask_config.block_sizes[IY] - 1; j >= 0; --j)
          {
            printf("Mirror mask j = %d | ", j);
            for (int i = 0; i < mask_config.block_sizes[IX]; ++i)
            {
              const auto ielem = i + mask_config.block_sizes[IX] * j;
              const auto byte = ielem / 8;
              const auto bit = ielem - 8 * byte;
              const auto tmp = mask_mirror(mirror_offset + byte);
              const auto value = (tmp >> bit) & 0x1;
              printf("%d ", value);
            }
            printf("\n");
          } // for j
        } // if
      } // for mirror_id

      for (int ighost : { 1338, 1361, 1316 })
      {
        const auto ghost_id = ighost - amr_mesh.local_num_quadrants();
        const auto ghost_offset = mask_config.num_bytes_per_quadrant() * ghost_id;

        for (int j = mask_config.block_sizes[IY] - 1; j >= 0; --j)
        {
          printf("ighost=%d ghost_id=%d Ghost mask j = %d | ", j, ighost, ghost_id);
          for (int i = 0; i < mask_config.block_sizes[IX]; ++i)
          {
            const auto ielem = i + mask_config.block_sizes[IX] * j;
            const auto byte = ielem / 8;
            const auto bit = ielem - 8 * byte;
            const auto tmp = mask_ghost(ghost_offset + byte);
            const auto value = (tmp >> bit) & 0x1;
            printf("%d ", value);
          }
          printf("\n");
        } // for j
      }

      // print mask offset,size
      for (size_t mask_id = 0; mask_id < mirror_bit_mask_array.num_bit_mask(); ++mask_id)
      {
        const auto mask_config = mirror_bit_mask_array.mask_config(mask_id);
        printf("mask_id=%ld mirror_offset=%ld mirror_size=%ld ghost_offset=%ld ghost_size=%ld\n",
               mask_id,
               mask_config.offset[core::BitMask::MIRROR],
               mask_config.size[core::BitMask::MIRROR],
               mask_config.offset[core::BitMask::GHOST],
               mask_config.size[core::BitMask::GHOST]);
      }


      // print offsets
      for (size_t mask_id = 0; mask_id < mirror_bit_mask_array.num_bit_mask(); ++mask_id)
      {
        const auto bit_mask_bytes_offsets =
          mirror_bit_mask_array.get_mirror_bit_mask_byte_offsets(mask_id);
        const auto begin = mirror_bit_mask_array.mask_config(mask_id).offset[core::BitMask::MIRROR];
        const auto end =
          begin + mirror_bit_mask_array.mask_config(mask_id).size[core::BitMask::MIRROR];
        printf("mask_id=%ld bit_mask_offset begin=%ld end=%ld\n", mask_id, begin, end);
        for (size_t i = 0; i < bit_mask_bytes_offsets.extent(0); ++i)
        {
          printf("mask_id=%ld offset(%ld)=%ld\n",
                 mask_id,
                 i,
                 bit_mask_bytes_offsets(i) - bit_mask_bytes_offsets(0));
        }
      }

      // print number of elements in mirror quadrants
      for (size_t mask_id = 0; mask_id < mirror_bit_mask_array.num_bit_mask(); ++mask_id)
      {
        printf("mask id = %ld Num elements in mirror quadrants: %ld\n",
               mask_id,
               mirror_bit_mask_array.get_mirror_num_elements(mask_id));
      }

      // print number of elements in mirror quadrants per MPI process
      for (size_t mask_id = 0; mask_id < mirror_bit_mask_array.num_bit_mask(); ++mask_id)
      {
        for (size_t i_proc = 0; i_proc < num_procs; ++i_proc)
        {
          // if (mirror_bit_mask_array.get_mirror_num_elements_per_mpi_proc(mask_id, i_proc))
          {
            printf(
              "mask id = %ld Offset and Num elements in mirror quadrants: %6ld %6ld in proc %ld\n",
              mask_id,
              mirror_bit_mask_array.get_mirror_offset_elements_per_mpi_proc(mask_id, i_proc),
              mirror_bit_mask_array.get_mirror_num_elements_per_mpi_proc(mask_id, i_proc),
              i_proc);
          }
        }
      }

      // print number of elements in ghost quadrants
      for (size_t mask_id = 0; mask_id < mirror_bit_mask_array.num_bit_mask(); ++mask_id)
      {
        printf("mask id = %ld Num elements in ghost quadrants: %ld\n",
               mask_id,
               mirror_bit_mask_array.get_ghost_num_elements(mask_id));
      }

    } // if rank == 0
  } // dim ==2
  else if constexpr (dim == 3)
  {
    KALYPSSO_INFO("===================== 3D TEST =====================");
    if (par_env.rank() == 0)
    {
      const auto mask_mirror = mirror_bit_mask_array.get_mirror_bit_mask(mask_id);
      const auto mask_ghost = mirror_bit_mask_array.get_ghost_bit_mask(mask_id);
      const auto mask_config = mirror_bit_mask_array.mask_config(mask_id);

      for (int mirror_id = 0; mirror_id < orchard_keys_mirror.size(); ++mirror_id)
      {
        auto i_oct_mirror = mirror_global_indexes(mirror_id);

        if (i_oct_mirror == 3 or i_oct_mirror == 27)
        {
          const auto local_offsets = local_offsets_view(mirror_id);
          const auto num_neighbors_total = neighbor_counts(mirror_id);

          for (uint8_t sector = 0; sector < num_sectors; ++sector)
          {
            const auto num_neighbors_per_sector =
              core::NeighborLocalOffsets<dim>::decode_local_offset(local_offsets, sector + 1) -
              core::NeighborLocalOffsets<dim>::decode_local_offset(local_offsets, sector);

            for (uint8_t ineigh_sec = 0; ineigh_sec < num_neighbors_per_sector; ++ineigh_sec)
            {
              const auto ineigh = ineigh_sec + core::NeighborLocalOffsets<dim>::decode_local_offset(
                                                 local_offsets, sector);
              const auto global_offset = global_offsets(mirror_id);
              const auto neigh_global_index = neighbor_octants_ids(global_offset + ineigh);
              const auto neigh_key = orchard_keys_device(neigh_global_index);
              const auto XYZ_corner = orchard_key_to_vertex_coord<dim>(neigh_key, false);
              if (core::is_face_sector_3d(sector))
              {
                uint8_t f0 = core::get_face_id_3d(sector);
                KALYPSSO_INFO_ALL(
                  "mirror_id={:3d} mirror_global_id={:5d} mirror_owner_rank={:2d} "
                  " sector={:2d} neighbor_index={:2d} / {:2d} i_oct_neigh={:4d} "
                  "active={:5} face    {:4} {:4} {:4} level={:2d} x,y,z={:.4f},{:.4f},{:.4f}",
                  mirror_id,
                  i_oct_mirror,
                  mirror_quadrant_mpi_ranks(mirror_id),
                  sector,
                  ineigh,
                  neighbor_counts(mirror_id),
                  neighbor_octants_ids(global_offsets(mirror_id) + ineigh),
                  active_neighbors(global_offsets(mirror_id) + ineigh),
                  core::face_to_string(f0),
                  "",
                  "",
                  orchard_key_t<dim>::level(neigh_key),
                  XYZ_corner[IX],
                  XYZ_corner[IY],
                  XYZ_corner[IZ]);
              }
              else if (core::is_edge_sector_3d(sector))
              {
                uint8_t f0, f1;
                core::get_edge_ids_3d(sector, f0, f1);
                KALYPSSO_INFO_ALL(
                  "mirror_id={:3d} mirror_global_id={:5d} mirror_owner_rank={:2d} "
                  " sector={:2d} neighbor_index={:2d} / {:2d} i_oct_neigh={:4d} "
                  "active={:5} edge    {:4} {:4} {:4} level={:2d} x,y,z={:.4f},{:.4f},{:.4f}",
                  mirror_id,
                  i_oct_mirror,
                  mirror_quadrant_mpi_ranks(mirror_id),
                  sector,
                  ineigh,
                  neighbor_counts(mirror_id),
                  neighbor_octants_ids(global_offsets(mirror_id) + ineigh),
                  active_neighbors(global_offsets(mirror_id) + ineigh),
                  core::face_to_string(f0),
                  core::face_to_string(f1),
                  "",
                  orchard_key_t<dim>::level(neigh_key),
                  XYZ_corner[IX],
                  XYZ_corner[IY],
                  XYZ_corner[IZ]);
              }
              else
              {
                uint8_t f0, f1, f2;
                core::get_corner_ids_3d(sector, f0, f1, f2);
                KALYPSSO_INFO_ALL(
                  "mirror_id={:3d} mirror_global_id={:5d} mirror_owner_rank={:2d} "
                  " sector={:2d} neighbor_index={:2d} / {:2d} i_oct_neigh={:4d} "
                  "active={:5} corner  {:4} {:4} {:4} level={:2d} x,y,z={:.4f},{:.4f},{:.4f}",
                  mirror_id,
                  i_oct_mirror,
                  mirror_quadrant_mpi_ranks(mirror_id),
                  sector,
                  ineigh,
                  neighbor_counts(mirror_id),
                  neighbor_octants_ids(global_offsets(mirror_id) + ineigh),
                  active_neighbors(global_offsets(mirror_id) + ineigh),
                  core::face_to_string(f0),
                  core::face_to_string(f1),
                  core::face_to_string(f2),
                  orchard_key_t<dim>::level(neigh_key),
                  XYZ_corner[IX],
                  XYZ_corner[IY],
                  XYZ_corner[IZ]);
              }
            } // for ineigh_sec
          } // for sector

          // print mask
          const auto mirror_offset = mask_config.num_bytes_per_quadrant() * mirror_id;

          for (int k = mask_config.block_sizes[IZ] - 1; k >= 0; --k)
          {
            printf("Mirror mask k = %d\n", k);
            for (int j = mask_config.block_sizes[IY] - 1; j >= 0; --j)
            {
              printf("Mirror mask j = %d | ", j);
              for (int i = 0; i < mask_config.block_sizes[IX]; ++i)
              {
                const auto ielem = i + mask_config.block_sizes[IX] * j +
                                   mask_config.block_sizes[IX] * mask_config.block_sizes[IY] * k;
                const auto byte = ielem / 8;
                const auto bit = ielem - 8 * byte;
                const auto tmp = mask_mirror(mirror_offset + byte);
                const auto value = (tmp >> bit) & 0x1;
                printf("%d ", value);
              }
              printf("|\n");
            }
            printf("\n");
          } // for k
        }
      } // for mirror_id

      for (int ighost : { 62, 65, 49 })
      {
        const auto ghost_id = ighost - amr_mesh.local_num_quadrants();
        const auto ghost_offset = mask_config.num_bytes_per_quadrant() * ghost_id;

        for (int k = mask_config.block_sizes[IZ] - 1; k >= 0; --k)
        {
          printf("ighost=%d ghost_id=%d Ghost mask k = %d | \n", ighost, ghost_id, k);
          for (int j = mask_config.block_sizes[IY] - 1; j >= 0; --j)
          {
            for (int i = 0; i < mask_config.block_sizes[IX]; ++i)
            {
              const auto ielem = i + mask_config.block_sizes[IX] * j +
                                 mask_config.block_sizes[IX] * mask_config.block_sizes[IY] * k;
              const auto byte = ielem / 8;
              const auto bit = ielem - 8 * byte;
              const auto tmp = mask_ghost(ghost_offset + byte);
              const auto value = (tmp >> bit) & 0x1;
              printf("%d ", value);
            }
            printf("\n");
          } // for j
          printf("\n");
        } // for k
      } // for ighost

      // print number of elements in mirror quadrants
      for (size_t mask_id = 0; mask_id < mirror_bit_mask_array.num_bit_mask(); ++mask_id)
      {
        printf("mask id = %ld Num elements in mirror quadrants: %ld\n",
               mask_id,
               mirror_bit_mask_array.get_mirror_num_elements(mask_id));
      }

      // print number of elements in ghost quadrants
      for (size_t mask_id = 0; mask_id < mirror_bit_mask_array.num_bit_mask(); ++mask_id)
      {
        printf("mask id = %ld Num elements in ghost quadrants: %ld\n",
               mask_id,
               mirror_bit_mask_array.get_ghost_num_elements(mask_id));
      }

    } // if rank == 0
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
