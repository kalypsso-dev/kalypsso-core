// SPDX-FileCopyrightText: 2026 kalypsso-core authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * \file MirrorAndGhostBitMaskArray.cpp
 */
#include <Kokkos_UnorderedMap.hpp>
#include <kalypsso/core/MirrorAndGhostBitMaskArray.h>

#include <kalypsso/core/orchard_key.h>
#include <kalypsso/core/brick_utils.h>
#include <kalypsso/core/kalypsso_comm_config.h>

namespace kalypsso
{

namespace core
{

// ====================================================================
// ====================================================================
template <size_t dim>
KOKKOS_FUNCTION auto
make_neighbor_quadrant_ghost_box(key_t const &                            key,
                                 key_t const &                            neigh_key,
                                 MirrorAndGhostBitMaskConfig<dim> const & config,
                                 Kokkos::Array<int8_t, dim> const &       dir,
                                 brick_size_t<dim> const &                brick_sizes,
                                 Kokkos::Array<bool, dim> const & is_brick_periodic) -> Box<dim>
{
  auto neighbor_box = Box<dim>(convert_coord<dim, int32_t, real_t>(config.shift),
                               convert_coord<dim, int32_t, real_t>(config.cell_ghost_sizes));

  // use vertex coordinates
  const auto dx_neigh = compute_cell_length<dim>(neigh_key, config.block_sizes[IX]);
  neighbor_box.homothety(dx_neigh);

  const auto lower_left_coord_neigh = orchard_key_to_vertex_coord<dim>(neigh_key, false);
  neighbor_box.translate(lower_left_coord_neigh);

  // check if we need to move box due to periodic border condition
  // WARNING this valid as we use vertex space coordinates
  if (is_brick_periodic[IX] and
      orchard_key_t<dim>::is_at_domain_border(key, Face::XMIN, brick_sizes) and dir[IX] < 0)
  {
    neighbor_box.template translate_along<IX>(-brick_sizes[IX]);
  }
  if (is_brick_periodic[IX] and
      orchard_key_t<dim>::is_at_domain_border(key, Face::XMAX, brick_sizes) and dir[IX] > 0)
  {
    neighbor_box.template translate_along<IX>(+brick_sizes[IX]);
  }

  if (is_brick_periodic[IY] and
      orchard_key_t<dim>::is_at_domain_border(key, Face::YMIN, brick_sizes) and dir[IY] < 0)
  {
    neighbor_box.template translate_along<IY>(-brick_sizes[IY]);
  }
  if (is_brick_periodic[IY] and
      orchard_key_t<dim>::is_at_domain_border(key, Face::YMAX, brick_sizes) and dir[IY] > 0)
  {
    neighbor_box.template translate_along<IY>(+brick_sizes[IY]);
  }

  if constexpr (dim == 3)
  {
    if (is_brick_periodic[IZ] and
        orchard_key_t<dim>::is_at_domain_border(key, Face::ZMIN, brick_sizes) and dir[IZ] < 0)
    {
      neighbor_box.template translate_along<IZ>(-brick_sizes[IZ]);
    }
    if (is_brick_periodic[IZ] and
        orchard_key_t<dim>::is_at_domain_border(key, Face::ZMAX, brick_sizes) and dir[IZ] > 0)
    {
      neighbor_box.template translate_along<IZ>(+brick_sizes[IZ]);
    }
  }

  return neighbor_box;

} // make_neighbor_quadrant_ghost_box

// ====================================================================
// ====================================================================
template <size_t dim, typename device_t>
void
MirrorAndGhostBitMaskArray<dim, device_t>::exchange_all_masks(AMRmesh<dim> const & amr_mesh)
{
  // total number of MPI procs
  const auto num_procs = m_par_env.size();

  // vector of MPI request for asynchronous send and receives
  std::vector<MPI_Request> requests;

  size_t num_requests_recv = 0;
  size_t num_requests_send = 0;

  //
  // Compute the total number of MPI request (send and receive)
  //
  for (auto iproc = 0; iproc < num_procs; ++iproc)
  {
    const auto nghosts = amr_mesh.local_num_ghosts(iproc);
    KALYPSSO_ASSERT(nghosts >= 0);
    if (nghosts > 0)
    {
      num_requests_recv += m_num_bit_mask;
    }

    const auto nmirrors = amr_mesh.local_num_mirrors(iproc);
    KALYPSSO_ASSERT(nmirrors >= 0);
    if (nmirrors > 0)
    {
      num_requests_send += m_num_bit_mask;
    }
  }
  requests.resize(num_requests_recv + num_requests_send);

  //
  // Start to receive ghost data. num_recv is the total number of message to receive.
  //
  uint32_t num_recv = 0;
  for (auto iproc = 0; iproc < num_procs; ++iproc)
  {
    // number of ghosts quadrants owned by remote MPI process iproc
    const auto nghosts = amr_mesh.local_num_ghosts(iproc);
    KALYPSSO_ASSERT(nghosts >= 0);

    // if nghosts = 0, it means MPI process don't actually own ghosts, we won't receive any data
    // from MPI process iproc

    // MPI process iproc actually owns interesting data, we want to receive those data
    if (nghosts > 0)
    {
      for (size_t i_mask = 0; i_mask < m_num_bit_mask; ++i_mask)
      {

        const auto recv_buff = get_ghost_bit_mask(i_mask, amr_mesh, static_cast<size_t>(iproc));

        requests[num_recv] = m_par_env.comm().MPI_Irecv(
          recv_buff, iproc, KALYPSSO_COMM_GHOST_EXCHANGE_TAG + static_cast<int>(i_mask));

        num_recv++;
      }
    }
  } // end for iproc

  //
  // Start to send mirror data. num_send is the total number of message to send.
  //
  uint32_t num_send = 0;
  for (auto iproc = 0; iproc < num_procs; ++iproc)
  {
    // number of mirror quadrants owned by current MPI process to be filled
    const auto nmirrors = amr_mesh.local_num_mirrors(iproc);
    KALYPSSO_ASSERT(nmirrors >= 0);

    // if nmirrors = 0, it means current MPI process don't need to send data to MPI process
    // iproc

    if (nmirrors > 0)
    {
      for (size_t i_mask = 0; i_mask < m_num_bit_mask; ++i_mask)
      {

        const auto send_buff = get_mirror_bit_mask(i_mask, amr_mesh, static_cast<size_t>(iproc));

        requests[num_requests_recv + num_send] = m_par_env.comm().MPI_Isend(
          send_buff, iproc, KALYPSSO_COMM_GHOST_EXCHANGE_TAG + static_cast<int>(i_mask));

        num_send++;
      }
    }
  } // end for iproc

  //
  // let's wait for all send/recv comm to finish
  //
  m_par_env.comm().MPI_Waitall(static_cast<int32_t>(num_requests_recv + num_requests_send),
                               requests.data());

} // MirrorAndGhostBitMaskArray<dim, device_t>::exchange_all_masks

// ====================================================================
// ====================================================================
template <size_t dim, typename device_t>
void
MirrorAndGhostBitMaskArray<dim, device_t>::update_mask(
  InternalToken,
  MeshMap<dim, device_t> &                           mesh_map,
  MirrorQuadrantUtilsMetadata<dim, device_t> const & mirror_quad_metadata,
  NeighborConnectivity<dim, device_t> const &        mirror_connectivity,
  size_t                                             mask_id)
{
  const auto num_mirrors = mesh_map.get_amr_mesh_info().local_num_mirrors();

  const auto config = m_mirror_bit_mask_configs_host(mask_id);

  const auto mask_array = get_mirror_bit_mask(mask_id);

  const auto mirror_keys = mesh_map.mirror_orchard_keys();
  const auto keys = mesh_map.orchard_keys();

  const auto neighbor_count = mirror_connectivity.neighbor_count();
  const auto neighbor_octants_ids = mirror_connectivity.neighbor_octants_ids();
  const auto global_offsets = mirror_connectivity.global_offsets();
  const auto local_offsets_view = mirror_connectivity.local_offsets_view();

  // const auto amr_mesh_info = mesh_map.get_amr_mesh_info();
  // const auto local_num_quadrants = amr_mesh_info.local_num_quadrants();
  // const auto local_num_ghosts = amr_mesh_info.local_num_ghosts();

  const auto active_neighbors = mirror_quad_metadata.active_neighbors();

  const auto brick_sizes = get_brick_sizes<dim>(m_config_map);
  const auto is_brick_periodic = get_brick_periodicity<dim>(m_config_map);

  constexpr uint8_t num_sectors = (dim == 2) ? 9 : 27;

  auto   num_bytes_per_quadrant = config.num_bytes_per_quadrant();
  size_t num_iterations = static_cast<size_t>(num_mirrors) * num_bytes_per_quadrant;

  if (config.type == +MirrorAndGhostBitMaskArrayType::CELL_CENTER)
  {
    Kokkos::parallel_for(
      "MirrorAndGhostBitMaskArray<dim, device_t>::update_mask - type CELL_CENTER",
      Kokkos::RangePolicy<exec_space>(0, num_iterations),
      KOKKOS_LAMBDA(const size_t index) {
        uint8_t res = 0;

        // index = i_byte + num_bytes_per_quadrant * i_mirror
        const auto i_mirror = index / num_bytes_per_quadrant;
        const auto i_byte = index - i_mirror * num_bytes_per_quadrant;

        const auto i_elem_offset = i_byte * 8;

        const auto mirror_key = mirror_keys(i_mirror);
        const auto global_offset = global_offsets(i_mirror);

        // process 8 by 8 elements
        for (size_t i_elem = i_elem_offset; i_elem < i_elem_offset + 8; ++i_elem)
        {
          if (i_elem < config.num_elements_per_quadrant())
          {

            // algorithm:
            // construct box corresponding to current cell element
            // for all active neighbor quadrant
            //   - construct box corresponding to stencil ghost shape
            //   - if current cell box intersects neighbor box, set bit mask to 1
            // WARNING: here, for simplicity we use vertex space coordinates (not real space)

            const auto ijk =
              cellindex_to_coord<dim>(static_cast<int32_t>(i_elem), config.block_sizes);
            const auto xyz_lower_left =
              orchard_key_to_corner_coord<dim>(mirror_key, ijk, config.block_sizes[IX], 0);
            const auto dx_cell = compute_cell_length<dim>(mirror_key, config.block_sizes[IX]);

            const auto cell_box = Box<dim>(xyz_lower_left, make_kokkos_array<dim, real_t>(dx_cell));

            const auto local_offsets = local_offsets_view(i_mirror);

            // for all mirror neighbors
            for (uint8_t sector = 0; sector < num_sectors; ++sector)
            {
              const auto sector_offset =
                core::NeighborLocalOffsets<dim>::decode_local_offset(local_offsets, sector);
              const auto num_neighbors_per_sector =
                core::NeighborLocalOffsets<dim>::decode_local_offset(local_offsets, sector + 1) -
                sector_offset;

              const auto dir = get_direction_from_sector<dim>(sector);

              for (uint8_t ineigh_sec = 0; ineigh_sec < num_neighbors_per_sector; ++ineigh_sec)
              {
                const auto i_neighbor = static_cast<size_t>(ineigh_sec + sector_offset);

                // octant id of neighbor
                const auto i_oct_neigh = neighbor_octants_ids(global_offset + i_neighbor);

                // check if neighbor is "active" (must be ghost which MPI owned match MPI rank
                // associated to current mirror)
                if (active_neighbors(global_offset + i_neighbor))
                {
                  const auto neigh_key = keys(i_oct_neigh);
                  const auto neighbor_box = make_neighbor_quadrant_ghost_box(
                    mirror_key, neigh_key, config, dir, brick_sizes, is_brick_periodic);
                  if (cell_box.intersect(neighbor_box))
                  {
                    const auto i_bit = i_elem - i_elem_offset;
                    res |= (uint8_t{ 1 } << i_bit);
                  }
                }
              } // for i_neigh_sec
            } // end for sector
          } // end if i_elem
        } // end for i_elem

        mask_array(index) = res;
      });
  }
  else
  {
    //  config.type == +MirrorAndGhostBitMaskArrayType::FLUX_X or FLUX_Y or FLUX_Z

    const auto flux_dir = [&config]() {
      if (config.type == +MirrorAndGhostBitMaskArrayType::FLUX_X)
        return IX;
      else if (config.type == +MirrorAndGhostBitMaskArrayType::FLUX_Y)
        return IY;
      else if (config.type == +MirrorAndGhostBitMaskArrayType::FLUX_Z)
        return IZ;
      return IX;
    }();

    Kokkos::parallel_for(
      "MirrorAndGhostBitMaskArray<dim, device_t>::update_mask - type FLUX",
      Kokkos::RangePolicy<exec_space>(0, num_iterations),
      KOKKOS_LAMBDA(const size_t index) {
        uint8_t res = 0;

        // index = i_byte + num_bytes_per_quadrant * i_mirror
        const auto i_mirror = index / num_bytes_per_quadrant;
        const auto i_byte = index - i_mirror * num_bytes_per_quadrant;

        const auto i_elem_offset = i_byte * 8;

        const auto mirror_key = mirror_keys(i_mirror);
        const auto global_offset = global_offsets(i_mirror);

        // process 8 by 8 elements
        for (size_t i_elem = i_elem_offset; i_elem < i_elem_offset + 8; ++i_elem)
        {
          if (i_elem < config.num_elements_per_quadrant())
          {

            // algorithm:
            // construct box corresponding to current cell element
            // for all active neighbor quadrant
            //   - construct box corresponding to stencil ghost shape
            //   - if current cell box intersects neighbor box, set bit mask to 1
            // WARNING: here, for simplicity we use vertex space coordinates (not real space)

            const auto ijk =
              cellindex_to_coord<dim>(static_cast<int32_t>(i_elem), config.block_sizes);
            const auto xyz_lower_left =
              orchard_key_to_corner_coord<dim>(mirror_key, ijk, config.block_sizes[IX], 0);
            const auto dx_cell = compute_cell_length<dim>(mirror_key, config.block_sizes[IX]);

            const auto cell_box = Box<dim>(xyz_lower_left, make_kokkos_array<dim, real_t>(dx_cell));

            const auto local_offsets = local_offsets_view(i_mirror);

            // only check face neighbors
            const auto face_sectors = get_sectors_from_face_direction<dim>(flux_dir);

            // i_sector can also be thought as left face / right face id
            for (uint8_t i_sector = 0; i_sector < 2; ++i_sector)
            {
              const auto sector = face_sectors[i_sector];

              const auto sector_offset =
                core::NeighborLocalOffsets<dim>::decode_local_offset(local_offsets, sector);
              const auto num_neighbors_per_sector =
                core::NeighborLocalOffsets<dim>::decode_local_offset(local_offsets, sector + 1) -
                sector_offset;

              for (uint8_t ineigh_sec = 0; ineigh_sec < num_neighbors_per_sector; ++ineigh_sec)
              {
                const auto i_neighbor = static_cast<size_t>(ineigh_sec + sector_offset);

                // check if neighbor is "active" (must be ghost which MPI owned match MPI rank
                // associated to current mirror)
                if (active_neighbors(global_offset + i_neighbor))
                {
                  if ((i_sector == 0 and ijk[flux_dir] == 0) or
                      (i_sector == 1 and ijk[flux_dir] == (config.block_sizes[flux_dir] - 1)))
                  {
                    const auto i_bit = i_elem - i_elem_offset;
                    res |= (uint8_t{ 1 } << i_bit);
                  }
                }
              } // for i_neigh_sec
            } // end for sector
          } // end if i_elem
        } // end for i_elem

        mask_array(index) = res;
      });
  }

} // MirrorAndGhostBitMaskArray<dim, device_t>::update_mask

// ====================================================================
// ====================================================================
template <size_t dim, typename device_t>
void
MirrorAndGhostBitMaskArray<dim, device_t>::reset(size_t num_mirrors, size_t num_ghosts)
{
  //
  // update offsets and sizes (on host) - mirror quadrants
  //
  if (m_num_bit_mask > 0)
  {
    m_mirror_bit_mask_configs_host(0).offset[BitMask::MIRROR] = 0;
    m_mirror_bit_mask_configs_host(0).size[BitMask::MIRROR] =
      m_mirror_bit_mask_configs_host(0).bit_mask_size_in_bytes(num_mirrors);
  }

  for (size_t i_mask = 1; i_mask < m_num_bit_mask; ++i_mask)
  {
    m_mirror_bit_mask_configs_host(i_mask).offset[BitMask::MIRROR] =
      m_mirror_bit_mask_configs_host(i_mask - 1).offset[BitMask::MIRROR] +
      m_mirror_bit_mask_configs_host(i_mask - 1).size[BitMask::MIRROR];
    m_mirror_bit_mask_configs_host(i_mask).size[BitMask::MIRROR] =
      m_mirror_bit_mask_configs_host(i_mask).bit_mask_size_in_bytes(num_mirrors);
  }

  //
  // update offsets and sizes (on host) - ghost quadrants
  //
  m_mirror_bit_mask_configs_host(0).offset[BitMask::GHOST] = 0;
  m_mirror_bit_mask_configs_host(0).size[BitMask::GHOST] =
    m_mirror_bit_mask_configs_host(0).bit_mask_size_in_bytes(num_ghosts);

  for (size_t i_mask = 1; i_mask < m_num_bit_mask; ++i_mask)
  {
    m_mirror_bit_mask_configs_host(i_mask).offset[BitMask::GHOST] =
      m_mirror_bit_mask_configs_host(i_mask - 1).offset[BitMask::GHOST] +
      m_mirror_bit_mask_configs_host(i_mask - 1).size[BitMask::GHOST];
    m_mirror_bit_mask_configs_host(i_mask).size[BitMask::GHOST] =
      m_mirror_bit_mask_configs_host(i_mask).bit_mask_size_in_bytes(num_ghosts);
  }

  // copy back configs on device
  Kokkos::deep_copy(m_mirror_bit_mask_configs.logical_view(),
                    m_mirror_bit_mask_configs_host.logical_view());

  // compute total size and resize storage
  Kokkos::Array<size_t, 2> total_size{ 0, 0 };
  for (size_t i_mask = 0; i_mask < m_num_bit_mask; ++i_mask)
  {
    total_size[BitMask::MIRROR] += m_mirror_bit_mask_configs_host(i_mask).size[BitMask::MIRROR];
    total_size[BitMask::GHOST] += m_mirror_bit_mask_configs_host(i_mask).size[BitMask::GHOST];
  }

  m_storage_mirror.resize(total_size[BitMask::MIRROR]);
  m_storage_ghost.resize(total_size[BitMask::GHOST]);

  // for (size_t i_mask = 0; i_mask < m_num_bit_mask; ++i_mask)
  // {
  //   m_mirror_bit_mask_configs_host(i_mask).print();
  // }

} // MirrorAndGhostBitMaskArray<dim, device_t>::reset

// ====================================================================
// ====================================================================
template <size_t dim, typename device_t>
size_t
MirrorAndGhostBitMaskArray<dim, device_t>::register_mirror_bit_mask(
  block_size_t<dim> const &      block_sizes,
  shift_t<dim> const &           shift,
  block_size_t<dim> const &      cell_ghost_sizes,
  MirrorAndGhostBitMaskArrayType mirror_bit_mask_type)
{
  // get new mirror mirror bit mask id
  auto mirror_bit_mask_id = m_num_bit_mask;

  // create new config
  const auto config = MirrorAndGhostBitMaskConfig<dim>(
    mirror_bit_mask_id, block_sizes, shift, cell_ghost_sizes, mirror_bit_mask_type);

  // add a new config in array (on host)
  m_mirror_bit_mask_configs_host.resize(m_num_bit_mask + 1);
  m_mirror_bit_mask_configs_host(mirror_bit_mask_id) = config;

  m_num_bit_mask++;

  return mirror_bit_mask_id;

} // MirrorAndGhostBitMaskArray<dim, device_t>::register_mirror_bit_mask

// ====================================================================
// ====================================================================
template <size_t dim, typename device_t>
size_t
MirrorAndGhostBitMaskArray<dim, device_t>::register_mirror_bit_mask(
  block_size_t<dim> const &              block_sizes,
  MirrorAndGhostBitMaskArrayType const & mirror_bit_mask_type)
{
  // special case when dealing with a flux array
  const auto shift = get_shift<dim>(0);
  const auto cell_ghost_sizes = get_block_size<dim>(0);

  return register_mirror_bit_mask(block_sizes, shift, cell_ghost_sizes, mirror_bit_mask_type);

} // MirrorAndGhostBitMaskArray<dim, device_t>::register_mirror_bit_mask

// ====================================================================
// ====================================================================
template <size_t dim, typename device_t>
void
MirrorAndGhostBitMaskArray<dim, device_t>::update_all_masks(
  MeshMap<dim, device_t> &                           mesh_map,
  AMRmesh<dim> const &                               amr_mesh,
  MirrorQuadrantUtilsMetadata<dim, device_t> const & mirror_quad_metadata,
  NeighborConnectivity<dim, device_t> const &        mirror_connectivity)
{
  // 1. resize configs array on device
  m_mirror_bit_mask_configs.resize(m_num_bit_mask);

  // 2.
  // - recompute all offsets and sizes (and update configs on device)
  // - copy configuration on device
  // - resize storage (mirror and ghost)
  if (m_num_bit_mask > 0)
  {
    reset(static_cast<size_t>(mesh_map.get_amr_mesh_info().local_num_mirrors()),
          static_cast<size_t>(mesh_map.get_amr_mesh_info().local_num_ghosts()));
  }

  // 3. recompute mask pattern for all mirror quadrants
  for (size_t i_mask = 0; i_mask < m_num_bit_mask; ++i_mask)
  {
    update_mask(InternalToken{}, mesh_map, mirror_quad_metadata, mirror_connectivity, i_mask);
  }

  // fence before MPI exchange
  Kokkos::fence();

  // 4. MPI exchange
  exchange_all_masks(amr_mesh);

  // 5. compute mask byte offsets that will be used to pack/unpack MPI message with user data
  update_mask_byte_offsets(InternalToken{});

  // 6. update number of elements per mask
  m_num_elements_mirror.resize(m_num_bit_mask);
  m_num_elements_ghost.resize(m_num_bit_mask);
  m_num_elements_mirror_host.resize(m_num_bit_mask);
  m_num_elements_ghost_host.resize(m_num_bit_mask);

  {
    const auto num_elements_mirror = m_num_elements_mirror;
    const auto num_elements_ghost = m_num_elements_ghost;
    const auto num_mask = m_num_bit_mask;
    const auto mirror_bit_mask_configs = m_mirror_bit_mask_configs;
    const auto storage_mirror_byte_offsets = m_storage_mirror_byte_offsets;
    const auto storage_ghost_byte_offsets = m_storage_ghost_byte_offsets;

    Kokkos::parallel_for(
      "Refresh num elements in mirrror and ghost",
      Kokkos::RangePolicy<exec_space>(0, 1),
      KOKKOS_LAMBDA(const int) {
        for (size_t mask_id = 0; mask_id < num_mask; ++mask_id)
        {
          const auto offset = mirror_bit_mask_configs(mask_id).offset[BitMask::MIRROR];
          const auto size = mirror_bit_mask_configs(mask_id).size[BitMask::MIRROR];
          num_elements_mirror(mask_id) =
            storage_mirror_byte_offsets(offset + size) - storage_mirror_byte_offsets(offset);
        }
        for (size_t mask_id = 0; mask_id < num_mask; ++mask_id)
        {
          const auto offset = mirror_bit_mask_configs(mask_id).offset[BitMask::GHOST];
          const auto size = mirror_bit_mask_configs(mask_id).size[BitMask::GHOST];
          num_elements_ghost(mask_id) =
            storage_ghost_byte_offsets(offset + size) - storage_ghost_byte_offsets(offset);
        }
      });

    Kokkos::deep_copy(m_num_elements_mirror_host.logical_view(),
                      m_num_elements_mirror.logical_view());
    Kokkos::deep_copy(m_num_elements_ghost_host.logical_view(),
                      m_num_elements_ghost.logical_view());
  }

  // 7. update number of elements per mask per MPI proc
  const auto num_procs = static_cast<size_t>(m_par_env.size());
  m_num_elements_mirror_per_mpi_proc.resize(m_num_bit_mask * num_procs);
  m_num_elements_ghost_per_mpi_proc.resize(m_num_bit_mask * num_procs);
  m_num_elements_mirror_per_mpi_proc_host.resize(m_num_bit_mask * num_procs);
  m_num_elements_ghost_per_mpi_proc_host.resize(m_num_bit_mask * num_procs);

  m_offset_elements_mirror_per_mpi_proc.resize(m_num_bit_mask * num_procs);
  m_offset_elements_ghost_per_mpi_proc.resize(m_num_bit_mask * num_procs);
  m_offset_elements_mirror_per_mpi_proc_host.resize(m_num_bit_mask * num_procs);
  m_offset_elements_ghost_per_mpi_proc_host.resize(m_num_bit_mask * num_procs);

  {
    const auto num_elements_mirror_per_mpi_proc = m_num_elements_mirror_per_mpi_proc;
    const auto offset_elements_mirror_per_mpi_proc = m_offset_elements_mirror_per_mpi_proc;
    const auto num_elements_ghost_per_mpi_proc = m_num_elements_ghost_per_mpi_proc;
    const auto offset_elements_ghost_per_mpi_proc = m_offset_elements_ghost_per_mpi_proc;
    const auto num_mask = m_num_bit_mask;
    const auto mirror_bit_mask_configs = m_mirror_bit_mask_configs;
    const auto storage_mirror_byte_offsets = m_storage_mirror_byte_offsets;
    const auto storage_ghost_byte_offsets = m_storage_ghost_byte_offsets;

    const auto mirror_proc_offsets = mirror_quad_metadata.mirror_proc_offsets();
    const auto ghost_proc_offsets = mirror_quad_metadata.ghost_proc_offsets();

    Kokkos::parallel_for(
      "Refresh num elements in mirror and ghost per MPI process",
      Kokkos::RangePolicy<exec_space>(0, num_procs),
      KOKKOS_LAMBDA(const size_t i_proc) {
        for (size_t mask_id = 0; mask_id < num_mask; ++mask_id)
        {
          const auto offset0 = mirror_bit_mask_configs(mask_id).offset[BitMask::MIRROR];
          const auto offset = offset0 + mirror_proc_offsets(i_proc) *
                                          mirror_bit_mask_configs(mask_id).num_bytes_per_quadrant();
          const auto size = (mirror_proc_offsets(i_proc + 1) - mirror_proc_offsets(i_proc)) *
                            mirror_bit_mask_configs(mask_id).num_bytes_per_quadrant();
          num_elements_mirror_per_mpi_proc(i_proc + num_procs * mask_id) =
            storage_mirror_byte_offsets(offset + size) - storage_mirror_byte_offsets(offset);
          offset_elements_mirror_per_mpi_proc(i_proc + num_procs * mask_id) =
            storage_mirror_byte_offsets(offset) - storage_mirror_byte_offsets(offset0);
        }
        for (size_t mask_id = 0; mask_id < num_mask; ++mask_id)
        {
          const auto offset0 = mirror_bit_mask_configs(mask_id).offset[BitMask::GHOST];
          const auto offset = offset0 + ghost_proc_offsets(i_proc) *
                                          mirror_bit_mask_configs(mask_id).num_bytes_per_quadrant();
          const auto size = (ghost_proc_offsets(i_proc + 1) - ghost_proc_offsets(i_proc)) *
                            mirror_bit_mask_configs(mask_id).num_bytes_per_quadrant();
          num_elements_ghost_per_mpi_proc(i_proc + num_procs * mask_id) =
            storage_ghost_byte_offsets(offset + size) - storage_ghost_byte_offsets(offset);
          offset_elements_ghost_per_mpi_proc(i_proc + num_procs * mask_id) =
            storage_ghost_byte_offsets(offset) - storage_ghost_byte_offsets(offset0);
        }
      });

    Kokkos::deep_copy(m_num_elements_mirror_per_mpi_proc_host.logical_view(),
                      num_elements_mirror_per_mpi_proc.logical_view());
    Kokkos::deep_copy(m_num_elements_ghost_per_mpi_proc_host.logical_view(),
                      num_elements_ghost_per_mpi_proc.logical_view());

    Kokkos::deep_copy(m_offset_elements_mirror_per_mpi_proc_host.logical_view(),
                      offset_elements_mirror_per_mpi_proc.logical_view());
    Kokkos::deep_copy(m_offset_elements_ghost_per_mpi_proc_host.logical_view(),
                      offset_elements_ghost_per_mpi_proc.logical_view());
  }

} // MirrorAndGhostBitMaskArray<dim, device_t>::update_all_masks

// ====================================================================
// ====================================================================
template <size_t dim, typename device_t>
void
MirrorAndGhostBitMaskArray<dim, device_t>::update_mask_byte_offsets(InternalToken)
{
  // 1. retrieve total size (in bytes) of the mirror and ghost masks
  Kokkos::Array<size_t, 2> total_size{ 0, 0 };
  for (size_t i_mask = 0; i_mask < m_num_bit_mask; ++i_mask)
  {
    total_size[BitMask::MIRROR] += m_mirror_bit_mask_configs_host(i_mask).size[BitMask::MIRROR];
    total_size[BitMask::GHOST] += m_mirror_bit_mask_configs_host(i_mask).size[BitMask::GHOST];
  }

  // 2. memory allocation for byte offsets
  m_storage_mirror_byte_offsets.resize(total_size[BitMask::MIRROR] + 1);
  m_storage_ghost_byte_offsets.resize(total_size[BitMask::GHOST] + 1);

  // 3. parallel scan sum all mask data
  const auto storage_mirror = m_storage_mirror;
  const auto storage_mirror_byte_offsets = m_storage_mirror_byte_offsets;

  const auto storage_ghost = m_storage_ghost;
  const auto storage_ghost_byte_offsets = m_storage_ghost_byte_offsets;

  size_t total_mirror_elements = 0;
  Kokkos::parallel_scan(
    "ComputeOffsets on mirror",
    Kokkos::RangePolicy<exec_space>(0, total_size[BitMask::MIRROR]),
    KOKKOS_LAMBDA(const size_t i, size_t & update, const bool final) {
      // Kokkos::popcount count the number of bits equal to 1
      size_t count = static_cast<size_t>(Kokkos::popcount(storage_mirror(i)));

      if (final)
      {
        storage_mirror_byte_offsets(i) = update;
        // Last iteration also write the total offsets
        if (i == total_size[BitMask::MIRROR] - 1)
        {
          storage_mirror_byte_offsets(total_size[BitMask::MIRROR]) = update + count;
        }
      }
      update += count;
    },
    total_mirror_elements);

  // on empty mirror mask storage (no mirrors) the scan lambda never runs: write the sentinel
  // offset explicitly
  if (total_size[BitMask::MIRROR] == 0)
  {
    Kokkos::deep_copy(m_storage_mirror_byte_offsets.logical_view(), 0);
  }

  size_t total_ghost_elements = 0;
  Kokkos::parallel_scan(
    "ComputeOffsets on ghost",
    Kokkos::RangePolicy<exec_space>(0, total_size[BitMask::GHOST]),
    KOKKOS_LAMBDA(const size_t i, size_t & update, const bool final) {
      // Kokkos::popcount count the number of bits equal to 1
      size_t count = static_cast<size_t>(Kokkos::popcount(storage_ghost(i)));

      if (final)
      {
        storage_ghost_byte_offsets(i) = update;
        // Last iteration also write the total offsets
        if (i == total_size[BitMask::GHOST] - 1)
        {
          storage_ghost_byte_offsets(total_size[BitMask::GHOST]) = update + count;
        }
      }
      update += count;
    },
    total_ghost_elements);

  // on empty ghost mask storage (no ghosts) the scan lambda never runs: write the sentinel
  // offset explicitly
  if (total_size[BitMask::GHOST] == 0)
  {
    Kokkos::deep_copy(m_storage_ghost_byte_offsets.logical_view(), 0);
  }

} // MirrorAndGhostBitMaskArray<dim, device_t>::update_mask_byte_offsets

// explicit template instantiation
template class MirrorAndGhostBitMaskArray<2, kalypsso::DefaultDevice>;
template class MirrorAndGhostBitMaskArray<3, kalypsso::DefaultDevice>;

} // namespace core

} // namespace kalypsso
