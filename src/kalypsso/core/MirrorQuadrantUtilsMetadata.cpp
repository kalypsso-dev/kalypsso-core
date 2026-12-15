// SPDX-FileCopyrightText: 2026 kalypsso-core authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * \file MirrorQuadrantUtilsMetadata.cpp
 */
#include <kalypsso/core/MirrorQuadrantUtilsMetadata.h>

#include <kalypsso/core/StencilHelper.h>

namespace kalypsso
{

namespace core
{

// ====================================================================
// ====================================================================
template <size_t dim, typename device_t>
void
MirrorQuadrantUtilsMetadata<dim, device_t>::update_ghost_mpi_ranks(AMRmesh<dim> const & amr_mesh)
{

  m_ghost_quadrant_mpi_ranks.resize(static_cast<size_t>(amr_mesh.local_num_ghosts()));
  auto ghost_quadrant_mpi_ranks_host =
    DataArray<int32_t, device_t>::create_host_mirror_view(m_ghost_quadrant_mpi_ranks);

  for (int32_t iproc = 0; iproc < m_par_env.nRanks(); ++iproc)
  {
    for (int32_t ighost = amr_mesh.ghost()->proc_offsets[iproc];
         ighost < amr_mesh.ghost()->proc_offsets[iproc + 1];
         ++ighost)
    {
      ghost_quadrant_mpi_ranks_host(ighost) = iproc;
    }
  }

  Kokkos::deep_copy(m_ghost_quadrant_mpi_ranks.logical_view(),
                    ghost_quadrant_mpi_ranks_host.logical_view());

} // MirrorQuadrantUtilsMetadata<dim, device_t>::update_ghost_mpi_ranks

// ====================================================================
// ====================================================================
template <size_t dim, typename device_t>
void
MirrorQuadrantUtilsMetadata<dim, device_t>::update_mirror_mpi_ranks(AMRmesh<dim> const & amr_mesh)
{

  m_mirror_quadrant_mpi_ranks.resize(static_cast<size_t>(amr_mesh.local_num_mirrors()));
  auto mirror_quadrant_mpi_ranks_host =
    DataArray<int32_t, device_t>::create_host_mirror_view(m_mirror_quadrant_mpi_ranks);

  for (int32_t iproc = 0; iproc < m_par_env.nRanks(); ++iproc)
  {
    for (int32_t imirror = amr_mesh.ghost()->mirror_proc_offsets[iproc];
         imirror < amr_mesh.ghost()->mirror_proc_offsets[iproc + 1];
         ++imirror)
    {
      mirror_quadrant_mpi_ranks_host(imirror) = iproc;
    }
  }

  Kokkos::deep_copy(m_mirror_quadrant_mpi_ranks.logical_view(),
                    mirror_quadrant_mpi_ranks_host.logical_view());

} // MirrorQuadrantUtilsMetadata<dim, device_t>::update_mirror_mpi_ranks

// ====================================================================
// ====================================================================
template <size_t dim, typename device_t>
void
MirrorQuadrantUtilsMetadata<dim, device_t>::update_mirror_global_indexes(
  InternalToken,
  MeshMap<dim, device_t> const & mesh_map,
  AMRmesh<dim> const &           amr_mesh)
{

  [[maybe_unused]] auto local_num_quadrants = amr_mesh.local_num_quadrants();
  const auto            local_num_mirrors = amr_mesh.local_num_mirrors();

  m_mirror_global_indexes.resize(static_cast<size_t>(local_num_mirrors));

  const auto mirror_keys = mesh_map.mirror_orchard_keys();
  const auto amr_hashmap = mesh_map.hashmap();
  const auto mirror_global_indexes = m_mirror_global_indexes;

  Kokkos::parallel_for(
    "Fill mirror global index",
    Kokkos::RangePolicy<exec_space>(0, local_num_mirrors),
    KOKKOS_LAMBDA(const int imirror) {
      const auto key = mirror_keys(imirror);

      // find key index in map
      const auto key_index_map = amr_hashmap.find(key);

      // first check if key exists in the hashmap, if it exists, it means we found a matching
      // owned mirror quadrant
      if (amr_hashmap.valid_at(key_index_map))
      {
        const auto global_index = amr_hashmap.value_at(key_index_map);

        KOKKOS_ASSERT(global_index < local_num_quadrants &&
                      "[MirrorQuadrantUtilsMetadata::update_mirror_global_indexes] index must "
                      "correspond to a locally "
                      "owned quadrant.");

        mirror_global_indexes(imirror) = global_index;
      }
      else
      {
        // a mirror quadrant is locally owned by definition, so its key must be present in the
        // hashmap (owned and ghost quadrants)
        KOKKOS_ASSERT(false &&
                      "[MirrorQuadrantUtilsMetadata::update_mirror_global_indexes] mirror key "
                      "not found in the hashmap.");
        // printf("[MirrorQuadrantUtilsMetadata::update_mirror_global_indexes] Invalid mirror key
        // !\n");
      }
    });

} // MirrorQuadrantUtilsMetadata<dim, device_t>::update_mirror_global_indexes

// ====================================================================
// ====================================================================
template <size_t dim, typename device_t>
void
MirrorQuadrantUtilsMetadata<dim, device_t>::update(
  MeshMap<dim, device_t> const &              mesh_map,
  AMRmesh<dim> const &                        amr_mesh,
  NeighborConnectivity<dim, device_t> const & mirror_connectivity,
  [[maybe_unused]] ConfigMap const &          config_map)
{
  // update mirror global indexes
  update_mirror_global_indexes(InternalToken{}, mesh_map, amr_mesh);

  // update ghost and mirror mpi ranks
  update_ghost_mpi_ranks(amr_mesh);
  update_mirror_mpi_ranks(amr_mesh);

  const auto neighbor_octants_ids = mirror_connectivity.neighbor_octants_ids();
  const auto total_number_of_neighbors = neighbor_octants_ids.size();

  m_active_neighbors.resize(total_number_of_neighbors);

  const auto global_offsets = mirror_connectivity.global_offsets();
  const auto mirror_owner = mirror_connectivity.quadrant_owner();

  const auto amr_mesh_info = mesh_map.get_amr_mesh_info();
  const auto local_num_quadrants = amr_mesh_info.local_num_quadrants();
  const auto local_num_ghosts = amr_mesh_info.local_num_ghosts();

  const auto mirror_quadrant_mpi_ranks_dev = m_mirror_quadrant_mpi_ranks;
  const auto ghost_quadrant_mpi_ranks_dev = m_ghost_quadrant_mpi_ranks;
  const auto active_neighbors_dev = m_active_neighbors;

  Kokkos::parallel_for(
    "compute active neighbor flags",
    Kokkos::RangePolicy<exec_space>(0, total_number_of_neighbors),
    KOKKOS_LAMBDA(const size_t index) {
      // mapping is index = neighbor_index + NEIGHBOR_STENCIL_SIZE * mirror_id
      // const auto mirror_id = index / NEIGHBOR_STENCIL_SIZE;
      // const auto neighbor_index = index - mirror_id * NEIGHBOR_STENCIL_SIZE;

      const auto mirror_id = mirror_owner(index);

      // const auto global_offset = global_offsets(mirror_id);
      // const auto i_neighbor = index - global_offset;

      const auto i_oct_neigh = neighbor_octants_ids(index);

      auto is_active = false;
      // active neighbors are neighbors that are ghost, and the mpi rank is equal to the rank
      // attached to current mirror.

      const auto ighost = i_oct_neigh - local_num_quadrants;
      const auto is_not_outside = ighost < local_num_ghosts;
      const auto is_ghost = i_oct_neigh >= local_num_quadrants;

      if (is_ghost and is_not_outside)
      {
        if (ghost_quadrant_mpi_ranks_dev(ighost) == mirror_quadrant_mpi_ranks_dev(mirror_id))
        {
          is_active = true;
        }
      }
      active_neighbors_dev(index) = is_active;
    });

  // also update mirror and ghost proc offsets
  const auto nranks = static_cast<size_t>(m_par_env.nRanks());

  m_mirror_proc_offsets.resize(nranks + 1);
  m_mirror_proc_offsets_host.resize(nranks + 1);
  m_ghost_proc_offsets.resize(nranks + 1);
  m_ghost_proc_offsets_host.resize(nranks + 1);
  for (size_t i_proc = 0; i_proc <= nranks; ++i_proc)
  {
    m_mirror_proc_offsets_host(i_proc) =
      static_cast<size_t>(amr_mesh.ghost()->mirror_proc_offsets[i_proc]);
    m_ghost_proc_offsets_host(i_proc) = static_cast<size_t>(amr_mesh.ghost()->proc_offsets[i_proc]);
  }
  Kokkos::deep_copy(m_mirror_proc_offsets.logical_view(),
                    m_mirror_proc_offsets_host.logical_view());
  Kokkos::deep_copy(m_ghost_proc_offsets.logical_view(), m_ghost_proc_offsets_host.logical_view());

} // MirrorQuadrantUtilsMetadata<dim, device_t>::update

// ====================================================================
// ====================================================================
template <size_t dim, typename device_t>
auto
MirrorQuadrantUtilsMetadata<dim, device_t>::allocated_size_in_bytes() const -> size_t
{

  size_t size = 0;

  size += m_mirror_global_indexes.allocated_size_in_bytes();
  size += m_active_neighbors.allocated_size_in_bytes();
  size += m_ghost_quadrant_mpi_ranks.allocated_size_in_bytes();
  size += m_mirror_quadrant_mpi_ranks.allocated_size_in_bytes();
  size += m_mirror_proc_offsets.allocated_size_in_bytes();
  // size += m_mirror_proc_offsets_host.allocated_size_in_bytes();
  size += m_ghost_proc_offsets.allocated_size_in_bytes();
  // size += m_ghost_proc_offsets_host.allocated_size_in_bytes();

  return size;

} // MirrorQuadrantUtilsMetadata<dim, device_t>::allocated_size_in_bytes

// explicit template instantiation
template class MirrorQuadrantUtilsMetadata<2, kalypsso::DefaultDevice>;
template class MirrorQuadrantUtilsMetadata<3, kalypsso::DefaultDevice>;

#ifdef KALYPSSO_CORE_INSTANTIATE_HOST_TEMPLATE
template class MirrorQuadrantUtilsMetadata<2, kalypsso::HostDevice>;
template class MirrorQuadrantUtilsMetadata<3, kalypsso::HostDevice>;
#endif // KALYPSSO_CORE_INSTANTIATE_HOST_TEMPLATE

} // namespace core

} // namespace kalypsso
