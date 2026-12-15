// SPDX-FileCopyrightText: 2026 kalypsso-core authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * \file MirrorQuadrantUtilsMetadata.h
 *
 * This is a container for metadata related to mirror quadrants (used in ghost exchange).
 */
#ifndef KALYPSSO_CORE_MIRRORQUADRANTUTILSMETADATA_H_
#define KALYPSSO_CORE_MIRRORQUADRANTUTILSMETADATA_H_

#include <kalypsso/core/NeighborConnectivity.h>
#include <kalypsso/core/kalypsso_core_config.h>
#include <kalypsso/core/kokkos_shared.h>
#include <kalypsso/core/MeshMap.h>          // for orchard_key_view_t and amr_map_t
#include <kalypsso/core/AMRmesh.h>          // for p4est interface
#include <kalypsso/core/orchard_key_base.h> // for iOct_t
#include <kalypsso/core/real_type.h>        // for math functions (max, min, ...)
#include <kalypsso/core/kalypsso_data_container.h> // for DataArray, DataArrayHost, DataArrayGhostedBlock<dim, device_t>
#include <kalypsso/core/utils_block.h> // for definition of type block_size_t and shift_t
#include <kalypsso/utils/mpi/ParallelEnv.h>

#include <../better-enums/enum.h>

namespace kalypsso
{

namespace core
{

namespace utils
{

//! convert direction to flat index (between 0 and NEIGHBOR_STENCIL_SIZE-1). 2d version
KOKKOS_INLINE_FUNCTION auto
direction_to_flat_index(int32_t dir_x, int32_t dir_y) -> size_t
{
  KOKKOS_ASSERT((dir_x >= -1) && "Invalid value for dir_x");
  KOKKOS_ASSERT((dir_x <= 1) && "Invalid value for dir_x");
  KOKKOS_ASSERT((dir_y >= -1) && "Invalid value for dir_y");
  KOKKOS_ASSERT((dir_y <= 1) && "Invalid value for dir_y");

  return static_cast<size_t>((dir_x + 1) + 3 * (dir_y + 1));
}

//! convert direction to flat index (between 0 and NEIGHBOR_STENCIL_SIZE-1). 3d version
KOKKOS_INLINE_FUNCTION auto
direction_to_flat_index(int32_t dir_x, int32_t dir_y, int32_t dir_z) -> size_t
{
  KOKKOS_ASSERT((dir_x >= -1) && "Invalid value for dir_x");
  KOKKOS_ASSERT((dir_x <= 1) && "Invalid value for dir_x");
  KOKKOS_ASSERT((dir_y >= -1) && "Invalid value for dir_y");
  KOKKOS_ASSERT((dir_y <= 1) && "Invalid value for dir_y");
  KOKKOS_ASSERT((dir_z >= -1) && "Invalid value for dir_z");
  KOKKOS_ASSERT((dir_z <= 1) && "Invalid value for dir_z");

  return static_cast<size_t>((dir_x + 1) + 3 * (dir_y + 1) + 9 * (dir_z + 1));
}

//! convert direction to flat index (between 0 and NEIGHBOR_STENCIL_SIZE-1)
template <size_t dim>
KOKKOS_INLINE_FUNCTION auto
direction_to_flat_index(shift_t<dim> const & dir) -> size_t
{
  if constexpr (dim == 2)
  {
    return direction_to_flat_index(dir[IX], dir[IY]);
  }
  else if constexpr (dim == 3)
  {
    return direction_to_flat_index(dir[IX], dir[IY], dir[IZ]);
  }
}

//! convert flat index to direction. 2d version
KOKKOS_INLINE_FUNCTION void
flat_index_to_direction(int32_t flatindex, int32_t & dir_x, int32_t & dir_y)
{
  // KOKKOS_ASSERT((flatindex >= 0) && "Invalid value for flatindex");
  // KOKKOS_ASSERT((flatindex < NEIGHBOR_STENCIL_SIZE) && "Invalid value for flatindex");

  dir_y = flatindex / 3;
  dir_x = flatindex - 3 * dir_y;

  dir_x -= 1;
  dir_y -= 1;
}

//! convert flat index to direction. 3d version
KOKKOS_INLINE_FUNCTION void
flat_index_to_direction(int32_t flatindex, int32_t & dir_x, int32_t & dir_y, int32_t & dir_z)
{
  // KOKKOS_ASSERT((flatindex >= 0) && "Invalid value for flatindex");
  // KOKKOS_ASSERT((flatindex < NEIGHBOR_STENCIL_SIZE) && "Invalid value for flatindex");

  dir_z = flatindex / 9;
  int32_t tmp = flatindex - 9 * dir_z;

  dir_y = tmp / 3;
  dir_x = tmp - 3 * dir_y;

  dir_x -= 1;
  dir_y -= 1;
  dir_z -= 1;
}

//! convert flat index to direction
template <size_t dim>
KOKKOS_INLINE_FUNCTION auto
flat_index_to_direction(int32_t flatindex) -> shift_t<dim>
{
  auto dir = get_shift<dim>(0);

  if constexpr (dim == 2)
  {
    flat_index_to_direction(flatindex, dir[IX], dir[IY]);
  }
  else if constexpr (dim == 3)
  {
    flat_index_to_direction(flatindex, dir[IX], dir[IY], dir[IZ]);
  }

  return dir;
}

} // namespace utils

// ====================================================================
// ====================================================================
// ====================================================================
/**
 * \class MirrorQuadrantUtilsMetadata
 *
 * \brief Provide a way to store all mirror quadrant metadata related to their neighborhood.
 *
 * More precisely this class caches, as Kokkos DataArrays usable on device:
 * - the global index of each mirror quadrant, i.e. the index in [0, local_num_quadrants) of the
 *   locally owned quadrant it refers to,
 * - a flag per entry of the mirror connectivity table telling whether the neighbor quadrant is
 *   locally present on the receiving rank (see m_active_neighbors),
 * - the MPI rank attached to each ghost quadrant (rank to receive data from) and to each mirror
 *   quadrant (rank to send data to),
 * - the p4est ghost and mirror proc offsets.
 *
 * The Morton keys of the mirror quadrants are not stored here; they are available from
 * MeshMap::mirror_orchard_keys().
 */
template <size_t dim, typename device_t>
class MirrorQuadrantUtilsMetadata
{
public:
  //! our kokkos execution space
  using exec_space = typename device_t::execution_space;

private:
  //! parallel environment
  const ParallelEnv & m_par_env;

  //! array of index mapping mirror_id (in range 0 to num_mirrors-1) into global index (from 0 to
  //! local_num_quadrants)
  DataArray<iOct_t, device_t> m_mirror_global_indexes;

  //! Array with same layout and length as the mirror connectivity table: the entry at a given
  //! index is a neighbor slot of the mirror quadrant with id
  //! mirror_connectivity.quadrant_owner()(index).
  //!
  //! It is true if and only if the neighbor octant is a ghost quadrant owned by the same MPI
  //! rank the mirror sends data to (ghost_quadrant_mpi_ranks == mirror_quadrant_mpi_ranks),
  //! i.e. a neighbor already locally present on the receiving rank. The ghost exchange send
  //! bit masks (MirrorAndGhostBitMaskArray) are built from these flags: only the cell (or
  //! flux) elements of a mirror quadrant intersecting the stencil ghost box of an active
  //! neighbor are marked for sending.
  DataArray<bool, device_t> m_active_neighbors;

  //! array of mpi ranks for all ghost quadrants.
  //! the mpi rank is the rank from which we must receive data
  //! its size should be local_num_ghosts
  DataArray<int32_t, device_t> m_ghost_quadrant_mpi_ranks;

  //! array of mpi ranks for all mirror quadrants.
  //! the mpi rank is the rank to which we must send data
  //! its size should be local_num_mirrors
  DataArray<int32_t, device_t> m_mirror_quadrant_mpi_ranks;

  //! Same array as in p4est ghost data structure, but usable on device
  DataArray<size_t, device_t> m_mirror_proc_offsets;

  //! Same array as in p4est ghost data structure, but usable on host
  DataArray<size_t, HostDevice> m_mirror_proc_offsets_host;

  //! Same array as in p4est ghost data structure, but usable on device
  DataArray<size_t, device_t> m_ghost_proc_offsets;

  //! Same array as in p4est ghost data structure, but usable on host
  DataArray<size_t, HostDevice> m_ghost_proc_offsets_host;

  //! After AMR cycle, mesh changed, i.e. ghosts changed, so here we update
  //! the array of MPI ranks associated, i.e. the MPI rank of the remote MPI task a given mirror has
  //! data to send data to
  void
  update_ghost_mpi_ranks(AMRmesh<dim> const & amr_mesh);

  //! After AMR cycle, mesh changed, i.e. mirrors changed, so here we update
  //! the array of MPI ranks associated, i.e. the MPI rank of the remote MPI task a given ghost is
  //! to receive data from
  void
  update_mirror_mpi_ranks(AMRmesh<dim> const & amr_mesh);

  //! After AMR cycle, mesh changed, update mirror and ghost MPI processus offsets
  void
  update_proc_offsets(AMRmesh<dim> const & amr_mesh);

  //! This struct is only defined as way to protect some public API to be called inadvertently
  //! this is the passkey idiom
public:
  struct InternalToken
  {
  private:
    explicit InternalToken() = default;
    friend class MirrorQuadrantUtilsMetadata;
  };

public:
  // ====================================================================
  // ====================================================================
  //! constructor.
  //!
  MirrorQuadrantUtilsMetadata(ParallelEnv const & par_env)
    : m_par_env(par_env)
    , m_mirror_global_indexes("mirror_global_indexes", 0)
    , m_active_neighbors("active_neighbor", 0)
    , m_ghost_quadrant_mpi_ranks("ghost_quadrant_mpi_ranks", 0)
    , m_mirror_quadrant_mpi_ranks("mirror_quadrant_mpi_ranks", 0)
    , m_mirror_proc_offsets("mirror_proc_offsets", 0)
    , m_mirror_proc_offsets_host("mirror_proc_offsets_host", 0)
    , m_ghost_proc_offsets("ghost_proc_offsets", 0)
    , m_ghost_proc_offsets_host("ghost_proc_offsets_host", 0)
  {}

  // ====================================================================
  // ====================================================================
  //! destructor.
  ~MirrorQuadrantUtilsMetadata() = default;

  auto const &
  ghost_quadrant_mpi_ranks() const
  {
    return m_ghost_quadrant_mpi_ranks;
  }

  auto const &
  mirror_quadrant_mpi_ranks() const
  {
    return m_mirror_quadrant_mpi_ranks;
  }

  auto const &
  mirror_global_indexes() const
  {
    return m_mirror_global_indexes;
  }

  auto const &
  active_neighbors() const
  {
    return m_active_neighbors;
  }

  auto const &
  mirror_proc_offsets() const
  {
    return m_mirror_proc_offsets;
  }

  auto const &
  ghost_proc_offsets() const
  {
    return m_ghost_proc_offsets;
  }

  // ====================================================================
  // ====================================================================
  /** After AMR cycle, mesh changed, i.e. mirrors changed, so here we update
   * the array of associated global indexes.
   *
   * \param[in] mesh_map Unordered map of AMR keys
   * \param[in] amr_mesh
   * \note should be considered as private API (hence InternalToken as first argument)
   */
  void
  update_mirror_global_indexes(InternalToken,
                               MeshMap<dim, device_t> const & mesh_map,
                               AMRmesh<dim> const &           amr_mesh);

  // ====================================================================
  // ====================================================================
  /**
   * \brief Update all mirror metadata.
   *
   * Must be called after AMR cycle to refresh mirror metadata
   *
   * \param[in] mesh_map Unordered map of AMR keys
   * \param[in] amr_mesh
   * \param[in] config_map input parameter config
   */
  void
  update(MeshMap<dim, device_t> const &              mesh_map,
         AMRmesh<dim> const &                        amr_mesh,
         NeighborConnectivity<dim, device_t> const & mirror_connectivity,
         ConfigMap const &                           config_map);

  // ====================================================================
  // ====================================================================
  //! return amount of allocated memory in bytes
  auto
  allocated_size_in_bytes() const -> size_t;

}; // class MirrorQuadrantUtilsMetadata

// explicit template instantiation
extern template class MirrorQuadrantUtilsMetadata<2, kalypsso::DefaultDevice>;
extern template class MirrorQuadrantUtilsMetadata<3, kalypsso::DefaultDevice>;

#ifdef KALYPSSO_CORE_INSTANTIATE_HOST_TEMPLATE
extern template class MirrorQuadrantUtilsMetadata<2, kalypsso::HostDevice>;
extern template class MirrorQuadrantUtilsMetadata<3, kalypsso::HostDevice>;
#endif // KALYPSSO_CORE_INSTANTIATE_HOST_TEMPLATE

} // namespace core

} // namespace kalypsso

#endif // KALYPSSO_CORE_MIRRORQUADRANTUTILSMETADATA_H_
