// SPDX-FileCopyrightText: 2026 kalypsso-core authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * \file MeshGhostsExchangerMaskedData.h
 */
#ifndef KALYPSSO_CORE_MESHGHOSTSEXCHANGERMASKEDDATA_H_
#define KALYPSSO_CORE_MESHGHOSTSEXCHANGERMASKEDDATA_H_

#include <kalypsso/core/kalypsso_core_base.h> // for assertm
#include <kalypsso/core/kokkos_shared.h>
#include <kalypsso/core/kalypsso_data_container.h> // for DataArray, DataArrayHost

#include <kalypsso/utils/config/ConfigMap.h>
#include <kalypsso/utils/mpi/ParallelEnv.h>

#include <kalypsso/core/AMRmesh.h>
#include <kalypsso/core/MeshMap.h> // for orchard_key_view_t and amr_map_t
#include <kalypsso/core/orchard_key_base.h>
#include <kalypsso/core/MirrorAndGhostBitMaskArray.h>
#include <kalypsso/core/MirrorQuadrantUtilsMetadata.h>

#include <kalypsso/utils/p4est/p4est_wrapper.h>
#include <kalypsso/core/kalypsso_comm_config.h>

namespace kalypsso
{

/**
 * \class MeshGhostsExchangerMaskedData
 *
 * p4est vocabulary:
 * - a mirror quadrant is a locally owned quadrant that is a ghost for another quadrant in another
 * MPI process. In other words, a mirror quadrant "touches" a MPI border between 2 MPI processes.
 * - a ghost quadrant is remote quadrant which data are locally copied into current MPI process
 *
 * Main functions:
 *
 * - make sure p4est_ghost is up to date
 * - make the ghost array is properly allocated/sized
 * - pack data from mirror quadrant into send buffer
 * - prepare receive buffer sized upon the number of ghost quadrant
 * - perform all MPI comm (either a collective version using MPI_Alltoallv or a
 *   point-to-version)
 * - unpack the receive buffer into ghost data array
 *
 * Implementation note:
 * we some follow original `p4est_ghost_exchange_custom_begin` but packing / unpacking is done on
 * device, and we require our MPI implementation to be device-aware (i.e. cuda-aware or hip-aware
 * when using GPU's).
 *
 * \tparam dim is dimension (integer: 2 or 3)
 * \tparam T is the type of each element of the userdata exchanged (most of the time real_t), used
 * to allocate send/recv buffers
 * \tparam device_t is a kokkos device class (e.g. Kokkos::CudaSpace::device_type)
 *
 */
template <size_t dim, typename T, typename device_t>
class MeshGhostsExchangerMaskedData
{

public:
  using exec_space = typename device_t::execution_space;

  using DataArrayBlock_t = DataArrayBlock<dim, T, device_t>;
  using DataArrayBlockUnmanaged_t = DataArrayBlock<dim, T, device_t, StorageType::UNMANAGED>;

  using comm_buffer_t = Kokkos::View<T *, device_t>;
  using comm_buffer_unmanaged_t =
    Kokkos::View<T *, device_t, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

  using orchard_key_view_t = typename orchard_key_base_t<device_t>::view_t;

  // =========================================================================
  // =========================================================================
  //! constructor
  MeshGhostsExchangerMaskedData(
    const ConfigMap &                                        config_map,
    const ParallelEnv &                                      par_env,
    AMRmesh<dim> &                                           amr_mesh,
    MeshMap<dim, device_t> &                                 mesh_map,
    core::MirrorAndGhostBitMaskArray<dim, device_t> &        mirror_and_ghost_bit_mask_array,
    core::MirrorQuadrantUtilsMetadata<dim, device_t> const & mirror_metadata)
    : m_config_map(config_map)
    , m_par_env(par_env)
    , m_par_env_dev(par_env)
    , m_amr_mesh(amr_mesh)
    , m_mesh_map(mesh_map)
    , m_send("MeshGhostsExchangerMaskedData - send buffer", 0)
    , m_recv("MeshGhostsExchangerMaskedData - recv buffer", 0)
    , m_mirror_and_ghost_bit_mask_array(mirror_and_ghost_bit_mask_array)
    , m_mirror_metadata(mirror_metadata)
  {}

  // =========================================================================
  // =========================================================================
  //! destructor
  virtual ~MeshGhostsExchangerMaskedData() = default;

  // =========================================================================
  // =========================================================================
  //! resize device buffer for performing ghost data exchange.
  //!
  //! \param[in] num_var_per_cell is the number of variables per cell to transfer
  //! \param[in] mask_id mask number
  virtual void
  resize(size_t num_var_per_cell, size_t mask_id);

  // =========================================================================
  // =========================================================================
  /**
   * return amount of allocated memory in bytes
   */
  virtual auto
  allocated_size_in_bytes() const -> uint64_t;

  // =========================================================================
  // =========================================================================
  //! pack mirror data into send buffer (device function) - block (cell-center) version.
  //!
  //! implementation use array of orchard key (mirror quads) to address userdata and copy data into
  //! send buffer.
  //!
  //! \param[in] userdata is supposed to be of size (forest->local_num_quadrants +
  //!            ghost->ghosts>elem_count)
  //!
  //! IMPORTANT NOTE: remember that orchard keys in mirror array are sorted first by MPI processor
  //! to send to and secondly by Morton order.
  //!
  //! make sure that MeshMap object is up-to-date before using this; we need the unordered map
  //! (orchard keys, index) to be valid, i.e. calling MeshMap::fill_map is necessary after any mesh
  //! changes (p4est_balance, p4est_partition)
  void
  pack_mirror_data(DataArrayBlock_t const & userdata_block, size_t mask_id);

  // =========================================================================
  // =========================================================================
  //! unpack received data (recv buffer) into ghost data (cell-center block).
  //!
  //! we will fill all ghost quadrant data, i.e. from index forest->local_num_quad
  //! to index forest->local_num_quadrants + ghost->ghosts>elem_count
  //!
  //! \param[in] userdata is supposed to be of size (forest->local_num_quadrants +
  //!            ghost->ghosts->elem_count)
  //!
  void
  unpack_ghost_data(DataArrayBlock_t const & userdata_block, size_t mask_id);

  // =========================================================================
  // =========================================================================
  //! actually perform MPI comm to send and receive ghost quadrant userdata
  void
  do_mpi_send_recv(size_t num_vars, size_t mask_id);

  // =========================================================================
  // =========================================================================
  /**
   * do it all, pack, exchange, unpack.
   *
   * \param[in] userdata_block is a userdata block array (i.e. one value per cell); must
   *            be sized upon the total number of octant in current MPI process (owned + ghost)
   * \param[in] mask_id mask number
   */
  void
  exchange(DataArrayBlock_t userdata_block, size_t mask_id);

protected:
  //! config map (input parameter)
  const ConfigMap & m_config_map;

  //! parallel environment
  const ParallelEnv & m_par_env;

  //! parallel environment
  ParallelEnvDevice m_par_env_dev;

  //! AMRmesh reference object, mostly for accessing p4est ghost object
  AMRmesh<dim> & m_amr_mesh;

  //! a MeshMap object so that we can extract the orchard keys as a kokkos view or unordered map
  MeshMap<dim, device_t> & m_mesh_map;

  //! storage buffer for send message
  comm_buffer_t m_send;

  //! storage buffer for recv message
  comm_buffer_t m_recv;

  //! mirror and ghost bit mask array
  core::MirrorAndGhostBitMaskArray<dim, device_t> const & m_mirror_and_ghost_bit_mask_array;

  //! mirror metadata
  core::MirrorQuadrantUtilsMetadata<dim, device_t> const & m_mirror_metadata;

}; // class MeshGhostsExchangerMaskedData

// explicit template instantiation
extern template class MeshGhostsExchangerMaskedData<2, real_t, DefaultDevice>;
extern template class MeshGhostsExchangerMaskedData<3, real_t, DefaultDevice>;

} // namespace kalypsso

#endif // KALYPSSO_CORE_MESHGHOSTSEXCHANGERMASKEDDATA_H_
