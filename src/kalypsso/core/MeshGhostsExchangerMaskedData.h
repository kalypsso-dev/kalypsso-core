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

#include <kalypsso/utils/mpi/ParallelEnv.h>

#include <kalypsso/core/AMRmesh.h>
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
 * - resize the send and receive buffers according to the number of masked elements to exchange
 * - pack data from mirror quadrants into the send buffer (masked cells only)
 * - perform the MPI exchange with non-blocking point-to-point messages (MPI_Isend/MPI_Irecv)
 * - unpack the receive buffer into ghost quadrants (masked cells only)
 *
 * Prerequisite: the mirror/ghost bit mask array and the mirror quadrant metadata must be
 * up-to-date, i.e. AMRManager::refresh_mirror_and_ghost_metadata() must have been called after
 * any mesh change; they provide the per-mask element counts and offsets that drive buffer
 * sizing, packing and MPI message segmentation.
 *
 * Implementation note:
 * we follow original `p4est_ghost_exchange_custom_begin` but packing / unpacking is done on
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
    const ParallelEnv &                                      par_env,
    AMRmesh<dim> const &                                     amr_mesh,
    core::MirrorAndGhostBitMaskArray<dim, device_t> &        mirror_and_ghost_bit_mask_array,
    core::MirrorQuadrantUtilsMetadata<dim, device_t> const & mirror_metadata)
    : m_par_env(par_env)
    , m_amr_mesh(amr_mesh)
    , m_send("MeshGhostsExchangerMaskedData - send buffer", 0)
    , m_recv("MeshGhostsExchangerMaskedData - recv buffer", 0)
    , m_mirror_and_ghost_bit_mask_array(mirror_and_ghost_bit_mask_array)
    , m_mirror_metadata(mirror_metadata)
  {}

  // =========================================================================
  // =========================================================================
  //! destructor
  ~MeshGhostsExchangerMaskedData() = default;

  // =========================================================================
  // =========================================================================
  //! resize device buffers for performing ghost data exchange.
  //!
  //! buffers only grow: when fewer elements need to be exchanged after a mesh change, the
  //! previously allocated capacity is kept (to avoid repeated reallocations).
  //!
  //! \param[in] num_var_per_cell is the number of variables per cell to transfer
  //! \param[in] mask_id mask number
  void
  resize(size_t num_var_per_cell, size_t mask_id);

  // =========================================================================
  // =========================================================================
  /**
   * return amount of allocated memory in bytes
   */
  auto
  allocated_size_in_bytes() const -> uint64_t;

  // =========================================================================
  // =========================================================================
  //! pack mirror data into send buffer (device function) - block (cell-center) version.
  //!
  //! implementation uses the local quadrant index of each mirror quadrant
  //! (MirrorQuadrantUtilsMetadata::mirror_global_indexes) to address userdata, and compact copies
  //! the masked cells into the send buffer.
  //!
  //! \param[in] userdata_block is supposed to be of size (forest->local_num_quadrants +
  //!            ghost->ghosts->elem_count)
  //!
  //! IMPORTANT NOTE: remember that mirror quadrants are sorted first by MPI processor to send to
  //! and secondly by Morton order; a single contiguous message can then be sent per target MPI
  //! process.
  //!
  //! make sure that the mirror/ghost bit mask array and the mirror quadrant metadata are
  //! up-to-date before using this (see class prerequisite); they provide the bit masks, the packed
  //! element offsets and the mirror quadrant indexes driving the packing.
  void
  pack_mirror_data(DataArrayBlock_t const & userdata_block, size_t mask_id);

  // =========================================================================
  // =========================================================================
  //! unpack received data (recv buffer) into ghost data (cell-center block).
  //!
  //! we only fill ghost cells selected by the mask, i.e. within quadrants from index
  //! forest->local_num_quadrants to index forest->local_num_quadrants +
  //! ghost->ghosts->elem_count
  //!
  //! \param[in] userdata_block is supposed to be of size (forest->local_num_quadrants +
  //!            ghost->ghosts->elem_count)
  //!
  void
  unpack_ghost_data(DataArrayBlock_t const & userdata_block, size_t mask_id);

  // =========================================================================
  // =========================================================================
  //! actually perform MPI comm to send and receive ghost quadrant userdata.
  //!
  //! Messages are tagged beyond the bit mask exchange tag range (see kalypsso_comm_config.h),
  //! so that mask and masked-data messages can never be mismatched.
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
  //! parallel environment
  const ParallelEnv & m_par_env;

  //! AMRmesh reference object, used to query local_num_quadrants() (ghost indexing)
  AMRmesh<dim> const & m_amr_mesh;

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
