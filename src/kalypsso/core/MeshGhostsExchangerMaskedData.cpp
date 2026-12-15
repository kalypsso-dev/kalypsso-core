// SPDX-FileCopyrightText: 2026 kalypsso-core authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * \file MeshGhostsExchangerMaskedData.cpp
 */

#include <kalypsso/core/MeshGhostsExchangerMaskedData.h>

#include <kalypsso/core/DataArrayUtils.h>

namespace kalypsso
{
// =========================================================================
// =========================================================================
template <size_t dim, typename T, typename device_t>
void
MeshGhostsExchangerMaskedData<dim, T, device_t>::resize(size_t num_var_per_cell, size_t mask_id)
{
  // send - mirror
  {
    const auto current_capacity = m_send.size();
    const auto requested_capacity =
      m_mirror_and_ghost_bit_mask_array.get_mirror_num_elements(mask_id) * num_var_per_cell;
    if (requested_capacity > current_capacity)
    {
      // enlarge capacity by factor capacity_growth_rate
      size_t new_storage_capacity =
        DataArrayUtils::allocated_capacity(static_cast<size_t>(requested_capacity));

      Kokkos::resize(Kokkos::view_alloc(Kokkos::WithoutInitializing), m_send, new_storage_capacity);
    }
  }

  // receive - ghost
  {
    const auto current_capacity = m_recv.size();
    const auto requested_capacity =
      m_mirror_and_ghost_bit_mask_array.get_ghost_num_elements(mask_id) * num_var_per_cell;
    if (requested_capacity > current_capacity)
    {
      // enlarge capacity by factor capacity_growth_rate
      size_t new_storage_capacity =
        DataArrayUtils::allocated_capacity(static_cast<size_t>(requested_capacity));

      Kokkos::resize(Kokkos::view_alloc(Kokkos::WithoutInitializing), m_recv, new_storage_capacity);
    }
  }

} // resize

// =========================================================================
// =========================================================================
template <size_t dim, typename T, typename device_t>
auto
MeshGhostsExchangerMaskedData<dim, T, device_t>::allocated_size_in_bytes() const -> uint64_t
{
  return (m_send.size() * sizeof(T) + m_recv.size() * sizeof(T));
}

// =========================================================================
// =========================================================================
template <size_t dim, typename T, typename device_t>
void
MeshGhostsExchangerMaskedData<dim, T, device_t>::pack_mirror_data(
  DataArrayBlock_t const & userdata_block,
  size_t                   mask_id)
{
  const auto mask_config = m_mirror_and_ghost_bit_mask_array.mask_config(mask_id);
  const auto mask = m_mirror_and_ghost_bit_mask_array.get_mirror_bit_mask(mask_id);
  const auto byte_offsets =
    m_mirror_and_ghost_bit_mask_array.get_mirror_bit_mask_byte_offsets(mask_id);

  const auto num_bytes = mask_config.size[core::BitMask::MIRROR];
  const auto num_bytes_per_quadrant = mask_config.num_bytes_per_quadrant();

  const auto mirror_global_indexes = m_mirror_metadata.mirror_global_indexes();

  const auto num_vars = static_cast<size_t>(userdata_block.num_vars());

  const auto send_buffer = m_send;

  // compact copy userdata (mirror quadrant) into send buffer
  Kokkos::parallel_for(
    "pack_mirror_data - block data",
    Kokkos::RangePolicy<exec_space>(0, num_bytes * num_vars),
    KOKKOS_LAMBDA(const size_t & global_index) {
      // global_index =  i_var + num_vars * bytes_index
      const auto bytes_index = global_index / num_vars;
      const auto i_var = global_index - num_vars * bytes_index;

      const auto i_mirror = bytes_index / num_bytes_per_quadrant;
      const auto i_byte = bytes_index - i_mirror * num_bytes_per_quadrant;
      auto       i_cell = 8 * i_byte;

      const auto i_oct = mirror_global_indexes(i_mirror);

      const auto byte_mask = mask(bytes_index);
      if (byte_mask == 0)
        return; // nothing to write

      size_t count = static_cast<size_t>(Kokkos::popcount(byte_mask));
      size_t write_idx = num_vars * (byte_offsets(bytes_index) - byte_offsets(0)) + i_var * count;

      for (int bit = 0; bit < 8; ++bit)
      {
        if (byte_mask & (1U << bit))
        {
          send_buffer(write_idx) = userdata_block(i_cell, i_var, i_oct);
          write_idx++;
        }
        i_cell++;
      }
    });

  Kokkos::fence();

} // pack_mirror_data - DataArrayBlock

// =========================================================================
// =========================================================================
template <size_t dim, typename T, typename device_t>
void
MeshGhostsExchangerMaskedData<dim, T, device_t>::unpack_ghost_data(
  DataArrayBlock_t const & userdata_block,
  size_t                   mask_id)
{

  const auto mask_config = m_mirror_and_ghost_bit_mask_array.mask_config(mask_id);
  const auto mask = m_mirror_and_ghost_bit_mask_array.get_ghost_bit_mask(mask_id);
  const auto byte_offsets =
    m_mirror_and_ghost_bit_mask_array.get_ghost_bit_mask_byte_offsets(mask_id);

  const auto num_bytes = mask_config.size[core::BitMask::GHOST];
  const auto num_bytes_per_quadrant = mask_config.num_bytes_per_quadrant();

  // const auto ghost_global_indexes = m_mirror_metadata.mirror_global_indexes();

  const auto num_vars = static_cast<size_t>(userdata_block.num_vars());

  const auto recv_buffer = m_recv;
  const auto local_num_quadrants = static_cast<size_t>(m_amr_mesh.local_num_quadrants());

  // compact copy userdata (mirror quadrant) into send buffer
  Kokkos::parallel_for(
    "unpack_ghost_data - block data",
    Kokkos::RangePolicy<exec_space>(0, num_bytes * num_vars),
    KOKKOS_LAMBDA(const size_t & global_index) {
      // global_index =  i_var + num_vars * bytes_index
      const auto bytes_index = global_index / num_vars;
      const auto i_var = global_index - num_vars * bytes_index;

      const auto i_ghost = bytes_index / num_bytes_per_quadrant;
      const auto i_byte = bytes_index - i_ghost * num_bytes_per_quadrant;
      auto       i_cell = 8 * i_byte;

      const auto i_oct = i_ghost + local_num_quadrants;

      const auto byte_mask = mask(bytes_index);
      if (byte_mask == 0)
        return; // nothing to read

      size_t count = static_cast<size_t>(Kokkos::popcount(byte_mask));
      size_t read_idx = num_vars * (byte_offsets(bytes_index) - byte_offsets(0)) + i_var * count;

      for (int bit = 0; bit < 8; ++bit)
      {
        if (byte_mask & (1U << bit))
        {
          userdata_block(i_cell, i_var, i_oct) = recv_buffer(read_idx);
          read_idx++;
        }
        i_cell++;
      }
    });

  Kokkos::fence();

} // unpack_ghost_data - DataArrayBlock

// =========================================================================
// =========================================================================
template <size_t dim, typename T, typename device_t>
void
MeshGhostsExchangerMaskedData<dim, T, device_t>::do_mpi_send_recv(size_t num_vars, size_t mask_id)
{
  // total number of MPI procs
  const auto num_procs = m_par_env.size();

  // Bit mask arrays are exchanged with tags KALYPSSO_COMM_GHOST_EXCHANGE_TAG + i_mask (see
  // MirrorAndGhostBitMaskArray::exchange_all_masks); pick a tag beyond that range so that mask
  // and masked-data messages can never be mismatched, even if both exchanges overlap in time.
  const auto tag = KALYPSSO_COMM_GHOST_EXCHANGE_TAG +
                   static_cast<int>(m_mirror_and_ghost_bit_mask_array.num_bit_mask() + mask_id);

  // vector of MPI request for asynchronous send and receives
  std::vector<MPI_Request> requests;

  uint32_t num_requests_recv = 0;
  uint32_t num_requests_send = 0;

  // the following could be factorized in AMRmesh class (where the ghost object is stored)
  //
  // Compute the total number of MPI request (send and receive)
  //
  for (auto iproc = 0; iproc < num_procs; ++iproc)
  {
    const auto num_ghost_elements_in_proc =
      m_mirror_and_ghost_bit_mask_array.get_ghost_num_elements_per_mpi_proc(
        mask_id, static_cast<size_t>(iproc));
    KALYPSSO_ASSERT(num_ghost_elements_in_proc >= 0);
    if (num_ghost_elements_in_proc > 0)
    {
      num_requests_recv++;
    }

    const auto num_mirror_elements_in_proc =
      m_mirror_and_ghost_bit_mask_array.get_mirror_num_elements_per_mpi_proc(
        mask_id, static_cast<size_t>(iproc));
    KALYPSSO_ASSERT(num_mirror_elements_in_proc >= 0);
    if (num_mirror_elements_in_proc > 0)
    {
      num_requests_send++;
    }
  }
  requests.resize(num_requests_recv + num_requests_send);

  //
  // Start to receive ghost data. num_recv is the total number of message to receive.
  //
  uint32_t num_recv = 0;
  for (auto iproc = 0; iproc < num_procs; ++iproc)
  {
    const auto num_elements_in_proc =
      m_mirror_and_ghost_bit_mask_array.get_ghost_num_elements_per_mpi_proc(
        mask_id, static_cast<size_t>(iproc)) *
      num_vars;
    const auto offset_elements_in_proc =
      m_mirror_and_ghost_bit_mask_array.get_ghost_offset_elements_per_mpi_proc(
        mask_id, static_cast<size_t>(iproc)) *
      num_vars;

    // if num_elements_in_proc = 0, it means MPI process don't actually own ghosts, we won't receive
    // any data from MPI process iproc

    // remote MPI process iproc actually owns interesting data, we want to receive those data
    if (num_elements_in_proc > 0)
    {
      requests[num_recv] = m_par_env.comm().MPI_Irecv(m_recv.data() + offset_elements_in_proc,
                                                      static_cast<int>(num_elements_in_proc),
                                                      iproc,
                                                      tag);

      num_recv++;
    }
  } // end for iproc

  //
  // Start to send mirror data. num_send is the total number of message to send.
  //
  uint32_t num_send = 0;
  for (auto iproc = 0; iproc < num_procs; ++iproc)
  {
    const auto num_elements_in_proc =
      m_mirror_and_ghost_bit_mask_array.get_mirror_num_elements_per_mpi_proc(
        mask_id, static_cast<size_t>(iproc)) *
      num_vars;
    const auto offset_elements_in_proc =
      m_mirror_and_ghost_bit_mask_array.get_mirror_offset_elements_per_mpi_proc(
        mask_id, static_cast<size_t>(iproc)) *
      num_vars;

    // if num_elements_in_proc = 0, it means current MPI process don't need to send data to MPI
    // process iproc

    if (num_elements_in_proc > 0)
    {
      requests[num_requests_recv + num_send] =
        m_par_env.comm().MPI_Isend(m_send.data() + offset_elements_in_proc,
                                   static_cast<int>(num_elements_in_proc),
                                   iproc,
                                   tag);

      num_send++;
    }
  } // end for iproc

  //
  // let's wait for all send/recv comm to finish
  //
  m_par_env.comm().MPI_Waitall(num_requests_recv + num_requests_send, requests.data());

} // do_mpi_send_recv

// =========================================================================
// =========================================================================
template <size_t dim, typename T, typename device_t>
void
MeshGhostsExchangerMaskedData<dim, T, device_t>::exchange(DataArrayBlock_t userdata_block,
                                                          size_t           mask_id)
{
  // check if (re-)allocation needed
  resize(static_cast<size_t>(userdata_block.num_vars()), mask_id);

  pack_mirror_data(userdata_block, mask_id);

  do_mpi_send_recv(static_cast<size_t>(userdata_block.num_vars()), mask_id);

  unpack_ghost_data(userdata_block, mask_id);

} // exchange

// explicit template instantiation
template class MeshGhostsExchangerMaskedData<2, real_t, DefaultDevice>;
template class MeshGhostsExchangerMaskedData<3, real_t, DefaultDevice>;

} // namespace kalypsso
